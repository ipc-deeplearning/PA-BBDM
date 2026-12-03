"""Fixed-epoch GAN training on the frozen FOV128 train split (no validation set)."""
import argparse
import csv
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.gan_models import GeneratorEMA, create_model
from fov128_dataset import FOV128Dataset


CHANNELS = ["M11", "M12", "M13", "M14", "M21", "M22", "M23", "M24",
            "M31", "M32", "M33", "M34", "M41", "M42", "M43", "M44"]


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pix2pix", "reggan", "bicyclegan"), default="pix2pix")
    parser.add_argument("--scope", choices=("mouse_normal", "human_liver", "mixed"), default="mouse_normal")
    parser.add_argument("--modality", choices=("mm16", "m11", "bf_rgb"), default="mm16")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the scheduled GAN training")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    data_root = args.data_root.resolve()
    train = FOV128Dataset(data_root, "train", args.scope, args.modality)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run_started = time.time()

    model = create_model(args.model, train=True)
    ema = GeneratorEMA(model.G, decay=0.995)
    grad_norms = {}
    for i, optimizer in enumerate(model.optimizers):
        original_step = optimizer.step
        def guarded_step(*pargs, _base=original_step, _opt=optimizer, _index=i, **kwargs):
            parameters = [p for group in _opt.param_groups for p in group["params"] if p.grad is not None]
            grad_norms[str(_index)] = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
            return _base(*pargs, **kwargs)
        optimizer.step = guarded_step

    manifests = {name: sha256(data_root / folder / "patch_manifest.csv")
                 for name, folder in (("mouse_normal", "01_鼠肝数据集"), ("human_liver", "02_人肝数据集"))}
    config = {
        "model": args.model, "scope": args.scope, "input_modality": args.modality,
        "direction": "A16 -> registered HE RGB", "data_root": str(data_root),
        "train_patches": len(train), "test_used_during_training": False, "validation_split": None,
        "channel_order": CHANNELS if args.modality != "bf_rgb" else "gray + RGB repeated five times",
        "MM_normalization": "uint16 / 65535 mapped to [-1,1]",
        "patch_size_px": 256, "train_FOV_rule": "PCA rank 2-9; rank 1 held out as test",
        "batch_size": args.batch_size, "epochs": args.epochs, "workers": args.workers,
        "optimizer": "Adam", "lr": 1e-4, "betas": [0.5, 0.999],
        "seed": args.seed, "AMP": "bfloat16 autocast; FP32 parameters",
        "EMA_decay": 0.995, "gradient_clip_norm": 1.0,
        "checkpoint_policy": "latest every 20000 updates and final; no validation-based selection",
        "manifest_sha256": manifests,
    }
    dump(out / "config.json", config)
    loss_log = (out / "loss.jsonl").open("a", encoding="utf-8", buffering=1)
    step, start_epoch, batch_in_epoch = 0, 0, 0

    def save_checkpoint(name):
        target = out / name
        temp = target.with_suffix(target.suffix + ".partial")
        ckpt = {
            "model_type": args.model, "scope": args.scope, "input_modality": args.modality,
            "epoch": epoch, "step": step, "batch_in_epoch": batch_in_epoch,
            "networks": {key: net.state_dict() for key, net in model.networks.items()},
            "generator": model.G.state_dict(), "ema_generator": ema.shadow,
            "optimizers": [opt.state_dict() for opt in model.optimizers],
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "config": config,
        }
        torch.save(ckpt, temp)
        os.replace(temp, target)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt["model_type"] != args.model or ckpt["scope"] != args.scope or ckpt["input_modality"] != args.modality:
            raise ValueError("Resume checkpoint does not match model/scope/modality")
        for key, net in model.networks.items():
            net.load_state_dict(ckpt["networks"][key])
        for optimizer, state in zip(model.optimizers, ckpt["optimizers"]):
            optimizer.load_state_dict(state)
        ema.shadow = {k: v.cuda() for k, v in ckpt["ema_generator"].items()}
        step, start_epoch, batch_in_epoch = ckpt["step"], ckpt["epoch"], ckpt["batch_in_epoch"]
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        del ckpt

    dump(out / "status.json", {"state": "running", "model": args.model, "scope": args.scope,
                               "modality": args.modality, "epoch": start_epoch, "step": step,
                               "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    try:
        for epoch in range(start_epoch, args.epochs):
            generator = torch.Generator().manual_seed(args.seed + epoch)
            loader_kwargs["generator"] = generator
            loader = DataLoader(train, **loader_kwargs)
            model.train()
            for bi, batch in enumerate(loader):
                if epoch == start_epoch and bi < batch_in_epoch:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model.optimize(batch)
                ema.update(model.G)
                step += 1
                batch_in_epoch = bi + 1
                if step % 100 == 0:
                    losses = model.losses()
                    if not all(np.isfinite(v) for v in losses.values()):
                        raise RuntimeError(f"Non-finite loss at step {step}: {losses}")
                    record = {"step": step, "epoch": epoch + 1, "losses": losses,
                              "grad_norms": grad_norms, "elapsed_s": round(time.time() - run_started, 1)}
                    loss_log.write(json.dumps(record, allow_nan=False) + "\n")
                    print(json.dumps(record, allow_nan=False), flush=True)
                    if step % 1000 == 0:
                        dump(out / "status.json", {"state": "running", "model": args.model,
                             "scope": args.scope, "modality": args.modality, "epoch": epoch + 1,
                             "step": step, "total_steps": args.epochs * len(loader),
                             "elapsed_s": round(time.time() - run_started, 1), "losses": losses})
                if step and step % 20000 == 0:
                    save_checkpoint("latest.pth")
                if bi + 1 == len(loader):
                    batch_in_epoch = 0
            if epoch + 1 == args.epochs or (epoch + 1) % 10 == 0:
                save_checkpoint("latest.pth")
            dump(out / "status.json", {"state": "running", "model": args.model,
                 "scope": args.scope, "modality": args.modality, "epoch": epoch + 1,
                 "total_epochs": args.epochs, "step": step,
                 "elapsed_s": round(time.time() - run_started, 1)})
        save_checkpoint("final.pth")
        dump(out / "status.json", {"state": "complete", "model": args.model, "scope": args.scope,
             "modality": args.modality, "epoch": args.epochs, "step": step,
             "elapsed_s": round(time.time() - run_started, 1), "checkpoint": str(out / "final.pth")})
    except BaseException as exc:
        dump(out / "status.json", {"state": "failed", "model": args.model, "scope": args.scope,
             "modality": args.modality, "epoch": epoch + 1, "step": step, "error": repr(exc),
             "elapsed_s": round(time.time() - run_started, 1)})
        traceback.print_exc()
        raise
    finally:
        loss_log.close()


if __name__ == "__main__":
    main()

