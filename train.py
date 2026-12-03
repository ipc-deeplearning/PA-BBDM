"""Train BBDM and PA-BBDM variants on the frozen FOV128 dataset."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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

from ema import EMA
from pabbdm.pa_paper import PaperPABBDM
from bbdm_mm16 import BBDMMM16, get_model_config
from fov128_dataset import FOV128Dataset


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


def create_diffusion_model(variant):
    if variant == "bbdm":
        model = BBDMMM16(get_model_config())
    elif variant in ("pa", "bcam", "csam"):
        model = PaperPABBDM(variant)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("pa", "bbdm", "bcam", "csam"), required=True,
                        help="pa: PA-BBDM (Ours), bbdm: native BBDM, bcam: BCAM only, csam: CSAM only")
    parser.add_argument("--scope", choices=("mouse_normal", "human_liver", "mixed"), default="mouse_normal")
    parser.add_argument("--modality", choices=("mm16", "m11", "bf_rgb"), default="mm16")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for diffusion model training")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    data_root = args.data_root.resolve()
    train_dataset = FOV128Dataset(data_root, "train", args.scope, args.modality)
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
    out.mkdir(parents=True, exist_ok=True)
    run_started = time.time()

    model = create_diffusion_model(args.variant).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    ema = EMA(0.995)
    ema.register(model)

    config = {
        "model": "bbdm",
        "variant": args.variant,
        "scope": args.scope,
        "input_modality": args.modality,
        "direction": "MM16 -> registered HE RGB",
        "data_root": str(data_root),
        "train_patches": len(train_dataset),
        "test_used_during_training": False,
        "validation_split": None,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "workers": args.workers,
        "optimizer": "Adam",
        "lr": args.lr,
        "betas": [0.9, 0.999],
        "seed": args.seed,
        "AMP": "bfloat16 autocast; FP32 parameters",
        "EMA_decay": 0.995,
        "gradient_clip_norm": 1.0,
        "checkpoint_policy": "latest every 20000 updates and final; no validation-based selection",
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    dump(out / "config.json", config)
    loss_log = (out / "loss.jsonl").open("a", encoding="utf-8", buffering=1)
    step, start_epoch, batch_in_epoch = 0, 0, 0

    def save_checkpoint(name):
        target = out / name
        temp = target.with_suffix(target.suffix + ".partial")
        ckpt = {
            "model_type": "bbdm",
            "variant": args.variant,
            "scope": args.scope,
            "input_modality": args.modality,
            "epoch": epoch,
            "step": step,
            "batch_in_epoch": batch_in_epoch,
            "model": model.state_dict(),
            "ema_shadow": ema.shadow,
            "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "config": config,
        }
        torch.save(ckpt, temp)
        os.replace(temp, target)

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        ema.shadow = {k: v.cuda() for k, v in ckpt["ema_shadow"].items()}
        step, start_epoch, batch_in_epoch = ckpt["step"], ckpt["epoch"], ckpt["batch_in_epoch"]
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        del ckpt

    dump(out / "status.json", {
        "state": "running",
        "model": "bbdm",
        "variant": args.variant,
        "scope": args.scope,
        "modality": args.modality,
        "epoch": start_epoch,
        "step": step,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S")
    })

    total_steps = args.epochs * (len(train_dataset) // args.batch_size)

    try:
        for epoch in range(start_epoch, args.epochs):
            generator = torch.Generator().manual_seed(args.seed + epoch)
            loader_kwargs["generator"] = generator
            loader = DataLoader(train_dataset, **loader_kwargs)
            model.train()
            for bi, batch in enumerate(loader):
                if epoch == start_epoch and bi < batch_in_epoch:
                    continue
                mm = batch["A"].cuda(non_blocking=True)
                he = batch["B"].cuda(non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model(x=he, y=mm)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                optimizer.step()
                ema.update(model)

                step += 1
                batch_in_epoch = bi + 1
                if step % 100 == 0:
                    record = {
                        "step": step,
                        "epoch": epoch + 1,
                        "loss": float(loss.detach()),
                        "grad_norm": norm,
                        "elapsed_s": round(time.time() - run_started, 1)
                    }
                    loss_log.write(json.dumps(record, allow_nan=False) + "\n")
                    print(json.dumps(record, allow_nan=False), flush=True)

                if step % 1000 == 0:
                    dump(out / "status.json", {
                        "state": "running",
                        "model": "bbdm",
                        "variant": args.variant,
                        "scope": args.scope,
                        "modality": args.modality,
                        "epoch": epoch + 1,
                        "step": step,
                        "total_steps": total_steps,
                        "elapsed_s": round(time.time() - run_started, 1),
                        "loss": float(loss.detach())
                    })

                if step and step % 20000 == 0:
                    save_checkpoint("latest.pth")

                if bi + 1 == len(loader):
                    batch_in_epoch = 0

            save_checkpoint("latest.pth")
            if (epoch + 1) % 10 == 0:
                save_checkpoint(f"epoch_{epoch + 1:03d}.pth")

            dump(out / "status.json", {
                "state": "running",
                "model": "bbdm",
                "variant": args.variant,
                "scope": args.scope,
                "modality": args.modality,
                "epoch": epoch + 1,
                "total_epochs": args.epochs,
                "step": step,
                "elapsed_s": round(time.time() - run_started, 1)
            })

        save_checkpoint("final.pth")
        dump(out / "status.json", {
            "state": "complete",
            "model": "bbdm",
            "variant": args.variant,
            "scope": args.scope,
            "modality": args.modality,
            "epoch": args.epochs,
            "step": step,
            "elapsed_s": round(time.time() - run_started, 1),
            "checkpoint": str(out / "final.pth")
        })
    except BaseException as exc:
        dump(out / "status.json", {
            "state": "failed",
            "model": "bbdm",
            "variant": args.variant,
            "scope": args.scope,
            "modality": args.modality,
            "epoch": epoch + 1,
            "step": step,
            "error": repr(exc),
            "elapsed_s": round(time.time() - run_started, 1)
        })
        traceback.print_exc()
        raise
    finally:
        loss_log.close()


if __name__ == "__main__":
    main()
