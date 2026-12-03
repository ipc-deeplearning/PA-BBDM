"""Evaluate a trained BBDM/PA-BBDM model on the frozen PCA-rank-1 FOV128 test split."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

from train import create_diffusion_model
from fov128_dataset import FOV128Dataset


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("pa", "bbdm", "bcam", "csam"), required=True)
    p.add_argument("--scope", choices=("mouse_normal", "human_liver", "mixed"), default="mouse_normal")
    p.add_argument("--modality", choices=("mm16", "m11", "bf_rgb"), default="mm16")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for FOV128 test evaluation")

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def status(**values):
        dump(out / "status.json", {"elapsed_s": round(time.time() - started, 1), **values})

    dump(out / "status.json", {"state": "initializing", "variant": args.variant, "scope": args.scope,
                               "checkpoint": str(args.checkpoint), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})

    ckpt_path = args.checkpoint.resolve()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = create_diffusion_model(args.variant)
    if "ema_shadow" in ckpt:
        model.load_state_dict(ckpt["ema_shadow"], strict=False)
    elif "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)
    model = model.cuda().eval()

    ds = FOV128Dataset(args.data_root.resolve(), phase="test", scope=args.scope, modality=args.modality)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    generated = out / "generated"
    references = out / "references"
    generated.mkdir(exist_ok=True)
    references.mkdir(exist_ok=True)

    config = {
        "model": "bbdm",
        "variant": args.variant,
        "scope": args.scope,
        "input_modality": args.modality,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path),
        "data_root": str(args.data_root.resolve()),
        "test_patches": len(ds),
        "batch_size": args.batch_size,
    }
    dump(out / "config.json", config)

    try:
        import lpips
        from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
        perceptual = lpips.LPIPS(net="alex", version="0.1", verbose=False).cuda().eval()
        rows = []
        status(state="sampling_and_evaluating", completed=0, total=len(ds))

        with torch.inference_mode():
            for batch_idx, batch in enumerate(loader):
                A = batch["A"].cuda(non_blocking=True)
                pred = model.p_sample_loop(A)

                if pred.shape != (len(batch["sample_id"]), 3, 256, 256) or not torch.isfinite(pred).all():
                    raise RuntimeError(f"Invalid model output at batch {batch_idx}")

                pred_u8 = ((pred.float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy().transpose(0, 2, 3, 1)
                real_u8 = np.stack([
                    np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
                    for path in batch["B_paths"]
                ])

                pred_t = torch.from_numpy(pred_u8.copy()).permute(0, 3, 1, 2).cuda().float() / 255.0
                real_t = torch.from_numpy(real_u8.copy()).permute(0, 3, 1, 2).cuda().float() / 255.0

                with torch.autocast("cuda", enabled=False):
                    lp = perceptual(pred_t * 2 - 1, real_t * 2 - 1).reshape(-1).cpu().tolist()
                    ms = ms_ssim(pred_t, real_t, data_range=1.0, reduction="none").reshape(-1).cpu().tolist()

                names = batch["sample_id"]
                for j, name in enumerate(names):
                    gen_path = generated / (name + ".png")
                    ref_path = references / (name + ".png")
                    Image.fromarray(pred_u8[j]).save(gen_path)
                    source = Path(batch["B_paths"][j])
                    try:
                        os.link(source, ref_path)
                    except OSError:
                        shutil.copyfile(source, ref_path)

                    a = pred_u8[j].astype(np.float64) / 255.0
                    b = real_u8[j].astype(np.float64) / 255.0
                    mse = float(np.mean((a - b) ** 2))
                    mae = float(np.mean(np.abs(a - b)))
                    source_id = batch["source_id"][j]
                    case_id, field_id = source_id.split("/", 1)
                    rows.append({
                        "sample_id": name, "case_id": case_id, "field_id": field_id,
                        "source_id": source_id, "rank_within_case": int(batch["rank_within_case"][j]),
                        "generated": str(gen_path), "reference": str(source),
                        "PSNR": 10 * math.log10(1.0 / mse) if mse else 99.0,
                        "SSIM": float(structural_similarity(a, b, data_range=1.0, channel_axis=-1,
                                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
                        "MS_SSIM": float(ms[j]), "LPIPS": float(lp[j]), "MAE": mae,
                        "MSE": mse, "RMSE": math.sqrt(mse),
                    })

                status(state="sampling_and_evaluating", completed=len(rows), total=len(ds),
                       batch=batch_idx + 1, batches=len(loader))
                print(json.dumps({"completed": len(rows), "total": len(ds), "elapsed_s": round(time.time() - started, 1)}), flush=True)

        assert len(rows) == len(ds)

        with (out / "per_patch.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        status(state="DISTS", completed=len(ds), total=len(ds))
        from torchmetrics.functional.image.dists import DISTSNetwork
        dists = DISTSNetwork().cuda().eval()
        dists_values = []
        with torch.inference_mode():
            for start in range(0, len(rows), 16):
                chunk = rows[start:start + 16]
                x = torch.stack([torch.from_numpy(np.asarray(Image.open(r["generated"]).convert("RGB")).copy()).permute(2, 0, 1) for r in chunk]).cuda().float() / 255.0
                y = torch.stack([torch.from_numpy(np.asarray(Image.open(r["reference"]).convert("RGB")).copy()).permute(2, 0, 1) for r in chunk]).cuda().float() / 255.0
                values = dists(x, y).reshape(-1).cpu().tolist()
                dists_values.extend(float(v) for v in values)

        for row, value in zip(rows, dists_values):
            row["DISTS"] = value
        with (out / "per_patch.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        del dists, perceptual, model
        torch.cuda.empty_cache()

        status(state="FID_KID", completed=len(ds), total=len(ds))
        import torch_fidelity
        distribution = torch_fidelity.calculate_metrics(
            input1=str(generated), input2=str(references), cuda=True, batch_size=32,
            fid=True, kid=True, isc=False, prc=False, kid_subsets=100, kid_subset_size=1000,
            rng_seed=42, cache=False, verbose=False,
        )

        metrics = ["PSNR", "SSIM", "MS_SSIM", "LPIPS", "DISTS", "MAE", "MSE", "RMSE"]
        fov_rows = {}
        for row in rows:
            fov_rows.setdefault(row["source_id"], []).append(row)
        per_fov = {
            fov: {"n": len(group), **{metric: float(np.mean([r[metric] for r in group])) for metric in metrics}}
            for fov, group in sorted(fov_rows.items())
        }
        rng = np.random.default_rng(42)
        fovs = sorted(per_fov)
        boot = rng.integers(0, len(fovs), size=(10000, len(fovs)))
        paired = {}
        for metric in metrics:
            values = np.asarray([r[metric] for r in rows], dtype=np.float64)
            fov_means = np.asarray([per_fov[f][metric] for f in fovs], dtype=np.float64)
            paired[metric] = {
                "mean": float(values.mean()), "std": float(values.std(ddof=1)),
                "median": float(np.median(values)),
                "fov_cluster_bootstrap_95ci": np.quantile(fov_means[boot].mean(axis=1), [0.025, 0.975]).tolist(),
            }

        summary = {
            "config": config, "distribution": distribution, "paired": paired,
            "by_fov": per_fov,
            "global_PSNR_from_MSE": 10 * math.log10(1.0 / paired["MSE"]["mean"]),
            "global_RMSE_from_MSE": math.sqrt(paired["MSE"]["mean"]),
        }
        dump(out / "summary.json", summary)

        with (out / "per_fov.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_id", "n"] + metrics)
            writer.writeheader()
            for fov, values in per_fov.items():
                writer.writerow({"source_id": fov, **values})

        lines = [f"# {args.variant.upper()} final — FOV128 test metrics", "",
                 f"Scope: {args.scope}; Modality: {args.modality}; 1,575 test patches from held-out PCA-rank-1 FOVs.", "",
                 "| Metric | Mean ± SD | FOV-cluster bootstrap 95% CI |", "|---|---:|---:|"]
        for metric in metrics:
            ci = paired[metric]["fov_cluster_bootstrap_95ci"]
            lines.append(f"| {metric} | {paired[metric]['mean']:.6f} ± {paired[metric]['std']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] |")
        lines.extend(["", f"FID: {distribution['frechet_inception_distance']:.6f}",
                      f"KID: {distribution['kernel_inception_distance_mean']:.8f} ± {distribution['kernel_inception_distance_std']:.8f}"])
        (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        status(state="complete", completed=len(ds), total=len(ds), distribution=distribution,
               paired_means={key: value["mean"] for key, value in paired.items()})
        print("Evaluation complete! Output written to", out)
    except BaseException as exc:
        status(state="failed", error=repr(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
