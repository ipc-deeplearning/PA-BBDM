"""
Cellpose-SAM Nucleus Segmentation & Evaluation Pipeline (Section 3.5, Table 4).

Evaluates nucleus segmentation consistency between ground-truth H&E images and
virtually stained H&E images across 7 metrics:
  Precision, Recall, F1, Detection Quality (DQ), Dice, IoU, and AJI (IoU threshold = 0.5).

Usage:
    python segmentation/evaluate_cellpose.py \
        --gt-dir ./eval_out/references \
        --pred-dir ./eval_out/generated \
        --out-dir ./eval_out/cellpose
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

try:
    from cellpose import models
except ImportError:
    print("Please install cellpose: pip install cellpose")
    sys.exit(1)

def compute_metrics(gt_mask, pred_mask, iou_thresh=0.5):
    """
    Computes Precision, Recall, F1, Detection Quality (DQ), Semantic Dice, Semantic IoU, and AJI.
    gt_mask, pred_mask: integer 2D arrays (0=bg, >0=instance IDs)
    """
    gt_ids = [i for i in np.unique(gt_mask) if i > 0]
    pred_ids = [j for j in np.unique(pred_mask) if j > 0]
    
    # 1. Semantic Dice and IoU
    gt_bin = (gt_mask > 0).astype(np.uint8)
    pred_bin = (pred_mask > 0).astype(np.uint8)
    intersection = np.sum((gt_bin == 1) & (pred_bin == 1))
    union = np.sum((gt_bin == 1) | (pred_bin == 1))
    semantic_iou = float(intersection / union) if union > 0 else 1.0
    sum_area = int(np.sum(gt_bin) + np.sum(pred_bin))
    semantic_dice = float(2 * intersection / sum_area) if sum_area > 0 else 1.0
    
    # 2. Instance matching for Precision, Recall, F1, DQ, and AJI
    tp = 0
    fn = 0
    matched_pred = set()
    used_pred_for_aji = set()
    
    aji_intersections = 0
    aji_unions = 0
    
    for gid in gt_ids:
        g_pixels = (gt_mask == gid)
        g_area = int(np.sum(g_pixels))
        
        best_iou = 0.0
        best_pid = None
        best_inter = 0
        best_union = 0
        
        overlapping_pids = np.unique(pred_mask[g_pixels])
        overlapping_pids = [p for p in overlapping_pids if p > 0]
        
        for pid in overlapping_pids:
            p_pixels = (pred_mask == pid)
            inter = int(np.sum(g_pixels & p_pixels))
            p_area = int(np.sum(p_pixels))
            u = g_area + p_area - inter
            iou = inter / u if u > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_pid = pid
                best_inter = inter
                best_union = u
                
        if best_iou > iou_thresh:
            tp += 1
            matched_pred.add(best_pid)
        else:
            fn += 1
            
        if best_pid is not None and best_pid not in used_pred_for_aji:
            aji_intersections += best_inter
            aji_unions += best_union
            used_pred_for_aji.add(best_pid)
        else:
            aji_unions += g_area

    fp = len(pred_ids) - len(matched_pred)
    
    for pid in pred_ids:
        if pid not in used_pred_for_aji:
            aji_unions += int(np.sum(pred_mask == pid))
            
    aji = float(aji_intersections / aji_unions) if aji_unions > 0 else (1.0 if len(gt_ids) == 0 and len(pred_ids) == 0 else 0.0)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if len(gt_ids) == 0 and len(pred_ids) == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if len(gt_ids) == 0 and len(pred_ids) == 0 else 0.0)
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    denom_dq = tp + 0.5 * fp + 0.5 * fn
    dq = float(tp / denom_dq) if denom_dq > 0 else (1.0 if len(gt_ids) == 0 and len(pred_ids) == 0 else 0.0)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dq": dq,
        "dice": semantic_dice,
        "iou": semantic_iou,
        "aji": aji,
        "gt_count": len(gt_ids),
        "pred_count": len(pred_ids),
        "tp": tp,
        "fp": fp,
        "fn": fn
    }

def create_overlay(gt_mask, pred_mask):
    """
    Creates overlay as described in Paper Paragraph 107 & 110:
    Cyan = Pred detected nuclei
    Magenta = GT detected nuclei
    White = Overlapping detected nuclei
    """
    gt_bin = (gt_mask > 0)
    pred_bin = (pred_mask > 0)
    
    h, w = gt_mask.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Cyan: (0, 255, 255)
    overlay[pred_bin & ~gt_bin] = [0, 255, 255]
    # Magenta: (255, 0, 255)
    overlay[gt_bin & ~pred_bin] = [255, 0, 255]
    # White: (255, 255, 255)
    overlay[gt_bin & pred_bin] = [255, 255, 255]
    
    return overlay

def segment_batch(model, img_paths, batch_size=16):
    """
    Runs Cellpose on a list of image paths in batches.
    Returns list of 2D uint16 masks.
    """
    results = []
    for i in range(0, len(img_paths), batch_size):
        chunk = img_paths[i:i+batch_size]
        imgs = [np.array(Image.open(p).convert("RGB")) for p in chunk]
        masks, flows, styles = model.eval(imgs, batch_size=len(imgs), channels=[0, 0])
        for m in masks:
            results.append(m.astype(np.uint16))
    return results

def segment_dir(model, img_dir: Path, mask_dir: Path, batch_size: int = 16):
    mask_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(img_dir.glob("*.png"))
    masks_map = {}
    to_run = []
    for p in paths:
        save_p = mask_dir / p.name
        if save_p.is_file():
            masks_map[p.name] = np.array(Image.open(save_p))
        else:
            to_run.append((p, save_p))
    for i in range(0, len(to_run), batch_size):
        chunk = to_run[i:i + batch_size]
        t0 = time.time()
        masks = segment_batch(model, [c[0] for c in chunk], batch_size=len(chunk))
        dt = time.time() - t0
        for (p, save_p), m in zip(chunk, masks):
            Image.fromarray(m).save(save_p)
            masks_map[p.name] = m
        print(f"  Segmented [{i + len(chunk)}/{len(to_run)}] in {dt:.1f}s")
    return masks_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, required=True, help="Directory of ground-truth H&E PNG patches")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory of virtually stained H&E PNG patches")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for masks, overlays, and metrics")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true", help="Run Cellpose on CPU instead of GPU")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = models.CellposeModel(gpu=not args.cpu, model_type="nuclei")

    print(f"[1/2] Segmenting ground-truth H&E patches from {args.gt_dir}...")
    gt_masks = segment_dir(model, args.gt_dir.resolve(), out_dir / "gt_masks", args.batch_size)

    print(f"[2/2] Segmenting predicted H&E patches from {args.pred_dir}...")
    pred_masks = segment_dir(model, args.pred_dir.resolve(), out_dir / "pred_masks", args.batch_size)

    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    patch_metrics = []
    for name, pred_m in sorted(pred_masks.items()):
        gt_m = gt_masks.get(name)
        if gt_m is None:
            continue
        Image.fromarray(create_overlay(gt_m, pred_m)).save(overlays_dir / name)
        met = compute_metrics(gt_m, pred_m, iou_thresh=args.iou_thresh)
        met["patch"] = name
        patch_metrics.append(met)

    if not patch_metrics:
        raise RuntimeError("No matching filenames found between --gt-dir and --pred-dir")

    csv_file = out_dir / "metrics_per_patch.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["patch", "precision", "recall", "f1", "dq", "dice", "iou", "aji", "gt_count", "pred_count", "tp", "fp", "fn"],
        )
        writer.writeheader()
        writer.writerows(patch_metrics)

    summary = {
        "num_patches": len(patch_metrics),
        "iou_thresh": args.iou_thresh,
    }
    for k in ("precision", "recall", "f1", "dq", "dice", "iou", "aji"):
        vals = [m[k] for m in patch_metrics]
        summary[k] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Precision={summary['precision']:.4f} Recall={summary['recall']:.4f} F1={summary['f1']:.4f} "
          f"DQ={summary['dq']:.4f} Dice={summary['dice']:.4f} IoU={summary['iou']:.4f} AJI={summary['aji']:.4f}")


if __name__ == "__main__":
    main()
