"""Prepare 256x256 (stride=128) training/testing patches from kutenn/pa-dataset.

Expected input directory (downloaded from https://huggingface.co/datasets/kutenn/pa-dataset):
    <hf_dir>/
      splits/
        mouse_fov_split.csv
        human_fov_split.csv
        human_loocv_folds.csv
      mouse_liver/mouse_01.tar.gz ... mouse_07.tar.gz
      human_liver/patient_01.tar.gz ... patient_10.tar.gz

Usage:
    python scripts/prepare_dataset.py --hf-dir /path/to/pa-dataset --out-dir ./data
    python scripts/prepare_dataset.py --hf-dir /path/to/pa-dataset --out-dir ./data_loocv_fold0 --loocv-fold 0
"""
import argparse
import csv
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

CHANNELS = (
    "M11", "M12", "M13", "M14",
    "M21", "M22", "M23", "M24",
    "M31", "M32", "M33", "M34",
    "M41", "M42", "M43", "M44",
)
PATCH_SIZE = 256
STRIDE = 128


def extract_archives(archive_dir: Path, extract_dir: Path):
    extract_dir.mkdir(parents=True, exist_ok=True)
    for tar_path in sorted(archive_dir.glob("*.tar.gz")):
        stem = tar_path.name[:-7]
        if (extract_dir / stem).is_dir():
            continue
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(extract_dir)


def load_split_map(split_csv: Path, loocv_fold: int | None = None):
    split_map = {}
    with split_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            case_id = row.get("case_id") or row.get("subject_id") or row.get("patient_id") or row.get("mouse_id")
            field_id = row["field_id"]
            if loocv_fold is not None and "fold" in row:
                split = "test" if int(row["fold"]) == loocv_fold else "train"
            else:
                split = row["split"]
            split_map[(case_id, field_id)] = split
    return split_map


def tile_fov(fov_dir: Path, out_scope: Path, case_id: str, field_id: str, split: str, stage: str):
    he_name = "HE_coarse.png" if stage == "coarse" and (fov_dir / "HE_coarse.png").is_file() else "HE_registered.png"
    bf_candidates = ["BF_coarse.png"] if stage == "coarse" else ["BF_registered.png", "BF.png"]
    bf_name = next((n for n in bf_candidates if (fov_dir / n).is_file()), None)

    he_img = np.asarray(Image.open(fov_dir / he_name).convert("RGB"), dtype=np.uint8)
    bf_img = np.asarray(Image.open(fov_dir / bf_name).convert("RGB"), dtype=np.uint8) if bf_name else None
    mm_imgs = [np.asarray(Image.open(fov_dir / f"{ch}.tif"), dtype=np.uint16) for ch in CHANNELS]

    H, W = he_img.shape[:2]
    rows = []
    idx = 0
    for y in range(0, H - PATCH_SIZE + 1, STRIDE):
        for x in range(0, W - PATCH_SIZE + 1, STRIDE):
            tile_id = f"r{y:04d}_c{x:04d}"
            rel_mm = Path(split) / "MM" / case_id / field_id / tile_id
            rel_he = Path(split) / "HE" / f"{case_id}__{field_id}__{tile_id}.png"
            rel_bf = Path(split) / "BF" / f"{case_id}__{field_id}__{tile_id}.png"

            (out_scope / rel_mm).mkdir(parents=True, exist_ok=True)
            (out_scope / rel_he).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(he_img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]).save(out_scope / rel_he)
            if bf_img is not None:
                (out_scope / rel_bf).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(bf_img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]).save(out_scope / rel_bf)
            for ch, arr in zip(CHANNELS, mm_imgs):
                Image.fromarray(arr[y:y+PATCH_SIZE, x:x+PATCH_SIZE]).save(out_scope / rel_mm / f"{ch}.png")

            rows.append({
                "case_id": case_id,
                "field_id": field_id,
                "tile_id": tile_id,
                "split": split,
                "MM_patch_dir": rel_mm.as_posix(),
                "HE_patch": rel_he.as_posix(),
                "BF_patch": rel_bf.as_posix() if bf_img is not None else "",
            })
            idx += 1
    return rows


def process_cohort(raw_dir: Path, split_csv: Path, out_scope: Path, stage: str, loocv_fold: int | None = None):
    out_scope.mkdir(parents=True, exist_ok=True)
    split_map = load_split_map(split_csv, loocv_fold=loocv_fold)
    fov_rows = []
    patch_rows = []
    for (case_id, field_id), split in tqdm(sorted(split_map.items()), desc=out_scope.name):
        fov_dir = raw_dir / case_id / field_id
        if not fov_dir.is_dir():
            raise FileNotFoundError(f"Missing extracted FOV directory: {fov_dir}")
        fov_rows.append({"case_id": case_id, "field_id": field_id, "split": split})
        patch_rows.extend(tile_fov(fov_dir, out_scope, case_id, field_id, split, stage))

    with (out_scope / "fov_split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "field_id", "split"])
        w.writeheader()
        w.writerows(fov_rows)
    with (out_scope / "patch_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "field_id", "tile_id", "split", "MM_patch_dir", "HE_patch", "BF_patch"])
        w.writeheader()
        w.writerows(patch_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-dir", type=Path, required=True, help="Path to downloaded kutenn/pa-dataset directory")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for tiled 256x256 patches")
    p.add_argument("--stage", choices=("fine", "coarse"), default="fine", help="Use finely or coarsely registered targets")
    p.add_argument("--loocv-fold", type=int, default=None, help="If set (0..9), prepare human_liver with LOOCV fold")
    args = p.parse_args()

    hf_dir = args.hf_dir.resolve()
    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "_extracted"

    if args.loocv_fold is None:
        extract_archives(hf_dir / "mouse_liver", raw_dir / "mouse_liver")
        process_cohort(raw_dir / "mouse_liver", hf_dir / "splits" / "mouse_fov_split.csv", out_dir / "mouse_liver", args.stage)
        extract_archives(hf_dir / "human_liver", raw_dir / "human_liver")
        process_cohort(raw_dir / "human_liver", hf_dir / "splits" / "human_fov_split.csv", out_dir / "human_liver", args.stage)
    else:
        extract_archives(hf_dir / "human_liver", raw_dir / "human_liver")
        process_cohort(raw_dir / "human_liver", hf_dir / "splits" / "human_loocv_folds.csv", out_dir / "human_liver", args.stage, loocv_fold=args.loocv_fold)


if __name__ == "__main__":
    main()
