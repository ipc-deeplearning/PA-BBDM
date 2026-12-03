"""Lazy FOV128 reader for registered MM/HE/BF PNG patches."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CHANNELS = (
    "M11", "M12", "M13", "M14",
    "M21", "M22", "M23", "M24",
    "M31", "M32", "M33", "M34",
    "M41", "M42", "M43", "M44",
)
SCOPE_DIR = {"mouse_normal": ("mouse_liver", "01_鼠肝数据集"), "human_liver": ("human_liver", "02_人肝数据集")}


class FOV128Dataset(Dataset):
    """Train/test reader for registered MM/HE/BF 256x256 patches."""

    def __init__(self, root, phase="train", scope="mouse_normal", modality="mm16"):
        self.root = Path(root).resolve()
        if phase not in ("train", "test"):
            raise ValueError("Only the frozen train and test splits are available; no validation split is used.")
        if scope not in (*SCOPE_DIR, "mixed"):
            raise ValueError(f"Unknown dataset scope: {scope}")
        if modality not in ("mm16", "m11", "bf_rgb"):
            raise ValueError(f"Unknown input modality: {modality}")
        self.phase, self.scope, self.modality = phase, scope, modality
        scopes = tuple(SCOPE_DIR) if scope == "mixed" else (scope,)
        self.rows = []
        self.scope_roots = {}
        self.split_sha256 = {}

        for name in scopes:
            base = next((self.root / d for d in SCOPE_DIR[name] if (self.root / d).is_dir()), None)
            if base is None:
                raise FileNotFoundError(f"Missing dataset folder for {name} under {self.root}")
            self.scope_roots[name] = base
            index = base / "patch_manifest.csv"
            self.split_sha256[name] = hashlib.sha256(index.read_bytes()).hexdigest()
            fov_csv = base / "fov_split.csv" if (base / "fov_split.csv").is_file() else base / "FOV划分.csv"
            with fov_csv.open(encoding="utf-8-sig", newline="") as stream:
                fov_rows = list(csv.DictReader(stream))
            ranks = {(r["case_id"], r["field_id"]): int(r.get("rank_within_case", 0) or 0) for r in fov_rows}
            fov_splits = {(r["case_id"], r["field_id"]): r["split"] for r in fov_rows}
            with index.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["split"] != phase:
                        continue
                    key = (row["case_id"], row["field_id"])
                    if key not in ranks or fov_splits[key] != phase:
                        raise ValueError(f"Patch/FOV split mismatch: {name}/{key}")
                    row["_scope"] = name
                    row["_scope_root"] = str(base)
                    row["_rank"] = ranks[key]
                    row["_sample_id"] = "__".join((name, row["case_id"], row["field_id"], row["tile_id"]))
                    self.rows.append(row)

        self.rows.sort(key=lambda r: r["_sample_id"])
        self.entries = self.rows
        if not self.rows:
            raise ValueError(f"No patches found for {scope}/{phase} under {self.root}")
        self.partitions = {phase: sorted({r["case_id"] + "/" + r["field_id"] for r in self.rows})}

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _read_rgb(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, index):
        row = self.rows[index]
        base = Path(row["_scope_root"])
        mm_dir = base / row["MM_patch_dir"]
        if self.modality == "bf_rgb":
            bf_path = base / row["BF_patch"]
            rgb = self._read_rgb(bf_path).astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0
            gray = (rgb * np.asarray([0.299, 0.587, 0.114], dtype=np.float32)[:, None, None]).sum(0, keepdims=True)
            a = np.concatenate((gray, np.tile(rgb, (5, 1, 1))), axis=0)
            a_path = bf_path
        else:
            mm = np.stack([
                np.asarray(Image.open(mm_dir / (name + ".png")), dtype=np.uint16)
                for name in CHANNELS
            ]).astype(np.float32)
            mm = np.clip(mm / 65535.0 * 2.0 - 1.0, -1.0, 1.0)
            if mm.shape != (16, 256, 256):
                raise ValueError(f"Invalid MM16 patch: {mm.shape} at {mm_dir}")
            if self.modality == "m11":
                mm = np.repeat(mm[:1], 16, axis=0)
            a = mm
            a_path = mm_dir

        he_path = base / row["HE_patch"]
        he = self._read_rgb(he_path).astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        if a.shape != (16, 256, 256) or he.shape != (3, 256, 256):
            raise ValueError(f"Bad pair shapes: A={a.shape}, B={he.shape}, {row['_sample_id']}")
        return {
            "A": torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)),
            "B": torch.from_numpy(np.ascontiguousarray(he, dtype=np.float32)),
            "A_paths": str(a_path),
            "B_paths": str(he_path),
            "sample_id": row["_sample_id"],
            "source_id": row["case_id"] + "/" + row["field_id"],
            "dataset": row["_scope"],
            "rank_within_case": row["_rank"],
        }
