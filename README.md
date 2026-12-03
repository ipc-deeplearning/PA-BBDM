# PA-BBDM: Polarization-Aware Brownian Bridge Diffusion Model for Virtual H&E Staining

Official PyTorch implementation for the *Medical Image Analysis* manuscript:

> **Leveraging Polarimetric Specificity for High-Fidelity Virtual H&E Staining in Label-Free Subcellular Imaging of Tissue Slides**
>
> Jie Xu, Liyao Chen, Zhenxi Chen, Siyuan Li, Shengjie Fang, Yimei Lai, Jindong Tian\*, Teng Wei\*

[![Code](https://img.shields.io/badge/GitHub-PA--BBDM-black)](https://github.com/ipc-deeplearning/PA-BBDM)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/kutenn/pa-dataset)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

## Overview

We propose **PA-BBDM** (Polarization-Aware Brownian Bridge Diffusion Model) for label-free virtual H&E staining from **16-channel Mueller matrix (MM)** polarimetric images:

1. **Polarization-Aware Brownian Bridge Diffusion Model (`pabbdm/pa_paper.py`)**:
   - **Channel Self-Attention Module (CSAM)**: Models physical coupling across the 16 Mueller matrix channels via a learnable cross-channel correlation matrix (`64 -> 32` Q/K projection).
   - **Bottleneck Cross-Attention Mechanism (BCAM)**: Injects refined polarization priors into the UNet bottleneck (`8` heads × `64` dim at `32×32` resolution) to guide the Brownian bridge denoising trajectory (`T = 1000`, `200` sampling steps).
2. **Evaluation (`evaluate.py`, `segmentation/evaluate_cellpose.py`)**:
   - 8 image-quality metrics: PSNR, SSIM, MS-SSIM, MAE, DISTS, LPIPS, FID, and KID (InceptionV3 at `299×299`).
   - Downstream Cellpose nucleus segmentation across 7 metrics: Precision, Recall, F1, DQ, Dice, IoU, and AJI (`IoU >= 0.5`).

---

## Dataset

The anonymized datasets and official splits are publicly available on Hugging Face:
**[https://huggingface.co/datasets/kutenn/pa-dataset](https://huggingface.co/datasets/kutenn/pa-dataset)** (CC BY-NC 4.0)

| Cohort | Subjects | Sections | FOVs (`2048×2048`) | `256×256` Patches (`stride=128`) | Split Protocol |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mouse Liver** (`mouse_01`–`mouse_07`) | 7 mice | 7 | 63 (56 train / 7 test) | 14,175 (12,600 train / 1,575 test) | FOV-level split |
| **Human Liver** (`patient_01`–`patient_10`) | 10 patients | 10 | 90 (80 train / 10 test) | 20,250 (18,000 train / 2,250 test) | FOV-level & 10-fold LOOCV |

### Download & Prepare Patches

```bash
# Download dataset from Hugging Face
huggingface-cli download kutenn/pa-dataset --repo-type dataset --local-dir ./pa-dataset

# Tile 2048x2048 FOVs into 256x256 (stride=128) patches using official splits
python scripts/prepare_dataset.py --hf-dir ./pa-dataset --out-dir ./data

# Or prepare a specific fold (0..9) for 10-fold leave-one-patient-out cross-validation:
python scripts/prepare_dataset.py --hf-dir ./pa-dataset --out-dir ./data_loocv_fold0 --loocv-fold 0
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Training PA-BBDM & Ablations

All diffusion models are trained for `50` epochs with `batch_size=4`, Adam (`lr=1e-4`, `β1=0.9`, `β2=0.999`), `bfloat16` mixed precision, gradient-norm clipping (`1.0`), and EMA (`decay=0.995`). Five fixed random seeds (`42`–`46`) are used for independent runs.

```bash
# PA-BBDM (Ours, full 16-channel MM) on mouse liver
python train.py --variant pa --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/pa_mouse_mm16_seed42 --seed 42

# Ablation variants: bbdm (baseline), bcam (BCAM-BBDM), csam (CSAM-BBDM)
python train.py --variant bcam --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/bcam_mouse_seed42 --seed 42
python train.py --variant csam --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/csam_mouse_seed42 --seed 42
python train.py --variant bbdm --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/bbdm_mouse_seed42 --seed 42

# Input modality comparison: bf_rgb (Brightfield) or m11 (single-channel M11)
python train.py --variant pa --scope mouse_normal --modality bf_rgb --data-root ./data --out-dir ./runs/pa_mouse_bf_seed42 --seed 42
python train.py --variant pa --scope mouse_normal --modality m11 --data-root ./data --out-dir ./runs/pa_mouse_m11_seed42 --seed 42

# Human pathological liver (FOV-level or LOOCV fold)
python train.py --variant pa --scope human_liver --modality mm16 --data-root ./data --out-dir ./runs/pa_human_mm16_seed42 --seed 42
```

### 2. Training Baseline GANs (Pix2pix, Reg-GAN, BicycleGAN)

```bash
python train_gan.py --model pix2pix --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/pix2pix_seed42 --seed 42
python train_gan.py --model reggan --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/reggan_seed42 --seed 42
python train_gan.py --model bicyclegan --scope mouse_normal --modality mm16 --data-root ./data --out-dir ./runs/bicyclegan_seed42 --seed 42
```

### 3. Evaluation (8 Image-Quality Metrics)

Using the final 50th-epoch EMA checkpoint (no test-set-based early stopping):

```bash
# Evaluate PA-BBDM / ablations
python evaluate.py --variant pa --scope mouse_normal --modality mm16 --data-root ./data --checkpoint ./runs/pa_mouse_mm16_seed42/final.pth --out-dir ./eval_out/pa_mouse_seed42

# Evaluate GAN baselines
python evaluate_gan.py --model reggan --scope mouse_normal --modality mm16 --data-root ./data --checkpoint ./runs/reggan_seed42/final.pth --out-dir ./eval_out/reggan_seed42
```

### 4. Downstream Nucleus Segmentation (Cellpose)

```bash
python segmentation/evaluate_cellpose.py \
    --gt-dir ./eval_out/pa_mouse_seed42/references \
    --pred-dir ./eval_out/pa_mouse_seed42/generated \
    --out-dir ./eval_out/pa_mouse_seed42/cellpose
```

---

## Main Results

### Mouse Liver Cohort (Mean ± SD over 5 independent runs, seeds 42–46)

| Method | PSNR ↑ | SSIM ↑ | MS-SSIM ↑ | MAE ↓ | DISTS ↓ | LPIPS ↓ | FID ↓ | KID ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pix2pix | 20.95 ± 0.56 | 0.6540 ± 0.0394 | 0.7121 ± 0.0374 | 0.0660 ± 0.0047 | 0.1509 ± 0.0108 | 0.2067 ± 0.0187 | 22.80 ± 11.71 | 0.0152 ± 0.0100 |
| Reg-GAN | 22.86 ± 0.08 | 0.7069 ± 0.0064 | 0.8117 ± 0.0043 | 0.0521 ± 0.0004 | 0.1152 ± 0.0025 | 0.1556 ± 0.0049 | 14.13 ± 3.91 | 0.0100 ± 0.0056 |
| BicycleGAN | 20.66 ± 0.79 | 0.6496 ± 0.0449 | 0.7106 ± 0.0517 | 0.0713 ± 0.0083 | 0.1602 ± 0.0200 | 0.1999 ± 0.0204 | 21.06 ± 9.36 | 0.0131 ± 0.0058 |
| **PA-BBDM (Ours)** | **25.38 ± 0.06** | **0.8383 ± 0.0010** | **0.8826 ± 0.0005** | **0.0372 ± 0.0003** | **0.0901 ± 0.0006** | **0.1071 ± 0.0003** | **10.37 ± 0.60** | **0.0066 ± 0.0008** |

### Human Pathological Liver Cohort

| Split Protocol | Input | PSNR ↑ | SSIM ↑ | MS-SSIM ↑ | MAE ↓ | DISTS ↓ | LPIPS ↓ | FID ↓ | KID ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FOV-level | BF | 14.41 | 0.1639 | 0.1383 | 0.1404 | 0.2256 | 0.3078 | 43.03 | 0.0434 |
| FOV-level | **MM** | **22.07** | **0.7736** | **0.8697** | **0.0522** | **0.1129** | **0.1318** | **9.29** | **0.0029** |
| 10-fold LOOCV | BF | 14.13 ± 0.94 | 0.1640 ± 0.0279 | 0.1408 ± 0.0191 | 0.1460 ± 0.0180 | 0.2520 ± 0.0144 | 0.3311 ± 0.0203 | 80.52 ± 21.98 | 0.0986 ± 0.0389 |
| 10-fold LOOCV | **MM** | **20.63 ± 0.91** | **0.7206 ± 0.0426** | **0.8278 ± 0.0194** | **0.0628 ± 0.0068** | **0.1353 ± 0.0137** | **0.1594 ± 0.0145** | **19.15 ± 7.29** | **0.0147 ± 0.0090** |

---

## Ethics Approval

- **Mouse liver sections**: Approved by the Biomedical Research Ethics Committee of Gannan Medical University (approval No. `2025552`).
- **Human liver sections**: Approved by the Scientific Research Ethics Committee of the First Affiliated Hospital of Gannan Medical University (approval No. `2026387`), with written informed consent waived due to the retrospective nature of the study. All human samples are fully de-identified.

## Acknowledgements

This codebase builds upon [BBDM](https://github.com/xuekt98/BBDM), [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix), [BicycleGAN](https://github.com/junyanz/BicycleGAN), [Reg-GAN](https://github.com/Kid-Lisk/Reg-GAN), and [Cellpose](https://github.com/MouseLand/cellpose).
