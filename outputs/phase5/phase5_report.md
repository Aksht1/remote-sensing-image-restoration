# Phase 5 Report: PyTorch Dataset, DataLoader & Model Architectures

**Project:** Deep Learning Based Image Restoration for Remote Sensing Images  
**Dataset:** NWPU-RESISC45 Remote Sensing Scene Benchmark  
**Phase:** 5 (Pipeline & Model Architecture Development)  
**Execution Environment:** Windows AMD64 CPU / Ready for Kaggle GPU  

---

## 1. Executive Summary

Phase 5 has successfully implemented and verified the deep learning data pipeline and model architectures for the NWPU-RESISC45 satellite image restoration system in strict accordance with the Project Requirements Document (PRD).

1. **PyTorch Dataset (`src/dataset.py`):** Manifest-driven, supports independent noise evaluation for $\sigma \in \{10, 25, 50\}$, normalizes images to float32 $[0.0, 1.0]$, and includes synchronized spatial data augmentations (flips and 90-degree rotations).
2. **PyTorch DataLoader (`src/dataloader.py`):** Multi-split factory supporting configurable batch sizes, worker initialization seeding, shuffle control (shuffling strictly restricted to training), and safe multi-threading on Windows AMD64.
3. **CNN Denoiser Baseline (`src/models/cnn_denoiser.py`):** Lightweight 7-layer residual convolutional neural network with 188,483 parameters designed for fast local and edge restoration.
4. **U-Net Primary Architecture (`src/models/unet.py`):** Multi-scale 4-level encoder-decoder network with skip connections, bottleneck representation, and 31,037,763 parameters designed to preserve fine geographical infrastructure.
5. **Configuration (`configs/config.yaml`):** Comprehensive hyperparameter, architecture, and pipeline configuration schema.
6. **Smoke-Test Suite (`src/test_pipeline.py`):** 100% pass rate across all 12 validation checks with zero NaN/Inf values.

---

## 2. Dataset & DataLoader Design

### 2.1 Custom Dataset (`RemoteSensingDenoisingDataset`)
- **Manifest Integration:** Reads from `data/processed/dataset_manifest.csv` to ensure strictly zero data leakage across splits.
- **Split Management:**
  - Training: 22,050 images (490 images $\times$ 45 categories)
  - Validation: 4,725 images (105 images $\times$ 45 categories)
  - Testing: 4,725 images (105 images $\times$ 45 categories)
- **Noise Flexibility:** Supports single sigma selection ($\sigma=10, 25, 50$), multi-sigma lists, or mixed regimes.
- **Synchronized Data Augmentation:** Spatial transformations (horizontal flip $p=0.5$, vertical flip $p=0.5$, random 90-degree rotation $p=0.5$) are applied identically to clean and noisy pairs simultaneously.
- **Data Contract:** Each sample returns:
  - `noisy`: Tensor of shape `[3, 256, 256]`, dtype `torch.float32`, normalized to $[0.0, 1.0]$
  - `clean`: Tensor of shape `[3, 256, 256]`, dtype `torch.float32`, normalized to $[0.0, 1.0]$
  - `metadata`: `image_id`, `category`, `sigma`, `clean_path`, `noisy_path`

### 2.2 DataLoader Pipeline (`get_dataloaders`)
- **Batch Size:** Configurable (default: 16).
- **Shuffle Policy:** `shuffle=True` strictly for Training; `shuffle=False` for Validation and Testing to ensure deterministic metric evaluation.
- **Reproducibility:** Seeded with random seed 42 via `torch.Generator` and custom `worker_init_fn`.
- **Platform Safety:** `num_workers=0` default on Windows to avoid IPC pipe serialization overhead; supports scaling to 2–4 workers in Kaggle Linux GPU environments.

---

## 3. Model Architectures

### 3.1 Model 1: CNN Baseline Denoiser (`CNNDenoiser`)

A clean, modular convolutional network following residual learning principles:

```
Input: [B, 3, 256, 256]
   │
   ▼
[Conv2d (3 -> 64, 3x3, pad 1) + ReLU]             <-- Feature Extraction
   │
   ▼
[Conv2d (64 -> 64, 3x3, pad 1) + BatchNorm + ReLU] x 5 <-- Deep Feature Processing
   │
   ▼
[Conv2d (64 -> 3, 3x3, pad 1)]                     <-- Reconstruction
   │
   ▼
Residual Subtraction: x_clean = clamp(x_noisy - noise_pred, 0.0, 1.0)
   │
   ▼
Output: [B, 3, 256, 256]
```

- **Total Layers:** 7 convolutional layers.
- **Parameters:** 188,483 (~0.19 Million parameters).
- **Role:** Fast, lightweight baseline to evaluate single-scale spatial filtering against multi-scale architectures.

---

### 3.2 Model 2: U-Net Architecture (`UNet`)

An encoder-decoder architecture with lateral skip connections designed for complex multi-scale remote sensing imagery:

```
Encoder (Downsampling):
Level 1: [B, 3, 256, 256]   ──> DoubleConv(3, 64)   ──> [B, 64, 256, 256]  ──┐ (Skip 1)
Level 2: [B, 64, 128, 128]  ──> DoubleConv(64, 128) ──> [B, 128, 128, 128] ──┤ (Skip 2)
Level 3: [B, 128, 64, 64]   ──> DoubleConv(128, 256)──> [B, 256, 64, 64]   ──┤ (Skip 3)
Level 4: [B, 256, 32, 32]   ──> DoubleConv(256, 512)──> [B, 512, 32, 32]   ──┤ (Skip 4)
                                                                             │
Bottleneck:                                                                  │
[B, 512, 16, 16] ──> DoubleConv(512, 1024) ──> [B, 1024, 16, 16]            │
                                                                             │
Decoder (Upsampling & Concatenation):                                        │
Level 4: ConvTranspose2d(1024, 512) + Concat(Skip 4) ──> DoubleConv(1024, 512) ──> [B, 512, 32, 32]
Level 3: ConvTranspose2d(512, 256)  + Concat(Skip 3) ──> DoubleConv(512, 256)  ──> [B, 256, 64, 64]
Level 2: ConvTranspose2d(256, 128)  + Concat(Skip 2) ──> DoubleConv(256, 128)  ──> [B, 128, 128, 128]
Level 1: ConvTranspose2d(128, 64)   + Concat(Skip 1) ──> DoubleConv(128, 64)   ──> [B, 64, 256, 256]
                                                                             │
Reconstruction:                                                              │
[B, 64, 256, 256] ──> Conv2d(64, 3, 1x1) ──> Residual Subtraction ──────────┘
                                                                             │
Output: [B, 3, 256, 256] (Restored Clean Image)
```

- **Total Parameters:** 31,037,763 (~31.04 Million parameters).
- **Skip Connections:** Ensure high-frequency geographical details (runways, roads, shipping vessels, bridges) bypass downsampling bottlenecks and directly inform spatial reconstruction.

---

## 4. Parameter Counts and Architecture Summary

| Property | CNN Baseline (`CNNDenoiser`) | U-Net Primary (`UNet`) |
|---|---|---|
| **Input Shape** | `[B, 3, 256, 256]` | `[B, 3, 256, 256]` |
| **Output Shape** | `[B, 3, 256, 256]` | `[B, 3, 256, 256]` |
| **Total Parameters** | **188,483** (0.19 M) | **31,037,763** (31.04 M) |
| **Trainable Parameters** | 188,483 | 31,037,763 |
| **Model Size in FP32** | ~0.72 MB | ~118.4 MB |
| **Receptive Field** | Fixed (15 $\times$ 15 pixels) | Global / Multi-Scale (covers full $256 \times 256$) |
| **Skip Connections** | Global Residual Only | 4 Multi-Level Concatenation Skips + Global Residual |
| **Primary Strength** | Fast computation, low latency | Structural detail preservation, dense edge recovery |

---

## 5. Automated Smoke-Test Results (`src/test_pipeline.py`)

All 12 automated checks were executed on CPU:

| Test # | Check Description | Expected Condition | Measured Result | Status |
|---|---|---|---|---|
| **Test 1** | Split Loading Verification | Train: 22,050; Val: 4,725; Test: 4,725 | Train: 22,050; Val: 4,725; Test: 4,725 | **PASS** |
| **Test 2** | Noise Level Support | Sigma 10, 25, 50 load properly | All 3 sigmas verified | **PASS** |
| **Test 3** | Tensor Shape Matching | Noisy shape == Clean shape | `[3, 256, 256]` for both | **PASS** |
| **Test 4** | Exact Tensor Dimensions | Shape is strictly `[3, 256, 256]` | `torch.Size([3, 256, 256])` | **PASS** |
| **Test 5** | Normalization Range | Values in $[0.0, 1.0]$, dtype `float32` | Min: $0.0000$, Max: $1.0000$, `float32` | **PASS** |
| **Test 6** | DataLoader Batch Retrieval | Returns valid batch dictionary | `[4, 3, 256, 256]` with metadata | **PASS** |
| **Test 7** | CNN Forward Pass | Successful execution | Batch of 4 processed in 3.058s | **PASS** |
| **Test 8** | U-Net Forward Pass | Successful execution | Batch of 4 processed in 10.468s | **PASS** |
| **Test 9** | Output Shape Preservation | Output matches `[B, 3, 256, 256]` | CNN: `[4, 3, 256, 256]`, U-Net: `[4, 3, 256, 256]` | **PASS** |
| **Test 10** | NaN / Inf Value Check | Zero non-finite values | 0 NaNs, 0 Infs detected | **PASS** |
| **Test 11** | Parameter Calculation | Exact parameter recording | CNN: 188,483; U-Net: 31,037,763 | **PASS** |
| **Test 12** | CPU Execution Check | Clean execution without CUDA dependency | Both models executed smoothly on CPU | **PASS** |

---

## 6. Known Considerations & Kaggle GPU Training Strategy

1. **Computational Feasibility on CPU:**  
   As demonstrated in the smoke tests, U-Net forward pass takes ~2.6 seconds per image on CPU ($10.468\text{s}$ for a batch of 4). Running 40 epochs on 22,050 training images on CPU would be prohibitive. In strict alignment with the PRD and project instructions, **model training will be conducted on Kaggle GPU (NVIDIA P100 / T4)**, reducing per-batch execution to $< 0.05$ seconds.
2. **Data Pipeline Readiness:**  
   The dataset manifest, custom dataset, and data loader factory are 100% self-contained and ready for import into Kaggle notebooks (`04_cnn_training.ipynb` and `05_unet_training.ipynb`) or standalone training scripts (`src/train.py`).

---

## 7. Strict Compliance Confirmation

- [x] No models were trained.
- [x] No optimization, loss calculation, or backpropagation was executed.
- [x] The processed dataset in `data/processed/` remains 100% unmodified.
- [x] The raw dataset in `data/raw/` remains 100% unmodified.
- [x] Execution stopped at the conclusion of Phase 5.
