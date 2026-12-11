# Lightweight Kaggle Upload Strategy (Option A) — Implementation & Verification Report

**Date:** 2026-11-25 00:36:00  
**Project:** Deep Learning Based Image Restoration for Remote Sensing Images  
**Approach:** Deterministic On-the-Fly Gaussian Noise Generation (Option A)  
**Status:** **ALL 7 / 7 TESTS PASSED — VERIFIED & READY FOR KAGGLE**

---

## 1. Executive Summary

To bypass uploading the 23.17 GB pre-generated archive (which takes >8.4 hours on a 6.3 Mbps connection), we implemented **Option A: Deterministic On-the-Fly Gaussian Noise Generation**:
- **Total Upload Size:** **~418 MB** (`NWPU-RESISC45.zip` 407.59 MB + `dataset_manifest.csv` 10.56 MB).
- **Upload Time:** **~9 minutes** (a 98.2% reduction in upload volume).
- **Kaggle Disk Utilization:** **0 MB** for synthetic noisy images, completely eliminating the risk of exceeding Kaggle's strict 20.0 GB disk quota.
- **Accuracy & Fairness:** **Max pixel difference = 0.0**. Dynamically generated images are bit-for-bit identical to the Phase 4 pre-generated images.

---

## 2. Modified Project Files

| File | Changes Made | Status |
|:---|:---|:---:|
| [src/dataset.py](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/src/dataset.py) | • Added `add_gaussian_noise()` adhering to Phase 4 NumPy generator.<br>• Implemented `dynamic_noise=True` with deterministic seed `(42 * 1,000,003 + global_idx * 101 + sigma * 7) % (2**32 - 1)`.<br>• Implemented `_resolve_clean_path()` supporting both processed PNGs and raw JPEGs.<br>• Preserved BGR/RGB conversion, clipping to $[0, 255]$, rounding, and $[0.0, 1.0]$ normalization. | VERIFIED |
| [src/dataloader.py](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/src/dataloader.py) | • Updated `create_dataloader()` signature to accept `dynamic_noise: bool = True`.<br>• Propagated parameter cleanly to `RemoteSensingDenoisingDataset`. | VERIFIED |
| [notebooks/02_kaggle_training.ipynb](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/notebooks/02_kaggle_training.ipynb) | • Updated Section 0 with ~418 MB lightweight dataset setup instructions.<br>• Added automated extraction of `NWPU-RESISC45.zip` to `/kaggle/working/data/raw/`.<br>• Added dynamic noise smoke check in Section 2.<br>• Kept `RUN_FULL_TRAINING = False` safety gate and persistent checkpoint paths intact. | VERIFIED |
| [src/test_dynamic_noise_pipeline.py](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/src/test_dynamic_noise_pipeline.py) | • Added comprehensive 7-point verification suite testing pixel identity, normalization, reproducibility, architecture fairness, and DataLoaders. | VERIFIED |

---

## 3. Verification Test Suite Results (`src/test_dynamic_noise_pipeline.py`)

| Test Case | Description | Result | Details |
|:---|:---|:---:|:---|
| **Test 1** | **Pixel-by-Pixel Verification** | **PASS** | Tested representative samples across $\sigma \in \{10, 25, 50\}$ in Train, Validation, and Test splits. **Max absolute pixel diff = 0.0**. |
| **Test 2** | **Tensor Shapes & Normalization** | **PASS** | `noisy` shape: `(3, 256, 256)`, `clean` shape: `(3, 256, 256)`, dtype: `torch.float32`, range: $[0.0, 1.0]$. |
| **Test 3** | **Split Counts & Isolation** | **PASS** | Train: 22,050, Val: 4,725, Test: 4,725. Total: 31,500. Zero split leakage. |
| **Test 4** | **Deterministic Reproducibility** | **PASS** | Repeated retrieval (5 consecutive pulls) of identical indices yielded bit-for-bit identical tensors. |
| **Test 5** | **Architecture Fairness** | **PASS** | CNN DataLoader and U-Net DataLoader generate 100% identical batches for identical inputs. |
| **Test 6** | **DataLoader Operation** | **PASS** | Processed multi-batch training stream (batch size 16) with synchronized augmentations without non-finite values. |
| **Test 7** | **Raw JPEG Fallback Resolution** | **PASS** | Resolved directly to `data/raw/NWPU-RESISC45/` with 0 pixel difference from the original dataset. |

**Overall Result: 7 / 7 TESTS PASSED.**

---

## 4. Exact Kaggle Upload Instructions

Follow these exact steps to run Phase 7 on Kaggle with minimal upload time:

### Step 1: Create the Lightweight Kaggle Dataset
1. Open **[kaggle.com/datasets](https://www.kaggle.com/datasets)** and click **+ New Dataset**.
2. Upload the following **two files** from your project directory:
   - `data/raw/NWPU-RESISC45.zip` (~407.59 MB)
   - `data/processed/dataset_manifest.csv` (~10.56 MB)
3. Set the Dataset Title to: `NWPU-RESISC45 Raw Dataset & Manifest`
4. Set the Dataset Slug to: `nwpu-resisc45-raw`
5. Click **Create** (Upload finishes in **~9 minutes** at 6.3 Mbps).

### Step 2: Upload Project Code & Notebook to Kaggle
1. In Kaggle, go to **Code** -> **New Notebook**.
2. In the right sidebar under **Settings**:
   - **Accelerator:** Choose **GPU P100** or **GPU T4 x2**.
   - **Internet:** Toggle to **On**.
3. Import your project repository or copy `src/` and `notebooks/02_kaggle_training.ipynb` into the notebook.
4. Click **+ Add Data** (top right) -> **Your Datasets** -> select `nwpu-resisc45-raw`.

### Step 3: Run Kaggle GPU Verification
1. Run **Sections 1 through 4** in `02_kaggle_training.ipynb`:
   - It will detect the GPU, extract `NWPU-RESISC45.zip` automatically, verify the 31,500 manifest entries, and profile VRAM memory safety.
   - It will run in under 1 minute with **zero full training started**.
2. When ready to train, toggle `RUN_FULL_TRAINING = True` in Section 5 to train the 6 experiments. Checkpoints and curves will be saved persistently to `/kaggle/working/models/` and `/kaggle/working/outputs/phase7/`.
