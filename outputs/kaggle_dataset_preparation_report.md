# Processed NWPU-RESISC45 Dataset Verification & Kaggle Archive Report

**Date:** 2026-11-24 23:10:18  
**Project:** Deep Learning Based Image Restoration for Remote Sensing Images  
**Dataset:** NWPU-RESISC45 Denoising Benchmark  
**Status:** **READY FOR KAGGLE UPLOAD**

---

## 1. Executive Summary

The processed NWPU-RESISC45 dataset has been thoroughly inspected, validated against its master manifest (`dataset_manifest.csv`), and packaged into a ZIP archive for upload to Kaggle.

- **ZIP Archive Path:** `C:\Users\aksha\OneDrive\Desktop\deeplearning\data\processed_dataset.zip`
- **ZIP File Size:** **23.17 GB** (23,731.1 MB | 24,883,844,881 bytes)
- **Total Files in Archive:** **126,001**
  - **1** Master Manifest (`dataset_manifest.csv`)
  - **126,000** High-Resolution PNG Images (256x256 pixels, 8-bit RGB)
- **Archive Format:** ZIP64 Standard (`ZIP_STORED` mode preserving pre-compressed PNG integrity without redundant re-compression)
- **Directory Structure:** 100% Preserved hierarchy (`train/`, `validation/`, `test/` splits with `clean/` and `noisy/sigma_*/` subfolders)
- **Integrity Status:** Verified without errors; sample files tested and read successfully.

---

## 2. Dataset Verification by Partition and Noise Level

| Partition | Clean Ground Truth | Noisy (sigma=10) | Noisy (sigma=25) | Noisy (sigma=50) | Total Images | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Train (70%)** | 22,050 | 22,050 | 22,050 | 22,050 | **88,200** | PASS |
| **Validation (15%)** | 4,725 | 4,725 | 4,725 | 4,725 | **18,900** | PASS |
| **Test (15%)** | 4,725 | 4,725 | 4,725 | 4,725 | **18,900** | PASS |
| **Total** | **31,500** | **31,500** | **31,500** | **31,500** | **126,000** | **PASS** |

### Split Balancing & Isolation
- **45 Remote Sensing Categories:** Exactly **490 Train**, **105 Validation**, and **105 Test** clean source images per category.
- **Zero Leakage:** Strict stratified split with seed 42. No image appears in more than one partition.
- **Noise Integrity:** Deterministic Gaussian noise injection (sigma in 10, 25, 50), clipped to [0, 255] with zero dynamic range truncation or channel misalignment.

---

## 3. Archive Structure & Hierarchy

```
processed_dataset.zip
|-- dataset_manifest.csv
|-- train/
|   |-- clean/                  (22,050 images)
|   `-- noisy/
|       |-- sigma_10/           (22,050 images)
|       |-- sigma_25/           (22,050 images)
|       `-- sigma_50/           (22,050 images)
|-- validation/
|   |-- clean/                  (4,725 images)
|   `-- noisy/
|       |-- sigma_10/           (4,725 images)
|       |-- sigma_25/           (4,725 images)
|       `-- sigma_50/           (4,725 images)
`-- test/
    |-- clean/                  (4,725 images)
    `-- noisy/
        |-- sigma_10/           (4,725 images)
        |-- sigma_25/           (4,725 images)
        `-- sigma_50/           (4,725 images)
```

---

## 4. Kaggle Upload Instructions

1. **Navigate to Kaggle Datasets:**
   - Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) -> Click **New Dataset**.
2. **Upload Archive:**
   - Drag and drop `data/processed_dataset.zip` (or browse to `C:\Users\aksha\OneDrive\Desktop\deeplearning\data\processed_dataset.zip`).
   - Title: `NWPU-RESISC45 Processed Denoising Benchmark`
   - Dataset Slug: `nwpu-resisc45-processed`
3. **Attach to Notebook:**
   - In `notebooks/02_kaggle_training.ipynb` (or your Kaggle notebook):
   - Click **+ Add Data** -> Select `Your Datasets` -> Choose `nwpu-resisc45-processed`.
4. **Automatic Detection:**
   - `02_kaggle_training.ipynb` automatically searches `/kaggle/input/*processed*` and locates `dataset_manifest.csv` and all partition folders seamlessly.
