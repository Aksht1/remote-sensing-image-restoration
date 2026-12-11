
# Deep Learning Based Image Restoration for Remote Sensing Images

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-ff4b4b.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end deep learning system designed to restore degraded, noisy satellite and aerial remote sensing images while preserving fine geographical details, textures, edge structures, and spectral integrity.

The system develops, trains, and rigorously compares:
1. **Deep Convolutional Neural Network (CNN)**
2. **U-Net Architecture with Skip Connections**

Evaluations are performed quantitatively using **PSNR**, **SSIM**, **MSE**, and **MAE** across multiple synthetic Gaussian degradation levels ($\sigma = 10, 25, 50$) on the benchmark **NWPU-RESISC45** dataset.

---

## 1. Project Architecture & Directory Structure

```
deeplearning/
├── .gitignore                      # Git ignore file for datasets, caches, weights
├── configs/
│   └── config.yaml                 # Centralized configuration (paths, hyperparameters, noise levels)
├── data/
│   ├── raw/
│   │   └── NWPU-RESISC45/          # Clean downloaded satellite dataset
│   ├── processed/
│   │   ├── clean/                  # Standardized clean images
│   │   └── noisy/                  # Pre-computed degraded images
│   ├── train/                      # 70% split
│   │   ├── clean/
│   │   └── noisy/
│   ├── validation/                 # 15% split
│   │   ├── clean/
│   │   └── noisy/
│   └── test/                       # 15% split
│       ├── clean/
│       └── noisy/
├── models/
│   ├── cnn_best.pth                # Best saved CNN weights
│   └── unet_best.pth               # Best saved U-Net weights
├── notebooks/
│   ├── 01_dataset_inspection.ipynb # Raw dataset inspection & verification
│   ├── 02_eda.ipynb                # Comprehensive Exploratory Data Analysis
│   ├── 03_preprocessing.ipynb      # Noise injection and data preprocessing pipeline
│   ├── 04_cnn_training.ipynb       # CNN training workflow (Kaggle/Local)
│   ├── 05_unet_training.ipynb      # U-Net training workflow (Kaggle/Local)
│   └── 06_model_evaluation.ipynb   # Comparative evaluation & metric generation
├── outputs/
│   ├── eda/                        # EDA plots, histograms, distributions
│   ├── graphs/                     # Loss curves, PSNR/SSIM comparison charts
│   ├── metrics/                    # Quantitative evaluation JSON/CSV reports
│   └── restored_images/            # High-resolution restored sample outputs
├── src/
│   ├── __init__.py                 # Python package initializer
│   ├── dataset.py                  # PyTorch Dataset and DataLoader pipelines
│   ├── preprocessing.py            # Image normalization, augmentation, transforms
│   ├── noise_generator.py          # Gaussian degradation engine with reproducibility
│   ├── cnn_model.py                # Deep CNN denoising model architecture
│   ├── unet_model.py               # U-Net encoder-decoder with skip connections
│   ├── train.py                    # Modular training and validation routines
│   ├── evaluate.py                 # Evaluation script on held-out test data
│   ├── metrics.py                  # PSNR, SSIM, MSE, MAE metric computation
│   └── inference.py                # Restoration inference pipeline
├── app/
│   ├── app.py                      # Multi-page Streamlit web application
│   └── pages/                      # Application subpages
├── prd.md                          # Full Product Requirements Document
├── requirements.txt                # Project dependencies
└── README.md                       # Project documentation and guides
```

---

## 2. Environment Setup

### Prerequisites
- Python 3.10+ (Current host: Python 3.13)
- Windows / Linux / macOS
- Local GPU or Kaggle / Google Colab GPU (NVIDIA T4 / P100 / A100 recommended for model training)

### Local Virtual Environment Creation

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

### Dependency Installation

#### For CPU / Local Inference:
```bash
pip install -r requirements.txt
```

#### For CUDA-Accelerated PyTorch (NVIDIA GPU):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 3. Project Development Roadmap

| Phase | Description | Status |
|---|---|---|
| **Phase 1** | Environment inspection, project architecture, directory creation, dependency setup | Completed / Awaiting Approval |
| **Phase 2** | Dataset acquisition (NWPU-RESISC45) & dataset verification | Planned |
| **Phase 3** | Comprehensive Exploratory Data Analysis (EDA) & visualizations | Planned |
| **Phase 4** | Image preprocessing, reproducible noise generation ($\sigma=10, 25, 50$), dataset splitting (70/15/15) | Planned |
| **Phase 5** | CNN architecture implementation & model training (Kaggle GPU) | Planned |
| **Phase 6** | U-Net architecture implementation & model training (Kaggle GPU) | Planned |
| **Phase 7** | Comprehensive model evaluation & quantitative comparison (PSNR, SSIM, MSE, MAE) | Planned |
| **Phase 8** | Interactive multi-page Streamlit web application & demonstration | Planned |

---

## 4. Citation & Reference

- **NWPU-RESISC45 Paper**: Cheng, G., Han, J., & Lu, X. (2017). *Remote Sensing Image Scene Classification: Benchmark and State of the Art*. Proceedings of the IEEE, 105(10), 1865-1883. [https://doi.org/10.1109/JPROC.2017.2675998](https://doi.org/10.1109/JPROC.2017.2675998)

# remote-sensing-image-restoration
Deep Learning Based Image Restoration for Remote Sensing Images using CNN and U-Net

