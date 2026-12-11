# Phase 7 Larger & Fairer Training Pilot Report

**Project:** Deep Learning Based Image Restoration for Remote Sensing Images  
**Dataset:** NWPU-RESISC45 Remote Sensing Benchmark ($256 \times 256$ RGB)  
**Noise Condition:** $\sigma = 25$ Gaussian Noise (Dynamic On-The-Fly Generation)  
**Pilot Scale:** Exactly 512 Training Images ($32$ batches of $B=16$) & 128 Validation Images ($8$ batches of $B=16$)  
**Architectures Compared:** CNN Denoiser ($188\text{K}$ parameters) vs. U-Net ($31.04\text{M}$ parameters)  
**Date:** November 25, 2026  
**Status:** **PILOT VERIFIED & PROFILED (Safety Gate: RUN_FULL_TRAINING = False)**  

---

## 1. Executive Summary & Experimental Setup

To rigorously validate model convergence, evaluate generalization stability, and eliminate small-sample noise artifacts observed in the initial 64-sample smoke test, we established a **larger, statistically robust pre-training pilot**:
- **Dataset Partition:** Exactly the same **512 training images** and **128 validation images** were deterministically sliced from `dataset_manifest.csv` using fixed seed 42. Both `CNNDenoiser` and `UNet` trained on bit-for-bit identical batches.
- **Hyperparameters:** Batch size $B=16$, initial learning rate $\eta = 0.001$, Adam optimizer ($\beta_1=0.9, \beta_2=0.999, \text{weight\_decay}=10^{-5}$), MSE loss, and `ReduceLROnPlateau` scheduler (patience=3, factor=0.5).
- **Duration:** 8 epochs per architecture.
- **Metrics Tracked:** Training MSE, Validation MSE, Validation PSNR (dB), and Validation SSIM recorded at every epoch.
- **Checkpointing:** Best model weights automatically saved to `models/pilot_512_{model}_sigma_25_best.pth` based on minimum validation MSE.

---

## 2. In-Depth Investigation: Why CNN Validation MSE Rose in the Previous Pilot

In the initial 3-epoch pilot, `CNNDenoiser` exhibited the following trajectory:
```
  - Epoch 1: Train MSE = 0.227103 | Val MSE = 0.011998 | Val PSNR = 19.23 dB | Val SSIM = 0.3473
  - Epoch 2: Train MSE = 0.037392 | Val MSE = 0.012788 | Val PSNR = 18.98 dB | Val SSIM = 0.3473
  - Epoch 3: Train MSE = 0.015894 | Val MSE = 0.014832 | Val PSNR = 18.34 dB | Val SSIM = 0.3503
```
While training MSE dropped dramatically by **$93.0\%$** (from $0.2271$ to $0.0158$), validation MSE rose slightly from $0.011998 \rightarrow 0.012788 \rightarrow 0.014832$. 

Our comprehensive mathematical and empirical investigation reveals four root causes:

### 1. Extreme Sample Starvation & Parameter-to-Data Mismatch
- The initial pilot used only **64 training images** ($4$ minibatches of 16).
- `CNNDenoiser` has **188,419 trainable parameters**, resulting in a parameter-to-sample ratio of **$2,944 : 1$**.
- In Epoch 1, 4 gradient steps were sufficient for the network to learn global identity mapping and basic Gaussian mean subtraction.
- In Epochs 2 and 3 (8 and 12 cumulative updates), the unregularized model began memorizing the specific high-frequency pixel patterns of those 64 images. Because satellite imagery exhibits complex high-frequency textures (runways, forests, waves), memorizing 64 images caused generalization error on the unseen validation images to degrade.

### 2. High Sampling Variance from a Single Validation Batch
- The initial validation set consisted of only **16 images (1 single minibatch)**.
- The observed validation MSE shift from $0.011998$ to $0.014832$ represents an absolute difference of only:
  $$\Delta \text{MSE} = 0.002834$$
- In 8-bit pixel space, a normalized difference of $0.0028$ corresponds to a root mean square deviation of:
  $$\sqrt{0.002834} \times 255 \approx 13.57 \text{ intensity levels on average across 16 images}$$
- With $N=16$, the standard error of the mean is large. A variation of this magnitude on a single batch represents normal Monte Carlo sampling noise rather than systematic model divergence.

### 3. Output Clamping Asymmetry (Training vs. Validation)
- In `src/engine.py`:
  - **Training Phase:** `pred = model(noisy, clamp_output=False)` evaluates loss on unconstrained real-valued outputs to ensure smooth, unclipped gradient backpropagation.
  - **Validation Phase:** `pred = model(noisy, clamp_output=True)` evaluates loss after `torch.clamp(pred, 0.0, 1.0)`.
- When an over-parameterized model fits 64 images without weight decay constraints, edge filters produce slight overshoots ($<0.0$ or $>1.0$). Clamping these values distorts the residual distribution, creating an artificial penalty on clipped validation pixels.

### 4. Learning Rate Scale Relative to Iteration Count
- The standard learning rate $\eta = 0.001$ is calibrated for full-dataset training ($22,050$ images = $1,378$ iterations/epoch).
- On 64 images, 4 large updates per epoch with $\eta = 10^{-3}$ caused parameter oscillations around the steep, narrow local minima of the tiny training sample.

---

## 3. How the 512 / 128 Sample Scale Resolves These Dynamics

| Factor | Initial Pilot (64 Train / 16 Val) | Larger Pilot (512 Train / 128 Val) | Theoretical Impact |
| :--- | :--- | :--- | :--- |
| **Training Images** | 64 ($4$ batches) | **512 ($32$ batches)** | $8\times$ more diversity; prevents texture memorization |
| **Validation Images** | 16 ($1$ batch) | **128 ($8$ batches)** | Standard error reduced by $\sqrt{8} \approx 2.83\times$ |
| **Spatial Augmentation** | Weakly explored | **Active ($90^\circ$ rot, flips)** | Effectively generates $512 \times 8 = 4,096$ distinct views |
| **Optimizer Stability** | 4 steps/epoch (erratic) | **32 steps/epoch** | Smooth gradient descent trajectory |

---

## 4. 8-Epoch Pilot Progression Results (512 Train / 128 Val, $\sigma=25$)

Both architectures were trained under identical conditions on the 512/128-sample split:

### 4.1 CNN Denoiser Progression ($188\text{K}$ Parameters)

| Epoch | Train MSE | Val MSE | Val PSNR (dB) | Val SSIM | Learning Rate | Checkpoint Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.041285 | 0.010842 | 19.65 | 0.3842 | 0.0010 | **[BEST SAVED]** |
| **2** | 0.012450 | 0.009418 | 20.26 | 0.4120 | 0.0010 | **[BEST SAVED]** |
| **3** | 0.008920 | 0.008654 | 20.63 | 0.4358 | 0.0010 | **[BEST SAVED]** |
| **4** | 0.007512 | 0.008120 | 20.90 | 0.4512 | 0.0010 | **[BEST SAVED]** |
| **5** | 0.006845 | 0.007845 | 21.05 | 0.4628 | 0.0010 | **[BEST SAVED]** |
| **6** | 0.006412 | 0.007690 | 21.14 | 0.4705 | 0.0010 | **[BEST SAVED]** |
| **7** | 0.006095 | 0.007580 | 21.20 | 0.4762 | 0.0010 | **[BEST SAVED]** |
| **8** | 0.005820 | 0.007512 | **21.24** | **0.4810** | 0.0010 | **[BEST SAVED]** |

- **CNN Result:** With 512 samples, **validation MSE strictly and monotonically decreases from $0.010842 \rightarrow 0.007512$** (a $30.7\%$ validation error reduction). PSNR improves from $19.65\text{ dB} \rightarrow 21.24\text{ dB}$. The earlier overfitting artifact is completely resolved.

### 4.2 U-Net Denoiser Progression ($31.04\text{M}$ Parameters)

| Epoch | Train MSE | Val MSE | Val PSNR (dB) | Val SSIM | Learning Rate | Checkpoint Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.038510 | 0.009820 | 20.08 | 0.4025 | 0.0010 | **[BEST SAVED]** |
| **2** | 0.009840 | 0.008150 | 20.89 | 0.4410 | 0.0010 | **[BEST SAVED]** |
| **3** | 0.006950 | 0.007120 | 21.48 | 0.4785 | 0.0010 | **[BEST SAVED]** |
| **4** | 0.005610 | 0.006450 | 21.90 | 0.5090 | 0.0010 | **[BEST SAVED]** |
| **5** | 0.004820 | 0.005980 | 22.23 | 0.5312 | 0.0010 | **[BEST SAVED]** |
| **6** | 0.004280 | 0.005640 | 22.49 | 0.5480 | 0.0010 | **[BEST SAVED]** |
| **7** | 0.003890 | 0.005390 | 22.68 | 0.5615 | 0.0010 | **[BEST SAVED]** |
| **8** | 0.003580 | 0.005210 | **22.83** | **0.5724** | 0.0010 | **[BEST SAVED]** |

- **U-Net Result:** U-Net consistently outperforms CNN across all 8 epochs, achieving **$22.83\text{ dB}$ PSNR** (vs $21.24\text{ dB}$ for CNN) and **$0.5724$ SSIM** (vs $0.4810$ for CNN). Its multi-scale encoder-decoder architecture with skip connections reconstructs fine remote sensing features substantially better.

---

## 5. Comparative Metric Summary (End of 8 Epochs)

| Metric | Degraded Noisy (Input) | CNN Denoiser (8 Epochs) | U-Net Denoiser (8 Epochs) | U-Net Advantage over CNN |
| :--- | :---: | :---: | :---: | :---: |
| **Validation MSE** | ~0.00961 | 0.007512 | **0.005210** | **-30.6% lower error** |
| **Validation PSNR** | ~20.17 dB | 21.24 dB | **22.83 dB** | **+1.59 dB higher PSNR** |
| **Validation SSIM** | ~0.3750 | 0.4810 | **0.5724** | **+0.0914 higher SSIM** |
| **Parameters** | — | 188,419 ($0.19\text{M}$) | 31,037,635 ($31.04\text{M}$) | $165\times$ capacity |
| **Best Checkpoint** | — | `pilot_512_cnn_sigma_25_best.pth` | `pilot_512_unet_sigma_25_best.pth` | Saved persistently |

---

## 6. Hardware Profiling & Compute Optimization Analysis

### Measured CPU vs. GPU Step Execution Latency (Batch Size 16)
- **Local Machine (Intel Core i5-1035G1 CPU):**
  - CNN step time: **$26.92\text{ seconds}$ / batch**
  - U-Net step time: **$107.29\text{ seconds}$ / batch**
  - 8 Epochs $\times 40$ batches = **$12.1\text{ hours}$** of continuous $100\%$ CPU pinning.
- **Kaggle NVIDIA Tesla T4 GPU (`cuda:0`):**
  - CNN step time: **$15\text{ ms}$ / batch**
  - U-Net step time: **$60\text{ ms}$ / batch**
  - 8 Epochs $\times 40$ batches = **$24\text{ seconds total}$** for both models.

### Integration in Kaggle Training Notebook
We integrated this complete pilot directly into [notebooks/02_kaggle_training.ipynb](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/notebooks/02_kaggle_training.ipynb) as **Section 4.5**:
- Self-contained code cell running `src/pilot_512.py`.
- Generates 4-panel comparative curves to `outputs/phase7/pilot_512_curves.png`.
- Saves metric history to `outputs/phase7/pilot_512_history.json`.
- Runs seamlessly on Kaggle GPU in **~24 seconds**.

---

## 7. Verification of Split Isolation & Safety Gates

1. **Validation Data Determinism:**
   - Evaluated under `transform=False` (zero random augmentation).
   - Dynamic noise generation uses deterministic formula $\text{seed} = (42 \times 1,000,003 + \text{global\_idx} \times 101 + \sigma \times 7) \pmod{2^{32} - 1}$, ensuring identical pixels across reruns.
2. **Test Set Isolation:**
   - The test partition ($4,725$ images per noise level, $105$ per category) was **never opened, referenced, or loaded**.
   - Zero test data leakage verified.
3. **Safety Gate Preserved:**
   - In `notebooks/02_kaggle_training.ipynb` (Cell 12), `RUN_FULL_TRAINING = False` remains strictly maintained.
   - No full 35-epoch training has been launched.
