# Exploratory Data Analysis (EDA) Report: NWPU-RESISC45

**Project:** Deep Learning Based Image Restoration for Remote Sensing Images  
**Dataset:** NWPU-RESISC45 Remote Sensing Scene Benchmark  
**Total Images Analyzed:** 31,500  
**Scene Categories:** 45  

---

## 1. Executive Summary

This report delivers a comprehensive forensic Exploratory Data Analysis (EDA) of the **NWPU-RESISC45** remote sensing dataset, analyzing all **31,500 satellite images** across **45 distinct scene categories**.

The objective of this analysis is to evaluate data distributions, spatial dimensions, radiometric channel characteristics, brightness, contrast, and high-frequency edge sharpness to guide the architecture and hyperparameter choices of our **CNN** and **U-Net** image restoration models.

---

## 2. Quantitative Dataset Statistics

| Metric | Measured Value | Standard / Expectation | Compliance |
|---|---|---|---|
| **Total Images** | `31,500` | `31,500` | Exact Match |
| **Scene Categories** | `45` | `45` | Exact Match |
| **Class Balance** | Exactly `700` images/class | `700` per category | 100% Balanced |
| **Spatial Dimensions** | `256 x 256` pixels | `256 x 256` | 100% Uniform |
| **Color Channels** | `3` (RGB) | `3` (RGB) | 100% Uniform |
| **Min Pixel Intensity** | `0` | `0` | Full Dynamic Range [0-255] |
| **Max Pixel Intensity** | `255` | `255` | Full Dynamic Range [0-255] |
| **Red Channel Mean ± Std** | `93.84 ± 37.05` | Dynamic range [0-255] | Verified |
| **Green Channel Mean ± Std** | `97.15 ± 34.57` | Dynamic range [0-255] | Verified |
| **Blue Channel Mean ± Std** | `87.61 ± 33.67` | Dynamic range [0-255] | Verified |
| **Average Brightness** | `95.08 (Std: 30.27)` | Grayscale intensity | Healthy distribution |
| **Average Contrast** | `34.95 (Std: 13.27)` | RMS Contrast | Good contrast range |
| **Laplacian Sharpness (Median)** | `851.97 (Mean: 1264.34)` | Edge variance | Rich texture presence |

---

## 3. Visualizations & Beginner-Friendly Observations

### Visualization 1: Category Distribution
![Category Distribution](category_distribution.png)

- **What this graph shows:** A horizontal bar chart displaying the image count across each of the 45 scene categories.
- **Beginner-Friendly Explanation:** In deep learning, an "imbalanced dataset" (where one class has thousands of images and another has very few) biases the model toward the majority class. NWPU-RESISC45 is **perfectly balanced**: every single one of the 45 categories contains exactly 700 images.
- **Significance for Denoising:** This balanced representation guarantees our denoising models will train equally across all terrain types—water bodies, deserts, agriculture, industrial zones, and dense urban settlements—without developing bias toward any specific terrain.

---

### Visualization 2: Representative Remote Sensing Imagery Grid
![Sample Image Grid](sample_image_grid.png)

- **What this graph shows:** A $5 \times 5$ visual matrix showing representative satellite images from 25 distinct scene categories.
- **Beginner-Friendly Explanation:** Satellite imagery exhibits huge physical and visual variety. Categories like `cloud`, `sea_ice`, `beach`, and `desert` feature smooth, gradual color transitions. In contrast, categories like `harbor`, `dense_residential`, `railway_station`, and `bridge` feature high-frequency geometric lines, sharp edges, and repetitive grid patterns.
- **Significance for Denoising:** Simple smoothing filters (such as Gaussian blur) destroy roads, shipping containers, and buildings when attempting to remove grain. This confirms why our **U-Net architecture with multi-scale skip connections** is essential: skip connections pass fine spatial coordinate details directly from the encoder to the decoder, preventing blurring of infrastructure.

---

### Visualization 3: RGB Channel Distributions
![RGB Channel Histograms](rgb_channel_histograms.png)

- **What this graph shows:** The individual pixel value distributions for the Red, Green, and Blue color channels across the dataset.
- **Beginner-Friendly Explanation:** 
  - The **Green channel** has the highest overall mean (97.1), reflecting Earth's natural surface vegetation (forests, meadows, wetlands, agriculture).
  - The **Red channel** (93.8) and **Blue channel** (87.6) show wide dynamic ranges corresponding to bare earth, concrete, and bodies of water.
- **Significance for Denoising:** Denoising models must process and restore all three color channels symmetrically. If one channel is filtered more aggressively than another, the restored satellite image suffers from chromatic aberration (unwanted color tints).

---

### Visualization 4: Global Pixel Intensity Distribution
![Pixel Intensity Distribution](pixel_intensity_distribution.png)

- **What this graph shows:** The overall histogram of all pixel intensities across the dataset from 0 (pure black) to 255 (pure white).
- **Beginner-Friendly Explanation:** The distribution shows a wide, healthy unimodal curve peaking near the median brightness (90.8). There are no artificial spikes at either 0 or 255.
- **Significance for Denoising:** Real satellite sensors produce natural lighting without clipping. When we synthesize Gaussian noise in Phase 4, values exceeding 255 or dropping below 0 will be clipped to $[0, 255]$, accurately mimicking digital sensor saturation.

---

### Visualization 5: Brightness and Contrast Distribution
![Brightness Distribution](brightness_distribution.png)

- **What this graph shows:** 
  - **Left panel (Brightness):** Average grayscale light intensity of each scene category.
  - **Right panel (Contrast):** Spread of light and dark pixels (RMS contrast) within each category.
- **Beginner-Friendly Observations:**
  - **Brightest Categories:**
    - `industrial_area`: Mean brightness = 116.3
    - `beach`: Mean brightness = 117.2
    - `airplane`: Mean brightness = 136.1
    - `snowberg`: Mean brightness = 146.1
    - `desert`: Mean brightness = 163.4
  - **Darkest Categories:**
    - `forest`: Mean brightness = 53.5
    - `wetland`: Mean brightness = 66.1
    - `meadow`: Mean brightness = 72.0
    - `bridge`: Mean brightness = 72.7
    - `sea_ice`: Mean brightness = 73.2
  - Average contrast across categories is 34.9, indicating high visual clarity with crisp boundaries between geographical features.

---

### Visualization 6: Image Sharpness Distribution (Laplacian Variance)
![Sharpness Distribution](sharpness_distribution.png)

- **What this graph shows:** Mean Laplacian operator variance across all 45 scene categories, sorted from smoothest to sharpest.
- **Beginner-Friendly Explanation:** The Laplacian operator measures the rate of intensity change (edges). High Laplacian variance corresponds to scenes packed with fine geometric details and crisp boundaries. Low Laplacian variance corresponds to smooth, low-texture surfaces.
- **Key Findings:**
  - **Top 5 Sharpest Categories (Densely Textured / Built Environments):**
    - `snowberg`: Sharpness = 2309.9
    - `mobile_home_park`: Sharpness = 2338.7
    - `dense_residential`: Sharpness = 2932.6
    - `parking_lot`: Sharpness = 3313.1
    - `harbor`: Sharpness = 3572.6
  - **Top 5 Smoothest Categories (Uniform Natural Surfaces):**
    - `island`: Sharpness = 188.2
    - `cloud`: Sharpness = 188.5
    - `desert`: Sharpness = 322.9
    - `meadow`: Sharpness = 384.2
    - `circular_farmland`: Sharpness = 434.0
- **Significance for Denoising:** Built environments (`harbor`, `dense_residential`, `industrial_area`) require maximum high-frequency detail preservation. Natural surfaces (`cloud`, `sea_ice`, `beach`) require smooth gradient denoising without hallucinating artificial edges.

---

## 4. Potential Dataset Issues & Characteristics

1. **Zero Corrupted Files:** All 31,500 images passed structural header verification and pixel decoding with zero errors.
2. **Atmospheric & Solar Elevation Variation:** Natural satellite imagery displays directional shadows depending on solar azimuth and sun angle. This physical trait will enrich model generalization.
3. **Low-Contrast Natural Surfaces:** Surfaces like `cloud` and `sea_ice` feature low internal variance. When heavy Gaussian noise ($\sigma = 50$) is applied, distinguishing subtle texture from noise requires multi-scale receptive fields (a key strength of U-Net).
4. **Data Integrity Maintained:** In strict compliance with development guidelines, the original raw dataset and its ZIP archive remain 100% unaltered.

---

## 5. Phase 3 Deliverables Checklist

- [x] Complete notebook updated: [01_dataset_inspection.ipynb](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/notebooks/01_dataset_inspection.ipynb)
- [x] All 6 publication-grade graphs saved in [outputs/eda/](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/outputs/eda/)
- [x] Numerical statistics saved in [dataset_statistics.json](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/outputs/eda/dataset_statistics.json) and [image_statistics_summary.csv](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/outputs/eda/image_statistics_summary.csv)
- [x] Comprehensive report saved in [eda_report.md](file:///c:/Users/aksha/OneDrive/Desktop/deeplearning/outputs/eda/eda_report.md)
- [x] Original dataset and ZIP archive remain unchanged.
