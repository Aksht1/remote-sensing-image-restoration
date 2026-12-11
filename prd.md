# PRODUCT REQUIREMENTS DOCUMENT (PRD)

## Project Title
Deep Learning Based Image Restoration for Remote Sensing Images

## 1. Project Overview

Develop a deep learning-based image restoration system that removes noise from degraded remote sensing and satellite images while preserving important geographical details, textures, edges, and structures.

The system will use Convolutional Neural Networks (CNN) and U-Net architectures to restore noisy satellite images.

The project will compare both models using image quality evaluation metrics such as PSNR, SSIM, MSE, and MAE.

The final deliverable will include:
- Dataset preparation pipeline.
- Exploratory Data Analysis (EDA).
- Image preprocessing and augmentation.
- CNN model training.
- U-Net model training.
- Model performance comparison.
- Interactive web application for image restoration.

## 2. Project Objectives

1. Collect and prepare a suitable remote sensing image dataset.
2. Perform comprehensive EDA on satellite images.
3. Generate noisy images using Gaussian noise.
4. Develop CNN-based image denoising architecture.
5. Develop U-Net-based image denoising architecture.
6. Compare model performance.
7. Restore noisy satellite images.
8. Build a user-friendly web interface.
9. Generate evaluation graphs and research-oriented results.

## 3. Dataset Requirements

### Primary Dataset

Name: NWPU-RESISC45

Dataset characteristics:
- Approximately 31,500 images.
- 45 scene categories.
- RGB satellite and aerial images.
- Original image dimensions: 256 × 256 pixels.
- Suitable for remote sensing scene analysis.

Dataset source:
https://huggingface.co/datasets

Official dataset paper:
https://doi.org/10.1109/JPROC.2017.2675998

The dataset must be downloaded and verified before training.

Important: NWPU-RESISC45 contains clean scene images, not ready-made noisy/clean restoration pairs. Generate synthetic degraded images from clean images.

### Dataset Preparation

Create the following structure:

data/
    raw/
        NWPU-RESISC45/
    processed/
        clean/
        noisy/
    train/
        clean/
        noisy/
    validation/
        clean/
        noisy/
    test/
        clean/
        noisy/

### Dataset Splitting

Use:
- Training: 70%
- Validation: 15%
- Testing: 15%

Split original images before generating noisy versions to prevent data leakage.

Maintain corresponding clean and noisy image filenames.

### Noise Generation

Generate Gaussian noise at three different levels:

- Low noise: sigma = 10
- Medium noise: sigma = 25
- High noise: sigma = 50

Pixel values must be clipped to the valid range of 0–255.

Save both clean and degraded versions.

The noise-generation process must be reproducible using fixed random seeds.

## 4. Exploratory Data Analysis (EDA)

Implement the following EDA operations:

1. Dataset size and image count analysis.
2. Display random satellite image samples.
3. Image width and height distribution.
4. RGB channel analysis.
5. Pixel intensity distribution.
6. RGB histogram visualization.
7. Scene category distribution.
8. Mean and standard deviation analysis.
9. Grayscale image visualization.
10. Gaussian noise visualization.
11. Clean versus noisy image comparison.
12. Image sharpness analysis using Laplacian variance.
13. PSNR and SSIM analysis.
14. Noise-level comparison.

### Required EDA Visualizations

Generate and save:
- Dataset sample grid.
- Category distribution bar chart.
- RGB channel histograms.
- Pixel intensity histograms.
- Image dimensions distribution.
- Clean versus noisy comparison.
- Noise-level comparison.
- Mean and standard deviation plots.
- Image sharpness distribution.
- PSNR and SSIM distribution.

Save all EDA outputs inside:

outputs/eda/

## 5. Image Preprocessing

Implement:

- Image loading using OpenCV or Pillow.
- RGB conversion.
- Resize or crop to 256 × 256.
- Normalize pixel values to [0,1].
- Convert images into PyTorch tensors.
- Data augmentation using horizontal flips, vertical flips, and 90-degree rotations.
- Preserve alignment between clean and noisy image pairs.

Do not apply independent geometric transformations to input and target images.

## 6. Deep Learning Model Development

Develop and compare two models.

### Model 1: CNN

Create a convolutional neural network for image denoising.

Architecture:
- Input layer: 256 × 256 × 3.
- Multiple convolutional layers.
- ReLU activation.
- Feature extraction layers.
- Reconstruction layers.
- Output layer: 256 × 256 × 3.

The CNN must learn to reconstruct clean images from noisy inputs.

### Model 2: U-Net

Develop a U-Net encoder-decoder architecture.

Encoder:
- Convolutional layers.
- ReLU activation.
- Max pooling.
- Feature extraction.

Bottleneck:
- Deep feature representation.

Decoder:
- Upsampling.
- Convolutional layers.
- Skip connections.

Output:
- Restored RGB satellite image.

Use the U-Net as the primary model and compare its results against CNN.

### Training Requirements

Use PyTorch.

Initial training configuration:
- Optimizer: Adam.
- Learning rate: 0.001.
- Loss function: Mean Squared Error (MSE).
- Batch size: 16 (adjust according to GPU memory).
- Epochs: 30–50.
- Early stopping based on validation loss.
- Save the best model checkpoint.

Use GPU acceleration when available.

Record training and validation loss for every epoch.

Do not fabricate model accuracy or evaluation results.

## 7. Model Evaluation

Evaluate models on the same held-out test images.

Required metrics:

### PSNR
Measures reconstruction quality. Higher is better.

### SSIM
Measures structural similarity. Values closer to 1 indicate better similarity.

### MSE
Measures mean squared reconstruction error. Lower is better.

### MAE
Measures mean absolute reconstruction error. Lower is better.

Compare:
1. Noisy input image.
2. CNN-restored image.
3. U-Net-restored image.
4. Original clean image.

Generate:
- Training loss curves.
- Validation loss curves.
- PSNR comparison graph.
- SSIM comparison graph.
- MSE comparison graph.
- MAE comparison graph.

Also evaluate performance separately for low, medium, and high noise.

## 8. Web Application Requirements

Develop an interactive web application using Streamlit.

### Application Pages

#### Page 1: Home
- Project title.
- Project introduction.
- Project objectives.
- Overview of the restoration pipeline.

#### Page 2: Dataset and EDA
- Dataset information.
- Dataset sample images.
- Image statistics.
- EDA visualizations.
- Noise distribution.

#### Page 3: Image Restoration
Allow users to:
- Upload satellite images.
- Preview uploaded image.
- Select restoration model: CNN or U-Net.
- Select noise level for analysis.
- Run image restoration.
- Display original, degraded, and restored images.
- Download the restored image.

The application must not add artificial noise to an already noisy upload unless the user explicitly chooses the noise simulation option.

#### Page 4: Model Comparison
Display:
- CNN versus U-Net.
- PSNR.
- SSIM.
- MSE.
- MAE.
- Training loss curves.
- Model comparison charts.

#### Page 5: About
- Project methodology.
- Technology stack.
- Dataset references.
- Model descriptions.

## 9. Technology Stack

Programming:
- Python 3.10 or compatible version.

Deep Learning:
- PyTorch
- Torchvision

Image Processing:
- OpenCV
- Pillow
- NumPy

Data Analysis:
- Pandas
- Matplotlib
- Seaborn

Evaluation:
- Scikit-image

Frontend:
- Streamlit

Training:
- Kaggle GPU / Google Colab GPU

Version Control:
- Git and GitHub.

## 10. Recommended Project Structure

remote_sensing_restoration/

    data/
        raw/
        processed/
        train/
        validation/
        test/

    notebooks/
        01_dataset_inspection.ipynb
        02_eda.ipynb
        03_preprocessing.ipynb
        04_cnn_training.ipynb
        05_unet_training.ipynb
        06_model_evaluation.ipynb

    src/
        dataset.py
        preprocessing.py
        noise_generator.py
        cnn_model.py
        unet_model.py
        train.py
        evaluate.py
        metrics.py
        inference.py

    app/
        app.py
        pages/

    models/
        cnn_best.pth
        unet_best.pth

    outputs/
        eda/
        graphs/
        restored_images/
        metrics/

    configs/
        config.yaml

    requirements.txt
    README.md
    .gitignore

## 11. Functional Requirements

FR-01: The system must load remote sensing images.

FR-02: The system must generate synthetic Gaussian noise.

FR-03: The system must maintain clean/noisy image pairs.

FR-04: The system must train CNN and U-Net models.

FR-05: The system must save trained model checkpoints.

FR-06: The system must restore noisy images.

FR-07: The system must calculate image quality metrics.

FR-08: The system must compare CNN and U-Net results.

FR-09: The system must display EDA and evaluation visualizations.

FR-10: The system must allow users to upload and download images.

## 12. Non-Functional Requirements

- Clean and modular code.
- Reproducible experiments.
- Efficient GPU utilization.
- Appropriate error handling.
- Input image validation.
- Consistent image preprocessing.
- Clear user interface.
- No hardcoded evaluation results.
- No fabricated dataset statistics.
- Save model checkpoints safely.
- Handle missing GPU by falling back to CPU.
- Document installation and execution instructions.

## 13. Expected Project Deliverables

1. Downloaded and verified dataset.
2. Dataset preparation scripts.
3. Complete EDA notebook.
4. Preprocessing pipeline.
5. CNN architecture and trained weights.
6. U-Net architecture and trained weights.
7. Model evaluation notebook.
8. Performance comparison graphs.
9. Streamlit application.
10. README with complete setup instructions.
11. Research-ready experimental results.

## 14. Development Phases

Phase 1: Environment setup and dataset acquisition.

Phase 2: Dataset inspection and EDA.

Phase 3: Image preprocessing and noise generation.

Phase 4: CNN development and training.

Phase 5: U-Net development and training.

Phase 6: Model evaluation and comparison.

Phase 7: Streamlit application development.

Phase 8: Testing, documentation, and final demonstration.

## 15. Acceptance Criteria

The project will be considered complete when:

- Dataset downloads and loads correctly.
- EDA generates all required plots.
- Clean/noisy image pairs are generated correctly.
- CNN and U-Net models train successfully.
- Model checkpoints are saved.
- Both models are evaluated on identical test data.
- PSNR, SSIM, MSE, and MAE are calculated correctly.
- The final model can restore uploaded images.
- The application displays and downloads restored images.
- All setup and execution instructions are documented.

## 16. Important Development Instructions

Build the project incrementally, phase by phase.

Do not generate fake training metrics or placeholder model outputs.

Do not claim that the model is trained until actual training has completed.

First inspect the available hardware and dataset.

Use a small subset for initial pipeline testing before full dataset training.

Keep training code separate from application code.

Do not download the complete dataset repeatedly.

Ensure that the final application loads actual trained model checkpoints rather than random weights.
g advanced features.

Prioritize a working end-to-end restoration pipeline before addin
# Final Goal

Develop a complete, reproducible deep learning-based remote sensing image denoising system that uses CNN and U-Net to restore degraded satellite images, evaluates restoration quality quantitatively, and provides an interactive application for image restoration.