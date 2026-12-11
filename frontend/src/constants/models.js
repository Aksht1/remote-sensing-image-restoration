export const MODEL_OPTIONS = [
  {
    id: "cnn",
    label: "CNN",
    fullName: "CNNDenoiser",
    params: "188,419 (~0.19M)",
    layers: "7 conv layers · 64 filters · BatchNorm",
    residualNote: "Global residual noise subtraction (y − R(y))",
    summary: "Lightweight convolutional denoiser optimized for fast CPU inference.",
  },
  {
    id: "unet",
    label: "U-Net",
    fullName: "UNet",
    params: "31,037,635 (~31.04M)",
    layers: "4-stage encoder-decoder · skip connections",
    residualNote: "Multi-scale residual noise subtraction (y − R(y))",
    summary: "High-capacity encoder-decoder architecture preserving fine spatial structures.",
  },
];

export const NOISE_OPTIONS = [
  {
    sigma: 10,
    label: "σ = 10",
    level: "Low Noise",
    description: "Mild sensor grain",
  },
  {
    sigma: 25,
    label: "σ = 25",
    level: "Moderate Noise",
    description: "Standard atmospheric / sensor noise",
  },
  {
    sigma: 50,
    label: "σ = 50",
    level: "High Noise",
    description: "Severe satellite link degradation",
  },
];

// Keep frontend formats and limits synchronized with backend/config.py
export const ACCEPTED_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".bmp",
  ".tif",
  ".tiff",
  ".webp",
];
export const ACCEPTED_IMAGE_TYPES = [
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/bmp",
  "image/tiff",
  "image/webp",
];
export const BROWSER_PREVIEWABLE_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".bmp",
  ".webp",
];
export const MIN_IMAGE_DIMENSION = 16;
export const MAX_BACKEND_DIMENSION = 512;
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024; // 20 MB
export const DEFAULT_NOISE_SEED = 42;

/**
 * Strictly illustrative sample figures used ONLY when the user explicitly toggles
 * "Preview Illustrative Demo" without live inference results.
 * Never presented as live inference output.
 */
export const ILLUSTRATIVE_DEMO_METRICS = {
  cnn: {
    10: {
      noisy: { psnr: 28.13, ssim: 0.782, mse: 0.001538, mae: 0.0312 },
      restored: { psnr: 36.22, ssim: 0.9511, mse: 0.000251, mae: 0.0122 },
    },
    25: {
      noisy: { psnr: 20.18, ssim: 0.441, mse: 0.00961, mae: 0.0778 },
      restored: { psnr: 30.7, ssim: 0.8477, mse: 0.00092, mae: 0.0228 },
    },
    50: {
      noisy: { psnr: 14.31, ssim: 0.219, mse: 0.03706, mae: 0.1518 },
      restored: { psnr: 27.41, ssim: 0.7345, mse: 0.001978, mae: 0.0332 },
    },
  },
  unet: {
    10: {
      noisy: { psnr: 28.13, ssim: 0.782, mse: 0.001538, mae: 0.0312 },
      restored: { psnr: 35.42, ssim: 0.9413, mse: 0.0003, mae: 0.0134 },
    },
    25: {
      noisy: { psnr: 20.18, ssim: 0.441, mse: 0.00961, mae: 0.0778 },
      restored: { psnr: 30.15, ssim: 0.837, mse: 0.001055, mae: 0.0243 },
    },
    50: {
      noisy: { psnr: 14.31, ssim: 0.219, mse: 0.03706, mae: 0.1518 },
      restored: { psnr: 27.41, ssim: 0.7419, mse: 0.001981, mae: 0.0331 },
    },
  },
};
