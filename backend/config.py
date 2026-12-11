"""
Backend configuration, checkpoint whitelist, and inference limits.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Tuple

ModelType = Literal["cnn", "unet"]
NoiseSigma = Literal[10, 25, 50]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

SUPPORTED_MODELS: Tuple[ModelType, ...] = ("cnn", "unet")
SUPPORTED_SIGMAS: Tuple[int, ...] = (10, 25, 50)

# Strictly whitelist only the six final trained production checkpoints.
CHECKPOINT_WHITELIST: Dict[Tuple[str, int], Path] = {
    ("cnn", 10): MODELS_DIR / "cnn_sigma_10_best.pth",
    ("cnn", 25): MODELS_DIR / "cnn_sigma_25_best.pth",
    ("cnn", 50): MODELS_DIR / "cnn_sigma_50_best.pth",
    ("unet", 10): MODELS_DIR / "unet_sigma_10_best.pth",
    ("unet", 25): MODELS_DIR / "unet_sigma_25_best.pth",
    ("unet", 50): MODELS_DIR / "unet_sigma_50_best.pth",
}


@dataclass(frozen=True)
class ModelArchSpec:
    """Architecture instantiation specification matching trained checkpoints."""

    display_name: str
    description: str
    params: Dict[str, object]


MODEL_SPECS: Dict[str, ModelArchSpec] = {
    "cnn": ModelArchSpec(
        display_name="CNN Denoiser",
        description="7-layer residual CNN (64 filters, BatchNorm, ReLU) with global noise subtraction.",
        params={
            "in_channels": 3,
            "out_channels": 3,
            "num_filters": 64,
            "num_layers": 7,
            "residual": True,
        },
    ),
    "unet": ModelArchSpec(
        display_name="U-Net Denoiser",
        description="4-stage encoder-decoder U-Net (64 base features, skip connections) with residual subtraction.",
        params={
            "in_channels": 3,
            "out_channels": 3,
            "init_features": 64,
            "bilinear": False,
            "residual": True,
        },
    ),
}

# Image validation and processing limits for CPU inference (16 GB RAM, no CUDA)
MAX_UPLOAD_BYTES: int = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIMENSION: int = 16             # Required for U-Net 4x MaxPool2d(2) and SSIM win_size=7
MAX_PROCESSED_DIMENSION: int = 512        # Confirmed max processed width/height (aspect ratio preserved)
DEFAULT_NOISE_SEED: int = 42

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/tiff",
    "image/webp",
    "application/octet-stream",  # Allow generic upload streams if Pillow validates content
}

# Default CORS origins for local React / Vite frontend development
_default_origins = (
    "http://localhost:3000,"
    "http://127.0.0.1:3000,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173"
)
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("BACKEND_CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
