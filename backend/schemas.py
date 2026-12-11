"""
Pydantic request/response schemas for the FastAPI restoration backend.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class LoadedModelInfo(BaseModel):
    """Information about the single model currently resident in CPU memory."""

    model_type: str
    sigma: int
    checkpoint_filename: str
    num_parameters: int
    best_epoch: Optional[int] = None


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""

    status: str = Field(..., description="Service health status")
    device: str = Field(..., description="Active PyTorch inference device")
    loaded_model: Optional[LoadedModelInfo] = Field(
        None, description="Currently loaded model, or null if none in memory"
    )
    max_processed_dimension: int
    supported_models: List[str]
    supported_sigmas: List[int]


class CheckpointCatalogItem(BaseModel):
    """Metadata describing an available whitelisted checkpoint."""

    model_type: str
    display_name: str
    description: str
    sigma: int
    checkpoint_filename: str
    available: bool
    file_size_mb: float
    is_loaded: bool


class ModelsCatalogResponse(BaseModel):
    """Response schema for GET /api/models."""

    device: str
    loaded_model: Optional[LoadedModelInfo] = None
    checkpoints: List[CheckpointCatalogItem]


class ImageDimensions(BaseModel):
    """Spatial image dimensions."""

    width: int
    height: int


class ImageQualityMetrics(BaseModel):
    """Quantitative image restoration metrics matching src/evaluate.py."""

    psnr: float = Field(..., description="Peak Signal-to-Noise Ratio in dB")
    ssim: float = Field(..., description="Structural Similarity Index [0, 1]")
    mse: float = Field(..., description="Mean Squared Error on [0, 1] normalized RGB")
    mae: float = Field(..., description="Mean Absolute Error on [0, 1] normalized RGB")


class MetricImprovements(BaseModel):
    """Relative improvement of restored image over noisy baseline."""

    psnr_gain_db: float
    ssim_gain: float
    mse_reduction_pct: float
    mae_reduction_pct: float


class RestoredImagesPayload(BaseModel):
    """Base64-encoded PNG strings for clean reference, noisy input, and restored output."""

    format: str = "png"
    clean_base64: str
    noisy_base64: str
    restored_base64: str


class RestoreResponse(BaseModel):
    """Response schema for POST /api/restore."""

    filename: str
    model_type: str
    sigma: int
    seed: int
    checkpoint_filename: str
    device: str
    original_dimensions: ImageDimensions
    processed_dimensions: ImageDimensions
    was_resized: bool
    inference_time_ms: float
    noisy_metrics: ImageQualityMetrics
    restored_metrics: ImageQualityMetrics
    improvements: MetricImprovements
    images: RestoredImagesPayload


class UnloadResponse(BaseModel):
    """Response schema for POST /api/unload."""

    status: str
    unloaded_model: Optional[Dict[str, object]] = None
