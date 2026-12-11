"""
FastAPI entrypoint for Deep Learning Based Image Restoration for Remote Sensing Images.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import (
    CORS_ORIGINS,
    DEFAULT_NOISE_SEED,
    MAX_PROCESSED_DIMENSION,
    SUPPORTED_MODELS,
    SUPPORTED_SIGMAS,
)
from backend.model_manager import ModelManager
from backend.restoration_service import RestorationServiceError, restore_uploaded_image
from backend.schemas import (
    HealthResponse,
    ModelsCatalogResponse,
    RestoreResponse,
    UnloadResponse,
)

model_manager = ModelManager(device="cpu")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure clean model unloading on server shutdown."""
    yield
    model_manager.unload()


app = FastAPI(
    title="Remote Sensing Image Restoration API",
    description=(
        "CPU inference backend for restoring synthetic Gaussian noise (sigma 10, 25, 50) "
        "in RGB remote-sensing imagery using trained CNN and U-Net checkpoints."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RestorationServiceError)
async def restoration_service_error_handler(_request: Request, exc: RestorationServiceError) -> JSONResponse:
    """Return structured JSON error responses for validation/processing failures."""
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Report backend readiness, CPU device, and currently loaded model (if any)."""
    return HealthResponse(
        status="ok",
        device=str(model_manager.device),
        loaded_model=model_manager.get_loaded_info(),
        max_processed_dimension=MAX_PROCESSED_DIMENSION,
        supported_models=list(SUPPORTED_MODELS),
        supported_sigmas=list(SUPPORTED_SIGMAS),
    )


@app.get("/api/models", response_model=ModelsCatalogResponse, tags=["Models"])
async def list_models() -> ModelsCatalogResponse:
    """List the six whitelisted final checkpoints, disk availability, and current load status."""
    return ModelsCatalogResponse(
        device=str(model_manager.device),
        loaded_model=model_manager.get_loaded_info(),
        checkpoints=model_manager.get_catalog(),
    )


@app.post("/api/restore", response_model=RestoreResponse, tags=["Restoration"])
async def restore_image(
    file: UploadFile = File(..., description="Clean RGB remote-sensing image upload"),
    model_type: str = Form(..., description="Model architecture: 'cnn' or 'unet'"),
    sigma: int = Form(..., description="Gaussian noise level: 10, 25, or 50"),
    seed: int = Form(DEFAULT_NOISE_SEED, description="Deterministic noise seed (default 42)"),
) -> RestoreResponse:
    """
    Add reproducible Gaussian noise at the selected sigma, restore the image with
    the chosen checkpoint, compute PSNR/SSIM/MSE/MAE metrics, and return base64 PNGs.
    """
    image_bytes = await file.read()
    await file.close()
    return restore_uploaded_image(
        model_manager=model_manager,
        image_bytes=image_bytes,
        filename=file.filename,
        content_type=file.content_type,
        model_type=model_type,
        sigma=sigma,
        seed=seed,
    )


@app.post("/api/unload", response_model=UnloadResponse, tags=["Models"])
async def unload_active_model() -> UnloadResponse:
    """Unload the currently cached model from memory and run garbage collection."""
    unloaded = model_manager.unload()
    return UnloadResponse(
        status="unloaded" if unloaded is not None else "already_empty",
        unloaded_model=unloaded,
    )
