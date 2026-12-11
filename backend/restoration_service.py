"""
Image restoration service handling upload decoding, resizing, Phase 4 noise injection,
model inference, metric evaluation, and base64 PNG serialization.
"""

import base64
import io
import time
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from backend.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    DEFAULT_NOISE_SEED,
    MAX_PROCESSED_DIMENSION,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIMENSION,
)
from backend.model_manager import ModelManager
from backend.schemas import (
    ImageDimensions,
    ImageQualityMetrics,
    MetricImprovements,
    RestoredImagesPayload,
    RestoreResponse,
)
from src.dataset import add_gaussian_noise
from src.evaluate import evaluate_batch


class RestorationServiceError(Exception):
    """Base domain exception mapped to HTTP responses."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _get_lanczos_resample() -> int:
    """Resolve Pillow LANCZOS resampling filter across Pillow versions."""
    if hasattr(Image, "Resampling"):
        return Image.Resampling.LANCZOS
    return Image.LANCZOS


def _validate_upload_metadata(filename: Optional[str], content_type: Optional[str], size_bytes: int) -> str:
    """Validate upload filename extension, content type, and payload size."""
    if size_bytes == 0:
        raise RestorationServiceError(400, "Uploaded file is empty.")

    if size_bytes > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise RestorationServiceError(
            413,
            f"Uploaded file exceeds maximum allowed size of {max_mb} MB.",
        )

    safe_name = filename or "uploaded_image.png"
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise RestorationServiceError(
            415,
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}.",
        )

    if content_type:
        ct_clean = content_type.split(";")[0].strip().lower()
        if ct_clean and not ct_clean.startswith("image/") and ct_clean not in ALLOWED_CONTENT_TYPES:
            raise RestorationServiceError(
                415,
                f"Unsupported content type '{content_type}'. Please upload a valid RGB/grayscale image.",
            )

    return safe_name


def _decode_and_prepare_rgb(image_bytes: bytes) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], bool]:
    """
    Decode uploaded bytes, apply EXIF orientation, normalize mode to RGB,
    and resize preserving aspect ratio if larger than MAX_PROCESSED_DIMENSION (512x512).
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img_raw:
            img_raw.load()
            img_transposed = ImageOps.exif_transpose(img_raw)

            # Handle palette, grayscale, alpha, and high-bit-depth modes cleanly into 8-bit RGB
            if img_transposed.mode == "P":
                target_intermediate = "RGBA" if "transparency" in img_transposed.info else "RGB"
                img_transposed = img_transposed.convert(target_intermediate)
            elif img_transposed.mode in {"I;16", "I;16L", "I;16B", "I"}:
                arr_16 = np.asarray(img_transposed, dtype=np.float32)
                max_val = float(arr_16.max()) if arr_16.size > 0 else 0.0
                if max_val > 255.0:
                    arr_8 = np.round(np.clip(arr_16 / 65535.0 * 255.0, 0.0, 255.0)).astype(np.uint8)
                else:
                    arr_8 = np.round(np.clip(arr_16, 0.0, 255.0)).astype(np.uint8)
                img_transposed = Image.fromarray(arr_8)

            img_rgb = img_transposed.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise RestorationServiceError(413, f"Image exceeds safe pixel decompression limit: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RestorationServiceError(400, f"Invalid or corrupted image file: {exc}") from exc

    orig_w, orig_h = img_rgb.size
    if orig_w < MIN_IMAGE_DIMENSION or orig_h < MIN_IMAGE_DIMENSION:
        raise RestorationServiceError(
            400,
            f"Image dimensions ({orig_w}x{orig_h}) are too small. "
            f"Minimum supported size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}.",
        )

    was_resized = False
    if max(orig_w, orig_h) > MAX_PROCESSED_DIMENSION:
        scale = MAX_PROCESSED_DIMENSION / float(max(orig_w, orig_h))
        proc_w = int(round(orig_w * scale))
        proc_h = int(round(orig_h * scale))
        if proc_w < MIN_IMAGE_DIMENSION or proc_h < MIN_IMAGE_DIMENSION:
            raise RestorationServiceError(
                400,
                f"Image aspect ratio ({orig_w}x{orig_h}) produces scaled dimensions "
                f"({proc_w}x{proc_h}) below the minimum {MIN_IMAGE_DIMENSION}px edge required by U-Net.",
            )
        img_rgb = img_rgb.resize((proc_w, proc_h), resample=_get_lanczos_resample())
        was_resized = True
    else:
        proc_w, proc_h = orig_w, orig_h

    clean_rgb = np.ascontiguousarray(np.asarray(img_rgb, dtype=np.uint8))
    return clean_rgb, (orig_w, orig_h), (proc_w, proc_h), was_resized


def _rgb_uint8_to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB array (H, W, 3) to normalized float32 tensor [1, 3, H, W] in [0, 1]."""
    norm = rgb_uint8.astype(np.float32) / 255.0
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()


def _tensor_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Convert clamped [1, 3, H, W] or [3, H, W] tensor in [0, 1] back to uint8 RGB (H, W, 3)."""
    t = tensor.detach().cpu()
    if t.ndim == 4:
        t = t.squeeze(0)
    arr = t.permute(1, 2, 0).numpy()
    return np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def _encode_rgb_to_base64_png(rgb_uint8: np.ndarray) -> str:
    """Encode a uint8 RGB array (H, W, 3) into a base64-encoded PNG string."""
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def restore_uploaded_image(
    model_manager: ModelManager,
    image_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    model_type: str,
    sigma: int,
    seed: int = DEFAULT_NOISE_SEED,
) -> RestoreResponse:
    """
    Execute the complete denoising and evaluation pipeline on an uploaded clean RGB image:
    1. Validate upload, decode RGB, apply EXIF orientation, resize <= 512x512 preserving aspect ratio.
    2. Convert RGB -> BGR, apply deterministic src.dataset.add_gaussian_noise(), convert BGR -> RGB.
    3. Normalize clean and noisy images to [0, 1] float32 tensors [1, 3, H, W].
    4. Run single-model CPU inference (residual restoration performed inside model.forward).
    5. Compute PSNR, SSIM, MSE, and MAE via src.evaluate.evaluate_batch() for noisy & restored.
    6. Return base64-encoded PNGs and metrics.
    """
    if seed < 0 or seed > (2**32 - 1):
        raise RestorationServiceError(400, f"Seed must be between 0 and {2**32 - 1}, got {seed}.")

    try:
        norm_model, norm_sigma = model_manager.validate_selection(model_type, sigma)
    except ValueError as exc:
        raise RestorationServiceError(400, str(exc)) from exc

    safe_name = _validate_upload_metadata(filename, content_type, len(image_bytes))
    clean_rgb, (orig_w, orig_h), (proc_w, proc_h), was_resized = _decode_and_prepare_rgb(image_bytes)

    # Exact Phase 4 noise-draw parity: RGB -> BGR -> add_gaussian_noise -> BGR -> RGB
    clean_bgr = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)
    noisy_bgr = add_gaussian_noise(clean_bgr, sigma=float(norm_sigma), seed=int(seed))
    noisy_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB)

    clean_tensor = _rgb_uint8_to_tensor(clean_rgb)
    noisy_tensor = _rgb_uint8_to_tensor(noisy_rgb)

    t0 = time.perf_counter()
    try:
        restored_tensor, model_info = model_manager.infer(norm_model, norm_sigma, noisy_tensor)
    except FileNotFoundError as exc:
        raise RestorationServiceError(500, str(exc)) from exc
    except RuntimeError as exc:
        raise RestorationServiceError(500, f"Model inference failed: {exc}") from exc
    inference_ms = (time.perf_counter() - t0) * 1000.0

    # Reuse exact project metric suite (src.evaluate.evaluate_batch)
    noisy_raw = evaluate_batch(noisy_tensor, clean_tensor)
    restored_raw = evaluate_batch(restored_tensor, clean_tensor)

    noisy_metrics = ImageQualityMetrics(**noisy_raw)
    restored_metrics = ImageQualityMetrics(**restored_raw)

    mse_red_pct = (
        ((noisy_metrics.mse - restored_metrics.mse) / noisy_metrics.mse) * 100.0
        if noisy_metrics.mse > 1e-12
        else 0.0
    )
    mae_red_pct = (
        ((noisy_metrics.mae - restored_metrics.mae) / noisy_metrics.mae) * 100.0
        if noisy_metrics.mae > 1e-12
        else 0.0
    )
    improvements = MetricImprovements(
        psnr_gain_db=round(restored_metrics.psnr - noisy_metrics.psnr, 4),
        ssim_gain=round(restored_metrics.ssim - noisy_metrics.ssim, 6),
        mse_reduction_pct=round(mse_red_pct, 2),
        mae_reduction_pct=round(mae_red_pct, 2),
    )

    restored_uint8 = _tensor_to_rgb_uint8(restored_tensor)
    images_payload = RestoredImagesPayload(
        format="png",
        clean_base64=_encode_rgb_to_base64_png(clean_rgb),
        noisy_base64=_encode_rgb_to_base64_png(noisy_rgb),
        restored_base64=_encode_rgb_to_base64_png(restored_uint8),
    )

    return RestoreResponse(
        filename=safe_name,
        model_type=norm_model,
        sigma=norm_sigma,
        seed=int(seed),
        checkpoint_filename=model_info.checkpoint_filename,
        device=str(model_manager.device),
        original_dimensions=ImageDimensions(width=orig_w, height=orig_h),
        processed_dimensions=ImageDimensions(width=proc_w, height=proc_h),
        was_resized=was_resized,
        inference_time_ms=round(inference_ms, 2),
        noisy_metrics=noisy_metrics,
        restored_metrics=restored_metrics,
        improvements=improvements,
        images=images_payload,
    )
