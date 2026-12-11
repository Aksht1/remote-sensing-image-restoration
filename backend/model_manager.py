"""
Thread-safe single-model lifecycle manager for CPU inference.

Guarantees:
- Only the six whitelisted production checkpoints can be loaded.
- At most one model is kept in memory at any time (no concurrent 6-model RAM bloat).
- Switching model type or sigma explicitly frees the previous model before loading the next.
- Checkpoints are loaded strictly on CPU with weights_only=False (trusted local files)
  and strict=True architecture verification.
"""

import gc
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from backend.config import (
    CHECKPOINT_WHITELIST,
    MODEL_SPECS,
    SUPPORTED_MODELS,
    SUPPORTED_SIGMAS,
)
from backend.schemas import CheckpointCatalogItem, LoadedModelInfo
from src.models.cnn_denoiser import CNNDenoiser
from src.models.unet import UNet


class ModelManager:
    """Manages lazy, single-slot model loading and CPU inference."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._active_key: Optional[Tuple[str, int]] = None
        self._active_model: Optional[nn.Module] = None
        self._active_info: Optional[LoadedModelInfo] = None

    @staticmethod
    def validate_selection(model_type: str, sigma: int) -> Tuple[str, int]:
        """Normalize and validate requested architecture and noise sigma."""
        normalized_model = model_type.strip().lower()
        if normalized_model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model_type '{model_type}'. Expected one of {list(SUPPORTED_MODELS)}."
            )
        if sigma not in SUPPORTED_SIGMAS:
            raise ValueError(
                f"Unsupported sigma '{sigma}'. Expected one of {list(SUPPORTED_SIGMAS)}."
            )
        return normalized_model, int(sigma)

    @staticmethod
    def _build_model(model_type: str) -> nn.Module:
        """Instantiate the exact model architecture matching trained checkpoints."""
        spec = MODEL_SPECS[model_type]
        if model_type == "cnn":
            return CNNDenoiser(**spec.params)
        if model_type == "unet":
            return UNet(**spec.params)
        raise ValueError(f"Unknown model_type '{model_type}'.")

    def _unload_locked(self) -> Optional[Dict[str, object]]:
        """Release the currently loaded model from memory. Must hold self._lock."""
        if self._active_model is None and self._active_info is None:
            return None

        unloaded = self._active_info.model_dump() if self._active_info is not None else None
        self._active_model = None
        self._active_key = None
        self._active_info = None
        gc.collect()
        return unloaded

    def _ensure_loaded_locked(self, model_type: str, sigma: int) -> Tuple[nn.Module, LoadedModelInfo]:
        """Load the requested checkpoint if not already active. Must hold self._lock."""
        key = (model_type, sigma)
        if self._active_key == key and self._active_model is not None and self._active_info is not None:
            return self._active_model, self._active_info

        ckpt_path = CHECKPOINT_WHITELIST.get(key)
        if ckpt_path is None:
            raise ValueError(f"No whitelisted checkpoint configured for {key}.")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found on disk: {ckpt_path}")

        # Release previous model before allocating the next checkpoint in RAM.
        self._unload_locked()

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            raw_epoch = ckpt.get("best_epoch", ckpt.get("epoch"))
            best_epoch = int(raw_epoch) if raw_epoch is not None else None
        else:
            state_dict = ckpt
            best_epoch = None

        # Immediately drop full checkpoint dict (optimizer, scheduler, RNG buffers) to minimize RAM.
        del ckpt
        gc.collect()

        model = self._build_model(model_type)
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        model.to(self.device)
        model.eval()

        num_params = (
            int(model.count_parameters())
            if hasattr(model, "count_parameters")
            else sum(p.numel() for p in model.parameters())
        )
        info = LoadedModelInfo(
            model_type=model_type,
            sigma=sigma,
            checkpoint_filename=ckpt_path.name,
            num_parameters=num_params,
            best_epoch=best_epoch,
        )

        self._active_key = key
        self._active_model = model
        self._active_info = info
        gc.collect()
        return model, info

    def infer(
        self, model_type: str, sigma: int, noisy_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, LoadedModelInfo]:
        """
        Thread-safely ensure the requested model is active and run CPU inference.

        The model forward method already performs residual subtraction (y - R(y))
        and clamping when clamp_output=True.
        """
        norm_model, norm_sigma = self.validate_selection(model_type, sigma)
        with self._lock:
            model, info = self._ensure_loaded_locked(norm_model, norm_sigma)
            model.eval()
            input_tensor = noisy_tensor.to(self.device)
            with torch.inference_mode():
                restored_tensor = model(input_tensor, clamp_output=True)
            return restored_tensor.cpu(), info

    def get_loaded_info(self) -> Optional[LoadedModelInfo]:
        """Return metadata for the currently resident model, if any."""
        with self._lock:
            return self._active_info

    def unload(self) -> Optional[Dict[str, object]]:
        """Explicitly unload the resident model from memory."""
        with self._lock:
            return self._unload_locked()

    def get_catalog(self) -> List[CheckpointCatalogItem]:
        """List all six whitelisted checkpoints with disk availability and load state."""
        with self._lock:
            active_key = self._active_key

        items: List[CheckpointCatalogItem] = []
        for model_type in SUPPORTED_MODELS:
            spec = MODEL_SPECS[model_type]
            for sigma in SUPPORTED_SIGMAS:
                key = (model_type, sigma)
                ckpt_path: Path = CHECKPOINT_WHITELIST[key]
                exists = ckpt_path.is_file()
                size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
                items.append(
                    CheckpointCatalogItem(
                        model_type=model_type,
                        display_name=spec.display_name,
                        description=spec.description,
                        sigma=sigma,
                        checkpoint_filename=ckpt_path.name,
                        available=exists,
                        file_size_mb=size_mb,
                        is_loaded=(active_key == key),
                    )
                )
        return items
