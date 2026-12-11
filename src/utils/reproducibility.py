"""
Reproducibility Utilities for Remote Sensing Image Denoising.

Provides centralized management for:
- Saving and restoring all RNG states:
  - Python standard library 'random' state
  - NumPy random state
  - PyTorch CPU RNG state
  - PyTorch CUDA RNG state (all GPUs)
  - DataLoader torch.Generator state
- Setting deterministic flags for reproducibility audits
"""

import random
from typing import Any, Dict, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader


def get_rng_states(dataloader: Optional[DataLoader] = None) -> Dict[str, Any]:
    """
    Captures complete snapshot of all random number generators.

    Args:
        dataloader: Optional DataLoader whose generator state should be captured.

    Returns:
        Dictionary containing all active RNG states.
    """
    states = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        try:
            states["torch_cuda_rng_state"] = torch.cuda.get_rng_state_all()
        except Exception:
            states["torch_cuda_rng_state"] = torch.cuda.get_rng_state()
    else:
        states["torch_cuda_rng_state"] = None

    if dataloader is not None and hasattr(dataloader, "generator") and dataloader.generator is not None:
        states["dataloader_generator_state"] = dataloader.generator.get_state()
    else:
        states["dataloader_generator_state"] = None

    return states


def set_rng_states(states: Dict[str, Any], dataloader: Optional[DataLoader] = None) -> bool:
    """
    Restores all random number generators from a saved state snapshot.

    Args:
        states: Dictionary of saved RNG states.
        dataloader: Optional DataLoader whose generator state should be restored.

    Returns:
        True if all available states were restored successfully.
    """
    if not states or not isinstance(states, dict):
        return False

    if "python_random_state" in states and states["python_random_state"] is not None:
        random.setstate(states["python_random_state"])

    if "numpy_random_state" in states and states["numpy_random_state"] is not None:
        np.random.set_state(states["numpy_random_state"])

    if "torch_cpu_rng_state" in states and states["torch_cpu_rng_state"] is not None:
        torch.set_rng_state(states["torch_cpu_rng_state"])

    if "torch_cuda_rng_state" in states and states["torch_cuda_rng_state"] is not None and torch.cuda.is_available():
        try:
            cuda_state = states["torch_cuda_rng_state"]
            if isinstance(cuda_state, list):
                torch.cuda.set_rng_state_all(cuda_state)
            else:
                torch.cuda.set_rng_state(cuda_state)
        except Exception as e:
            print(f"[Reproducibility] Notice: CUDA RNG state restore: {e}")

    if dataloader is not None and "dataloader_generator_state" in states and states["dataloader_generator_state"] is not None:
        if hasattr(dataloader, "generator") and dataloader.generator is not None:
            dataloader.generator.set_state(states["dataloader_generator_state"])

    return True


def seed_everything(seed: int = 42, deterministic: bool = False):
    """
    Seeds all random number generators and optionally enables deterministic algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
