"""
PyTorch DataLoader Pipeline for Remote Sensing Image Denoising.

Provides reproducible, thread-safe data loading for Training, Validation, and Testing.
Features:
- Configurable batch size and worker count
- Shuffling strictly for training; deterministic sequential order for validation and testing
- Safe execution on Windows AMD64 systems
- Configurable noise level selection (single sigma: 10, 25, 50, or mixed regimes)
- Reproducible worker initialization seeding
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataset import RemoteSensingDenoisingDataset


def seed_worker(worker_id: int):
    """
    Sets reproducible random seeds for each DataLoader worker thread/process.
    """
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    import numpy as np
    import random
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    manifest_path: Union[str, Path] = "data/processed/dataset_manifest.csv",
    split: str = "train",
    sigma: Union[int, List[int], str] = 25,
    batch_size: int = 16,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    transform: bool = False,
    max_samples: Optional[int] = None,
    pin_memory: bool = False,
    seed: int = 42,
    base_dir: Optional[Union[str, Path]] = None,
    dynamic_noise: bool = True
) -> DataLoader:
    """
    Create a single DataLoader for a given dataset split and noise level.

    Args:
        manifest_path: Path to dataset_manifest.csv
        split: 'train', 'validation', or 'test'
        sigma: Noise level: 10, 25, 50, list, or 'all'/'mixed'
        batch_size: Mini-batch size
        shuffle: If None, automatically True for train and False for val/test
        num_workers: Number of subprocesses for data loading (0 recommended on Windows)
        transform: Apply spatial augmentations (only applied if split == 'train')
        max_samples: Optional limit on samples (e.g. for pilot runs)
        pin_memory: Pin memory for GPU transfer
        seed: Random seed for generator
        base_dir: Project root directory
        dynamic_noise: If True, generate noise deterministically in memory

    Returns:
        DataLoader instance
    """
    dataset = RemoteSensingDenoisingDataset(
        manifest_path=manifest_path,
        split=split,
        sigma=sigma,
        transform=transform,
        max_samples=max_samples,
        base_dir=base_dir,
        dynamic_noise=dynamic_noise
    )

    if shuffle is None:
        shuffle = (split == "train")

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
        drop_last=(split == "train")
    )


def get_dataloaders(
    manifest_path: Union[str, Path] = "data/processed/dataset_manifest.csv",
    sigma: Union[int, List[int], str] = 25,
    batch_size: int = 16,
    num_workers: int = 0,
    augment_train: bool = True,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    seed: int = 42,
    base_dir: Optional[Union[str, Path]] = None
) -> Dict[str, DataLoader]:
    """
    Create all three DataLoaders (Train, Validation, Test) in a single unified call.

    Returns:
        Dictionary with keys: 'train', 'validation', 'test'
    """
    train_loader = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=sigma,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        transform=augment_train,
        max_samples=max_train_samples,
        seed=seed,
        base_dir=base_dir
    )

    val_loader = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=sigma,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        transform=False,
        max_samples=max_val_samples,
        seed=seed,
        base_dir=base_dir
    )

    test_loader = create_dataloader(
        manifest_path=manifest_path,
        split="test",
        sigma=sigma,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        transform=False,
        seed=seed,
        base_dir=base_dir
    )

    return {
        "train": train_loader,
        "validation": val_loader,
        "test": test_loader
    }
