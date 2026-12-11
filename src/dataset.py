"""
PyTorch Dataset Implementation for Remote Sensing Image Denoising.

Loads paired clean ground truth and degraded noisy satellite images from NWPU-RESISC45.
Features:
- Manifest-driven loading from data/processed/dataset_manifest.csv
- Deterministic, on-the-fly Gaussian noise generation (Option A for lightweight Kaggle execution)
- Exact reproducibility matching Phase 4 seed formula:
    seed = (42 * 1,000,003 + idx * 101 + sigma * 7) % (2**32 - 1)
- Support for sigma = 10, 25, 50 (or multiple/mixed noise regimes)
- Strict split isolation: 'train', 'validation', 'test'
- Normalization to [0.0, 1.0] float32 tensors
- Synchronized spatial data augmentations (flips, 90-degree rotations for train only)
- Backward compatibility: supports both pre-generated noisy images and on-the-fly generation
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def add_gaussian_noise(image_bgr: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """
    Generate zero-mean Gaussian noise with standard deviation sigma,
    add to image, clip strictly to [0, 255], and return uint8 array.
    Preserves exact Phase 4 deterministic behavior.

    Args:
        image_bgr: uint8 NumPy array of shape (H, W, 3) in [0, 255]
        sigma: Gaussian noise standard deviation in pixel intensity units
        seed: Deterministic integer seed for this specific image and sigma

    Returns:
        noisy_bgr: uint8 NumPy array of shape (H, W, 3) in [0, 255]
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=image_bgr.shape).astype(np.float32)
    noisy_float = image_bgr.astype(np.float32) + noise
    noisy_clipped = np.clip(noisy_float, 0.0, 255.0)
    return np.round(noisy_clipped).astype(np.uint8)


class SynchronizedAugmentation:
    """
    Applies identical random spatial transformations to both clean and noisy images.
    Preserves exact pixel-to-pixel coordinate alignment.
    """

    def __init__(
        self,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        rot90_prob: float = 0.5
    ):
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rot90_prob = rot90_prob

    def __call__(
        self,
        noisy: np.ndarray,
        clean: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Random Horizontal Flip
        if np.random.rand() < self.hflip_prob:
            noisy = np.fliplr(noisy)
            clean = np.fliplr(clean)

        # Random Vertical Flip
        if np.random.rand() < self.vflip_prob:
            noisy = np.flipud(noisy)
            clean = np.flipud(clean)

        # Random 90-degree Rotation (0, 90, 180, or 270 degrees)
        if np.random.rand() < self.rot90_prob:
            k = np.random.choice([1, 2, 3])
            noisy = np.rot90(noisy, k)
            clean = np.rot90(clean, k)

        return np.ascontiguousarray(noisy), np.ascontiguousarray(clean)


class RemoteSensingDenoisingDataset(Dataset):
    """
    PyTorch Dataset for paired satellite image denoising.
    Supports both dynamic on-the-fly noise generation and pre-generated noisy files.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path] = "data/processed/dataset_manifest.csv",
        split: str = "train",
        sigma: Union[int, List[int], str] = 25,
        transform: bool = False,
        max_samples: Optional[int] = None,
        base_dir: Optional[Union[str, Path]] = None,
        dynamic_noise: bool = True,
        base_seed: int = 42
    ):
        """
        Args:
            manifest_path: Path to dataset_manifest.csv
            split: 'train', 'validation', or 'test'
            sigma: Noise level: 10, 25, 50, list [10, 25, 50], or 'all'/'mixed'
            transform: Whether to apply synchronized spatial augmentations (train only)
            max_samples: Optional upper limit on samples for pilot runs / testing
            base_dir: Root directory of the repository (defaults to project root)
            dynamic_noise: If True, generate noise deterministically in memory (0 disk storage)
            base_seed: Master random seed for noise generation (default 42)
        """
        super().__init__()
        self.split = split.lower().strip()
        if self.split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'validation', or 'test'.")

        self.base_dir = Path(base_dir).resolve() if base_dir else Path(".").resolve()
        manifest_file = Path(manifest_path) if Path(manifest_path).is_absolute() else (self.base_dir / manifest_path)

        if not manifest_file.exists():
            if Path(manifest_path).exists():
                manifest_file = Path(manifest_path).resolve()
            else:
                raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

        self.manifest_dir = manifest_file.parent.resolve()
        self.dynamic_noise = dynamic_noise
        self.base_seed = base_seed

        df_all = pd.read_csv(manifest_file)
        self.df = df_all[df_all["split"] == self.split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"No records found for split '{self.split}' in {manifest_file}")

        # Parse requested noise levels
        valid_sigmas = {10, 25, 50}
        if isinstance(sigma, str) and sigma.lower() in {"all", "mixed"}:
            self.sigmas = [10, 25, 50]
            self.mode = "mixed"
        elif isinstance(sigma, (list, tuple)):
            self.sigmas = [int(s) for s in sigma]
            for s in self.sigmas:
                if s not in valid_sigmas:
                    raise ValueError(f"Invalid sigma {s}. Must be 10, 25, or 50.")
            self.mode = "multi" if len(self.sigmas) > 1 else "single"
        else:
            s_val = int(sigma)
            if s_val not in valid_sigmas:
                raise ValueError(f"Invalid sigma {s_val}. Must be 10, 25, or 50.")
            self.sigmas = [s_val]
            self.mode = "single"

        # Build list of samples: (row_index, sigma)
        self.samples = []
        if self.mode == "single":
            s = self.sigmas[0]
            for idx in range(len(self.df)):
                self.samples.append((idx, s))
        else:
            for idx in range(len(self.df)):
                for s in self.sigmas:
                    self.samples.append((idx, s))

        # Restrict to subset if max_samples is specified (useful for pilot training)
        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[:max_samples]

        # Spatial augmentations only for training if enabled
        if transform and self.split == "train":
            self.augmentor = SynchronizedAugmentation()
        else:
            self.augmentor = None

    def _resolve_image_path(self, rel_path: str) -> Path:
        """
        Resolves relative image path across local workspace and Kaggle input directories.
        """
        p = self.base_dir / rel_path
        if p.exists():
            return p

        p_man = self.manifest_dir / rel_path
        if p_man.exists():
            return p_man

        # Strip prefixes
        stripped = rel_path
        for prefix in ["data/processed/", "processed/", "data/raw/", "raw/", "data/"]:
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):]
                break

        for candidate_dir in [self.manifest_dir, self.base_dir]:
            cand = candidate_dir / stripped
            if cand.exists():
                return cand

        return p

    def _resolve_clean_path(self, row: pd.Series) -> Path:
        """
        Finds the clean ground truth image from either processed clean PNG or original raw JPEG.
        Enables seamless execution on Kaggle where only raw images are present.
        """
        category = str(row["category"])
        src_fn = str(row["source_filename"])
        clean_fn = str(row["clean_filename"])

        candidates = [
            # 1. Processed clean PNG path if available
            self._resolve_image_path(str(row["clean_path"])),
            # 2. Raw JPEG source path from manifest
            self._resolve_image_path(str(row["source_path"])),
            # 3. Standard raw locations
            self.base_dir / "data" / "raw" / "NWPU-RESISC45" / category / src_fn,
            self.manifest_dir.parent / "raw" / "NWPU-RESISC45" / category / src_fn,
            self.manifest_dir / "raw" / "NWPU-RESISC45" / category / src_fn,
            self.manifest_dir / "data" / "raw" / "NWPU-RESISC45" / category / src_fn,
            # 4. Direct category directory (e.g. if unzipped directly or attached in Kaggle)
            Path("/kaggle/input/datasets/akshatdadwal/nwpu-resisc45-raw-dataset-and-manifest/NWPU-RESISC45/NWPU-RESISC45") / category / src_fn,
            self.base_dir / "NWPU-RESISC45" / category / src_fn,
            self.base_dir / category / src_fn,
            Path("/kaggle/working/data/raw/NWPU-RESISC45") / category / src_fn,
            Path("/kaggle/working/NWPU-RESISC45") / category / src_fn,
            Path("/kaggle/input/nwpu-resisc45-raw/NWPU-RESISC45") / category / src_fn,
            Path("/kaggle/input/nwpu-resisc45-raw") / category / src_fn
        ]

        for p in candidates:
            if p.exists():
                return p

        # Fallback to candidates[0]
        return candidates[0]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        df_idx, sigma = self.samples[index]
        row = self.df.iloc[df_idx]

        clean_rel_path = str(row["clean_path"])
        noisy_rel_path = str(row[f"noisy_sigma_{sigma}_path"])

        # 1. Load clean ground truth image
        clean_full_path = self._resolve_clean_path(row)
        clean_bgr = cv2.imread(str(clean_full_path), cv2.IMREAD_COLOR)
        if clean_bgr is None:
            raise FileNotFoundError(
                f"Clean image missing or unreadable: {clean_full_path}. "
                f"Please verify raw or processed dataset path."
            )

        # Check dimension consistency
        if clean_bgr.shape != (256, 256, 3):
            raise ValueError(f"Clean image dimension mismatch: {clean_bgr.shape}. Expected (256, 256, 3).")

        # 2. Obtain noisy degraded input
        # Option A: Deterministic on-the-fly generation in memory
        if self.dynamic_noise:
            # Deterministic seed using global index from image_id (NWPU_00001 -> idx 0)
            img_id_str = str(row["image_id"])
            if img_id_str.startswith("NWPU_"):
                global_idx = int(img_id_str.replace("NWPU_", "")) - 1
            else:
                global_idx = int(df_idx)

            img_seed = int((self.base_seed * 1000003 + global_idx * 101 + sigma * 7) % (2**32 - 1))
            noisy_bgr = add_gaussian_noise(clean_bgr, sigma, img_seed)
        else:
            # Load pre-generated file from disk if dynamic_noise is explicitly False
            noisy_full_path = self._resolve_image_path(noisy_rel_path)
            noisy_bgr = cv2.imread(str(noisy_full_path), cv2.IMREAD_COLOR)
            if noisy_bgr is None:
                # Automatic fallback to dynamic generation if file is missing
                img_id_str = str(row["image_id"])
                global_idx = int(img_id_str.replace("NWPU_", "")) - 1 if img_id_str.startswith("NWPU_") else int(df_idx)
                img_seed = int((self.base_seed * 1000003 + global_idx * 101 + sigma * 7) % (2**32 - 1))
                noisy_bgr = add_gaussian_noise(clean_bgr, sigma, img_seed)

        if noisy_bgr.shape != (256, 256, 3):
            raise ValueError(f"Noisy image dimension mismatch: {noisy_bgr.shape}. Expected (256, 256, 3).")

        # Convert BGR to RGB
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        noisy_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB)

        # Apply synchronized spatial transformations if configured (train split only)
        if self.augmentor is not None:
            noisy_rgb, clean_rgb = self.augmentor(noisy_rgb, clean_rgb)

        # Normalize pixel values to [0.0, 1.0] float32
        noisy_norm = noisy_rgb.astype(np.float32) / 255.0
        clean_norm = clean_rgb.astype(np.float32) / 255.0

        # Convert (H, W, C) -> (C, H, W) PyTorch Tensor
        noisy_tensor = torch.from_numpy(noisy_norm).permute(2, 0, 1)
        clean_tensor = torch.from_numpy(clean_norm).permute(2, 0, 1)

        return {
            "noisy": noisy_tensor,
            "clean": clean_tensor,
            "image_id": str(row["image_id"]),
            "category": str(row["category"]),
            "sigma": int(sigma),
            "split": self.split,
            "clean_path": clean_rel_path,
            "noisy_path": noisy_rel_path
        }
