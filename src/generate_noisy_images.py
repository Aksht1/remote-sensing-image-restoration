"""
Synthetic Gaussian Noise Generation Engine for NWPU-RESISC45.

Generates paired clean and noisy datasets across three calibrated degradation regimes:
- Low Noise:    sigma = 10
- Medium Noise: sigma = 25
- High Noise:   sigma = 50

Pixel intensities are processed strictly in [0, 255] and clipped to [0, 255].
Uses thread-parallel execution and deterministic random seeding for full reproducibility.
Original images in data/raw/ are strictly read-only and preserved.
"""

import argparse
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def add_gaussian_noise(image_bgr: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """
    Generate zero-mean Gaussian noise with standard deviation sigma,
    add to image, clip strictly to [0, 255], and return uint8 array.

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


def process_single_image(row_tuple) -> dict:
    """
    Worker function to process one image row from the manifest:
    1. Read original clean JPEG image.
    2. Save standardized clean PNG to designated clean folder.
    3. Generate and save synthetic noisy PNGs for sigma=10, 25, 50.
    """
    idx, row, base_seed = row_tuple
    src_path = Path(row["source_path"])
    clean_out_path = Path(row["clean_path"])
    noisy_10_path = Path(row["noisy_sigma_10_path"])
    noisy_25_path = Path(row["noisy_sigma_25_path"])
    noisy_50_path = Path(row["noisy_sigma_50_path"])

    if not src_path.exists():
        return {"status": "error", "message": f"Source file missing: {src_path}"}

    # Read clean image
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"status": "error", "message": f"Failed to decode image: {src_path}"}

    if bgr.shape != (256, 256, 3):
        return {"status": "error", "message": f"Unexpected shape {bgr.shape} for: {src_path}"}

    # Save clean target as lossless PNG (compression=0 for maximum I/O speed)
    cv2.imwrite(str(clean_out_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 0])

    # Generate and save noisy counterparts for each sigma
    sigmas = [(10, noisy_10_path), (25, noisy_25_path), (50, noisy_50_path)]
    for sigma, out_path in sigmas:
        # Unique deterministic seed per image index and noise level
        img_seed = int((base_seed * 1000003 + idx * 101 + sigma * 7) % (2**32 - 1))
        noisy_bgr = add_gaussian_noise(bgr, sigma, img_seed)
        cv2.imwrite(str(out_path), noisy_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 0])

    return {"status": "ok", "image_id": row["image_id"]}


def generate_all_noisy_images(
    manifest_path: Path = Path("data/processed/dataset_manifest.csv"),
    base_seed: int = 42,
    num_workers: int = 8
):
    """
    Generate the complete processed clean and noisy image dataset.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest file {manifest_path} not found. "
            f"Please run src/create_dataset_splits.py first."
        )

    df_manifest = pd.read_csv(manifest_path)
    print(f"[Generator] Loaded manifest with {len(df_manifest):,} images.")

    # Create destination directories
    splits = ["train", "validation", "test"]
    subdirs = ["clean", "noisy/sigma_10", "noisy/sigma_25", "noisy/sigma_50"]
    for s in splits:
        for sub in subdirs:
            target_dir = Path(f"data/processed/{s}/{sub}")
            target_dir.mkdir(parents=True, exist_ok=True)
    print("[Generator] Destination directory tree initialized.")

    # Prepare worker arguments
    tasks = [(idx, row, base_seed) for idx, row in df_manifest.iterrows()]

    print(f"\n[Generator] Starting noise generation across {len(tasks):,} images using {num_workers} worker threads...")
    print(f"            Each image produces: 1 clean PNG + 3 noisy PNGs (sigma 10, 25, 50)")
    print(f"            Total output files to generate: {len(tasks) * 4:,} files.")

    t0 = time.time()
    errors = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for res in tqdm(executor.map(process_single_image, tasks), total=len(tasks), desc="Processing"):
            if res.get("status") != "ok":
                errors.append(res.get("message"))

    t1 = time.time()
    elapsed = t1 - t0

    print("\n" + "=" * 60)
    print(f"[Generator] COMPLETED in {elapsed:.1f} seconds ({len(tasks)/elapsed:.1f} source imgs/s, {len(tasks)*4/elapsed:.1f} writes/s)")
    print("=" * 60)

    if errors:
        print(f"[Generator] Warning: {len(errors)} errors encountered during generation:")
        for err in errors[:10]:
            print(f"  - {err}")
        raise RuntimeError(f"Noise generation encountered {len(errors)} errors.")
    else:
        print("[Generator] All images processed with 0 errors!")


def main():
    parser = argparse.ArgumentParser(description="Synthetic Gaussian Noise Generation Engine")
    parser.add_argument("--manifest", type=str, default="data/processed/dataset_manifest.csv", help="Path to dataset manifest")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads")
    args = parser.parse_args()

    generate_all_noisy_images(
        manifest_path=Path(args.manifest),
        base_seed=args.seed,
        num_workers=args.workers
    )


if __name__ == "__main__":
    main()
