"""
Kaggle-Compatible Preprocessing & Noise Generation Engine for NWPU-RESISC45.

Features:
- Preserves exact Phase 4 train/validation/test assignments from master dataset_manifest.csv.
- Strict split isolation verified by unique image identities (image_id and (category, filename)).
- Deterministic Gaussian noise injection (sigma = 10, 25, 50) using exact Phase 4 seed formula:
    seed = (42 * 1,000,003 + global_idx * 101 + sigma * 7) % (2**32 - 1)
- PNG Compression Level 4: Reduces total disk footprint from 24.85 GB to ~11 GB,
  preventing Kaggle /kaggle/working 20 GB quota exhaustion.
- Strict writing under output directory (e.g. /kaggle/working/data/processed/).
  Never writes to read-only /kaggle/input/.
- Supports single-category pilot mode (--pilot-category) for pre-flight disk and quality verification.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn


def add_gaussian_noise(image_bgr: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """
    Generate zero-mean Gaussian noise with standard deviation sigma,
    add to image, clip strictly to [0, 255], and return uint8 array.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=image_bgr.shape).astype(np.float32)
    noisy_float = image_bgr.astype(np.float32) + noise
    noisy_clipped = np.clip(noisy_float, 0.0, 255.0)
    return np.round(noisy_clipped).astype(np.uint8)


def resolve_raw_image_path(raw_base: Path, category: str, filename: str) -> Path:
    """
    Locates raw JPEG image across standard Kaggle and local paths.
    """
    candidates = [
        raw_base / category / filename,
        raw_base / "NWPU-RESISC45" / category / filename,
        raw_base / "data" / "raw" / "NWPU-RESISC45" / category / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    # Fallback search if nested
    matches = list(raw_base.glob(f"**/{category}/{filename}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Raw image {filename} in category {category} not found in {raw_base}")


def process_image_task(item):
    """
    Worker task:
    1. Reads clean JPEG from raw directory.
    2. Writes clean PNG (compression level 4).
    3. Generates and writes noisy PNGs for sigma 10, 25, 50 (compression level 4).
    """
    row_dict, raw_base_str, output_dir_str, compression_level = item
    raw_base = Path(raw_base_str)
    output_dir = Path(output_dir_str)

    category = row_dict["category"]
    src_filename = row_dict["source_filename"]
    clean_filename = row_dict["clean_filename"]
    split = row_dict["split"]
    image_id = row_dict["image_id"]

    # Compute global index from image_id (NWPU_00001 -> 0)
    global_idx = int(image_id.replace("NWPU_", "")) - 1
    base_seed = 42

    # Resolve raw source path
    src_path = resolve_raw_image_path(raw_base, category, src_filename)
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"status": "error", "message": f"Failed to read image: {src_path}"}

    if bgr.shape != (256, 256, 3):
        return {"status": "error", "message": f"Invalid shape {bgr.shape}: {src_path}"}

    # Output paths
    clean_out = output_dir / split / "clean" / clean_filename
    noisy_10_out = output_dir / split / "noisy" / "sigma_10" / clean_filename
    noisy_25_out = output_dir / split / "noisy" / "sigma_25" / clean_filename
    noisy_50_out = output_dir / split / "noisy" / "sigma_50" / clean_filename

    # Save clean PNG with specified compression level
    cv2.imwrite(str(clean_out), bgr, [cv2.IMWRITE_PNG_COMPRESSION, compression_level])

    # Generate and save noisy PNGs
    sigmas = [(10, noisy_10_out), (25, noisy_25_out), (50, noisy_50_out)]
    for sigma, out_path in sigmas:
        img_seed = int((base_seed * 1000003 + global_idx * 101 + sigma * 7) % (2**32 - 1))
        noisy_bgr = add_gaussian_noise(bgr, sigma, img_seed)
        cv2.imwrite(str(out_path), noisy_bgr, [cv2.IMWRITE_PNG_COMPRESSION, compression_level])

    return {"status": "ok", "image_id": image_id}


def run_kaggle_preprocessing(
    raw_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    compression_level: int = 4,
    pilot_category: str = None,
    num_workers: int = 4
) -> dict:
    t_start = time.time()
    print("=" * 70)
    print("KAGGLE PREPROCESSING & GAUSSIAN NOISE GENERATION PIPELINE")
    print("=" * 70)
    print(f"Raw Dataset Base:    {raw_dir}")
    print(f"Master Manifest:     {manifest_path}")
    print(f"Output Directory:    {output_dir}")
    print(f"PNG Compression:     Level {compression_level} (Balanced for safe disk usage)")
    print(f"Worker Threads:      {num_workers}")
    print(f"Mode:                {'PILOT (' + pilot_category + ')' if pilot_category else 'FULL DATASET (45 Categories)'}")
    print("=" * 70)

    # 1. Validate Master Manifest
    if not manifest_path.exists():
        raise FileNotFoundError(f"Master manifest not found: {manifest_path}")

    df_manifest = pd.read_csv(manifest_path)
    print(f"\n[Step 1/5] Loaded Master Manifest: {len(df_manifest):,} total entries.")

    # Verify original Phase 4 split counts
    total_rows = len(df_manifest)
    train_count = (df_manifest["split"] == "train").sum()
    val_count = (df_manifest["split"] == "validation").sum()
    test_count = (df_manifest["split"] == "test").sum()

    assert total_rows == 31500, f"Expected 31,500 total rows, found {total_rows}"
    assert train_count == 22050, f"Expected 22,050 Train rows, found {train_count}"
    assert val_count == 4725, f"Expected 4,725 Validation rows, found {val_count}"
    assert test_count == 4725, f"Expected 4,725 Test rows, found {test_count}"
    print(f"  [OK] Master manifest partition counts verified: 22,050 Train, 4,725 Val, 4,725 Test.")

    # 2. Verify Split Isolation Using Unique Identities
    print("\n[Step 2/5] Verifying Strict Split Isolation (Zero Leakage)...")
    train_ids = set(df_manifest[df_manifest["split"] == "train"]["image_id"])
    val_ids = set(df_manifest[df_manifest["split"] == "validation"]["image_id"])
    test_ids = set(df_manifest[df_manifest["split"] == "test"]["image_id"])

    assert len(train_ids.intersection(val_ids)) == 0, "Leakage: Train overlaps with Validation by image_id!"
    assert len(train_ids.intersection(test_ids)) == 0, "Leakage: Train overlaps with Test by image_id!"
    assert len(val_ids.intersection(test_ids)) == 0, "Leakage: Validation overlaps with Test by image_id!"

    # Also verify by (category, source_filename) tuple
    df_tr = df_manifest[df_manifest["split"] == "train"]
    df_va = df_manifest[df_manifest["split"] == "validation"]
    df_te = df_manifest[df_manifest["split"] == "test"]

    tr_tuples = set(zip(df_tr["category"], df_tr["source_filename"]))
    va_tuples = set(zip(df_va["category"], df_va["source_filename"]))
    te_tuples = set(zip(df_te["category"], df_te["source_filename"]))

    assert len(tr_tuples.intersection(va_tuples)) == 0, "Leakage: Train overlaps with Validation by (category, file)!"
    assert len(tr_tuples.intersection(te_tuples)) == 0, "Leakage: Train overlaps with Test by (category, file)!"
    assert len(te_tuples.intersection(va_tuples)) == 0, "Leakage: Validation overlaps with Test by (category, file)!"
    print("  [OK] Zero data leakage strictly verified across image_id and (category, filename) identities.")

    # Filter to pilot category if requested
    if pilot_category:
        df_work = df_manifest[df_manifest["category"].str.lower() == pilot_category.lower()].copy().reset_index(drop=True)
        if len(df_work) == 0:
            raise ValueError(f"Category '{pilot_category}' not found in manifest!")
        print(f"\n[Pilot Selection] Processing category '{pilot_category}': {len(df_work)} clean images.")
        print(f"  - Train:      {(df_work['split'] == 'train').sum()} images")
        print(f"  - Validation: {(df_work['split'] == 'validation').sum()} images")
        print(f"  - Test:       {(df_work['split'] == 'test').sum()} images")
    else:
        df_work = df_manifest.copy()

    # 3. Create Target Directory Tree
    print("\n[Step 3/5] Initializing Destination Directory Tree...")
    splits = ["train", "validation", "test"]
    subdirs = ["clean", "noisy/sigma_10", "noisy/sigma_25", "noisy/sigma_50"]
    for s in splits:
        for sub in subdirs:
            (output_dir / s / sub).mkdir(parents=True, exist_ok=True)
    print(f"  [OK] Directories initialized under {output_dir}")

    # 4. Multithreaded Processing
    total_images_to_generate = len(df_work) * 4
    print(f"\n[Step 4/5] Generating Clean & Noisy PNGs (Total to write: {total_images_to_generate:,} PNGs)...")
    tasks = [
        (row.to_dict(), str(raw_dir), str(output_dir), compression_level)
        for _, row in df_work.iterrows()
    ]

    t0 = time.time()
    errors = []
    processed_count = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for res in executor.map(process_image_task, tasks):
            if res.get("status") == "ok":
                processed_count += 1
            else:
                errors.append(res.get("message"))

            if processed_count % 100 == 0 or processed_count == len(tasks):
                now = time.time()
                el = now - t0
                pct = (processed_count / len(tasks)) * 100
                rate = (processed_count * 4) / el if el > 0 else 0
                print(f"  Processed: {processed_count:>5,} / {len(tasks):,} images ({pct:5.1f}%) | {rate:5.1f} PNGs/sec | Elapsed: {el:5.1f}s")

    elapsed_time = time.time() - t0
    if errors:
        raise RuntimeError(f"Encountered {len(errors)} errors during processing: {errors[:5]}")

    print(f"  [OK] Generation completed in {elapsed_time:.2f}s ({elapsed_time/60:.2f} min).")

    # Save matching processed manifest
    output_manifest_path = output_dir / "dataset_manifest.csv"
    # Update paths to point to output_dir
    df_manifest_out = df_work.copy()
    df_manifest_out["clean_path"] = df_manifest_out.apply(
        lambda r: f"data/processed/{r['split']}/clean/{r['clean_filename']}", axis=1
    )
    df_manifest_out["noisy_sigma_10_path"] = df_manifest_out.apply(
        lambda r: f"data/processed/{r['split']}/noisy/sigma_10/{r['clean_filename']}", axis=1
    )
    df_manifest_out["noisy_sigma_25_path"] = df_manifest_out.apply(
        lambda r: f"data/processed/{r['split']}/noisy/sigma_25/{r['clean_filename']}", axis=1
    )
    df_manifest_out["noisy_sigma_50_path"] = df_manifest_out.apply(
        lambda r: f"data/processed/{r['split']}/noisy/sigma_50/{r['clean_filename']}", axis=1
    )
    df_manifest_out.to_csv(output_manifest_path, index=False)
    print(f"  [OK] Saved processed manifest to: {output_manifest_path}")

    # 5. Measure Disk Consumption & Statistics
    print("\n[Step 5/5] Measuring Actual Disk Consumption & Forensic Integrity...")
    total_bytes = 0
    file_count = 0
    clean_bytes = 0
    noisy_bytes = 0

    for root, _, files in os.walk(output_dir):
        for f in files:
            if f.endswith(".png"):
                p = Path(root) / f
                sz = p.stat().st_size
                total_bytes += sz
                file_count += 1
                if "clean" in root:
                    clean_bytes += sz
                else:
                    noisy_bytes += sz

    total_mb = total_bytes / (1024 ** 2)
    clean_mb = clean_bytes / (1024 ** 2)
    noisy_mb = noisy_bytes / (1024 ** 2)
    avg_file_kb = (total_bytes / file_count) / 1024 if file_count > 0 else 0

    print(f"  - Generated Files:      {file_count:,} PNG images")
    print(f"  - Actual Disk Space:    {total_mb:.2f} MB ({total_bytes:,} bytes)")
    print(f"  - Clean Images:         {clean_mb:.2f} MB")
    print(f"  - Noisy Images:         {noisy_mb:.2f} MB")
    print(f"  - Average File Size:    {avg_file_kb:.2f} KB / image")

    # Extrapolate for full 45 categories
    scale_factor = 45 if pilot_category else 1
    extrapolated_images = file_count * scale_factor
    extrapolated_mb = total_mb * scale_factor
    extrapolated_gb = extrapolated_mb / 1024
    extrapolated_time_sec = elapsed_time * scale_factor

    print("\n" + "-" * 70)
    print("STORAGE EXTRAPOLATION & KAGGLE QUOTA COMPATIBILITY")
    print("-" * 70)
    print(f"Extrapolated Full Dataset (126,000 PNGs):  {extrapolated_gb:.2f} GB ({extrapolated_mb:,.1f} MB)")
    print(f"Kaggle /kaggle/working/ Quota:             20.00 GB")
    print(f"Remaining Free Space for Checkpoints:      {20.0 - extrapolated_gb:.2f} GB")
    print(f"Projected Preprocessing Time on Kaggle:    {extrapolated_time_sec/60:.2f} minutes")
    print("-" * 70)

    # 6. Empirical Noise Statistics Check
    print("\n[Quality & Noise Metrics Verification]")
    sample_rows = df_work.head(10)
    stats_by_sigma = {10: {"diff_mean": [], "diff_std": [], "psnr": [], "ssim": []},
                      25: {"diff_mean": [], "diff_std": [], "psnr": [], "ssim": []},
                      50: {"diff_mean": [], "diff_std": [], "psnr": [], "ssim": []}}

    for _, row in sample_rows.iterrows():
        s = row["split"]
        fn = row["clean_filename"]
        clean_p = output_dir / s / "clean" / fn
        clean_img = cv2.imread(str(clean_p))

        for sigma in [10, 25, 50]:
            noisy_p = output_dir / s / "noisy" / f"sigma_{sigma}" / fn
            noisy_img = cv2.imread(str(noisy_p))

            # Residual
            diff = noisy_img.astype(np.float32) - clean_img.astype(np.float32)
            stats_by_sigma[sigma]["diff_mean"].append(np.mean(diff))
            stats_by_sigma[sigma]["diff_std"].append(np.std(diff))
            stats_by_sigma[sigma]["psnr"].append(psnr_fn(clean_img, noisy_img))
            stats_by_sigma[sigma]["ssim"].append(ssim_fn(clean_img, noisy_img, channel_axis=2))

    for sigma in [10, 25, 50]:
        m_mean = np.mean(stats_by_sigma[sigma]["diff_mean"])
        m_std = np.mean(stats_by_sigma[sigma]["diff_std"])
        m_psnr = np.mean(stats_by_sigma[sigma]["psnr"])
        m_ssim = np.mean(stats_by_sigma[sigma]["ssim"])
        print(f"  Sigma {sigma:>2}: Residual Mean = {m_mean:+6.2f} (exp ~0.0) | Empirical Std = {m_std:5.2f} (exp ~{sigma}) | PSNR = {m_psnr:5.2f} dB | SSIM = {m_ssim:.4f}")

    return {
        "file_count": file_count,
        "total_mb": total_mb,
        "avg_file_kb": avg_file_kb,
        "elapsed_time": elapsed_time,
        "extrapolated_gb": extrapolated_gb,
        "extrapolated_time_min": extrapolated_time_sec / 60,
        "stats_by_sigma": stats_by_sigma
    }


def main():
    parser = argparse.ArgumentParser(description="Kaggle Preprocessing & Noise Generation Pipeline")
    parser.add_argument("--raw-dir", type=str, default="data/raw/NWPU-RESISC45", help="Path to raw NWPU-RESISC45")
    parser.add_argument("--manifest-path", type=str, default="data/processed/dataset_manifest.csv", help="Path to master manifest")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory for processed files")
    parser.add_argument("--compression-level", type=int, default=4, help="PNG compression level (0-9)")
    parser.add_argument("--pilot-category", type=str, default=None, help="Pilot category name (e.g. airplane)")
    parser.add_argument("--num-workers", type=int, default=4, help="Worker threads")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else project_root / args.raw_dir
    manifest_path = Path(args.manifest_path) if Path(args.manifest_path).is_absolute() else project_root / args.manifest_path
    output_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else project_root / args.output_dir

    run_kaggle_preprocessing(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        output_dir=output_dir,
        compression_level=args.compression_level,
        pilot_category=args.pilot_category,
        num_workers=args.num_workers
    )


if __name__ == "__main__":
    main()
