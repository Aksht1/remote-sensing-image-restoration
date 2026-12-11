"""
Dataset Splitting Pipeline for NWPU-RESISC45 Remote Sensing Benchmark.

Performs category-stratified, reproducible, leakage-free splitting into:
- 70% Train (22,050 images, 490 per category)
- 15% Validation (4,725 images, 105 per category)
- 15% Test (4,725 images, 105 per category)

Generates data/processed/dataset_manifest.csv mapping each original image
to its designated split, unique ID, clean target, and noise paths.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def create_splits(
    raw_dir: Path = Path("data/raw/NWPU-RESISC45"),
    output_manifest: Path = Path("data/processed/dataset_manifest.csv"),
    seed: int = 42,
    train_per_cat: int = 490,
    val_per_cat: int = 105,
    test_per_cat: int = 105
) -> pd.DataFrame:
    """
    Perform stratified, leakage-free splitting across all categories.
    """
    raw_dir = Path(raw_dir)
    output_manifest = Path(output_manifest)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    categories = sorted([d.name for d in raw_dir.iterdir() if d.is_dir()])
    if len(categories) != 45:
        raise ValueError(f"Expected 45 categories, found {len(categories)}")

    total_expected = (train_per_cat + val_per_cat + test_per_cat) * len(categories)
    print(f"[Splits] Discovered {len(categories)} scene categories.")
    print(f"[Splits] Target per category: Train={train_per_cat}, Val={val_per_cat}, Test={test_per_cat} (Sum={train_per_cat + val_per_cat + test_per_cat})")
    print(f"[Splits] Total dataset size: {total_expected:,} images")
    print(f"[Splits] Random seed: {seed}")

    records = []
    global_id = 1

    # Deterministic RNG base
    for cat_idx, category in enumerate(categories):
        cat_dir = raw_dir / category
        image_files = sorted(list(cat_dir.glob("*.jpg")))

        if len(image_files) != (train_per_cat + val_per_cat + test_per_cat):
            raise ValueError(
                f"Category '{category}' has {len(image_files)} images, "
                f"expected {train_per_cat + val_per_cat + test_per_cat}"
            )

        # Reproducible deterministic permutation per category
        rng = np.random.RandomState(seed + cat_idx)
        perm = rng.permutation(len(image_files))

        train_indices = perm[:train_per_cat]
        val_indices = perm[train_per_cat:train_per_cat + val_per_cat]
        test_indices = perm[train_per_cat + val_per_cat:]

        for idx_in_cat, img_idx in enumerate(perm):
            img_file = image_files[img_idx]
            if img_idx in train_indices:
                split_name = "train"
            elif img_idx in val_indices:
                split_name = "validation"
            else:
                split_name = "test"

            clean_filename = f"{img_file.stem}.png"
            image_id = f"NWPU_{global_id:05d}"
            global_id += 1

            records.append({
                "image_id": image_id,
                "category": category,
                "split": split_name,
                "source_filename": img_file.name,
                "source_path": str(img_file.as_posix()),
                "clean_filename": clean_filename,
                "clean_path": f"data/processed/{split_name}/clean/{clean_filename}",
                "noisy_sigma_10_path": f"data/processed/{split_name}/noisy/sigma_10/{clean_filename}",
                "noisy_sigma_25_path": f"data/processed/{split_name}/noisy/sigma_25/{clean_filename}",
                "noisy_sigma_50_path": f"data/processed/{split_name}/noisy/sigma_50/{clean_filename}"
            })

    df_manifest = pd.DataFrame(records)

    # Verification checks
    train_count = (df_manifest["split"] == "train").sum()
    val_count = (df_manifest["split"] == "validation").sum()
    test_count = (df_manifest["split"] == "test").sum()

    print("\n" + "=" * 60)
    print("DATASET SPLIT VERIFICATION:")
    print("=" * 60)
    print(f"Training Images:   {train_count:,} ({train_count/len(df_manifest)*100:.1f}%)")
    print(f"Validation Images: {val_count:,} ({val_count/len(df_manifest)*100:.1f}%)")
    print(f"Testing Images:    {test_count:,} ({test_count/len(df_manifest)*100:.1f}%)")
    print(f"Total Images:      {len(df_manifest):,}")

    assert train_count == 22050, f"Expected 22,050 train images, got {train_count}"
    assert val_count == 4725, f"Expected 4,725 val images, got {val_count}"
    assert test_count == 4725, f"Expected 4,725 test images, got {test_count}"

    # Strict Leakage Checks
    train_sources = set(df_manifest[df_manifest["split"] == "train"]["source_path"])
    val_sources = set(df_manifest[df_manifest["split"] == "validation"]["source_path"])
    test_sources = set(df_manifest[df_manifest["split"] == "test"]["source_path"])

    leak_train_val = train_sources.intersection(val_sources)
    leak_train_test = train_sources.intersection(test_sources)
    leak_val_test = val_sources.intersection(test_sources)

    if leak_train_val or leak_train_test or leak_val_test:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED! "
            f"Train-Val: {len(leak_train_val)}, "
            f"Train-Test: {len(leak_train_test)}, "
            f"Val-Test: {len(leak_val_test)}"
        )

    print("\n[Leakage Check] Disjoint sets verified. Zero overlap between Train, Validation, and Test.")

    # Check category balance per split
    cat_split_summary = df_manifest.groupby(["category", "split"]).size().unstack(fill_value=0)
    assert (cat_split_summary["train"] == 490).all(), "Train category count mismatch"
    assert (cat_split_summary["validation"] == 105).all(), "Validation category count mismatch"
    assert (cat_split_summary["test"] == 105).all(), "Test category count mismatch"
    print("[Stratification Check] Exactly 490 train, 105 val, 105 test across all 45 categories.")

    # Save CSV Manifest
    df_manifest.to_csv(output_manifest, index=False)
    print(f"\n[Manifest] Saved complete dataset manifest to: {output_manifest}")

    return df_manifest


def main():
    parser = argparse.ArgumentParser(description="Generate leakage-free dataset splits for NWPU-RESISC45")
    parser.add_argument("--raw-dir", type=str, default="data/raw/NWPU-RESISC45", help="Path to raw dataset")
    parser.add_argument("--manifest", type=str, default="data/processed/dataset_manifest.csv", help="Path for manifest CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    create_splits(
        raw_dir=Path(args.raw_dir),
        output_manifest=Path(args.manifest),
        seed=args.seed
    )


if __name__ == "__main__":
    main()
