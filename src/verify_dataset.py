"""Dataset Verification for NWPU-RESISC45.

Scans the extracted NWPU-RESISC45 dataset with multi-threaded parallel inspection to verify:
1. Presence of 45 category folders.
2. Approximately 700 images per category (total 31,500 images).
3. Image dimensions (strictly 256 x 256 pixels).
4. Image color format (strictly 3-channel RGB).
5. Identification of corrupted, unreadable, or truncated files.
6. Exports a comprehensive JSON verification report to outputs/metrics/.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from tqdm import tqdm

DEFAULT_RAW_DIR = Path("data/raw/NWPU-RESISC45")
DEFAULT_REPORT_PATH = Path("outputs/metrics/dataset_verification_report.json")
EXPECTED_CATEGORIES = 45
EXPECTED_TOTAL_IMAGES = 31500
EXPECTED_DIMENSIONS = (256, 256)
EXPECTED_MODE = "RGB"


def inspect_single_image(item: Tuple[str, Path]) -> Dict[str, Any]:
    """Inspect one image for integrity, dimensions, mode, and corruption."""
    cat_name, img_path = item
    ext = img_path.suffix.lower()
    
    result = {
        "category": cat_name,
        "filename": img_path.name,
        "extension": ext,
        "dimensions": None,
        "mode": None,
        "error": None
    }

    try:
        # Step 1: verify file integrity and headers
        with Image.open(img_path) as img:
            img.verify()

        # Step 2: load pixels to ensure not truncated
        with Image.open(img_path) as img:
            img.load()
            result["dimensions"] = img.size
            result["mode"] = img.mode

    except Exception as e:
        result["error"] = str(e)

    return result


def verify_dataset(
    dataset_dir: Path = DEFAULT_RAW_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    max_workers: Optional[int] = None
) -> Dict[str, Any]:
    """Run full parallel forensic inspection on raw NWPU-RESISC45 dataset."""
    print("=" * 65)
    print("NWPU-RESISC45 DATASET VERIFICATION SUITE")
    print(f"Dataset Path: {dataset_dir.resolve()}")
    print("=" * 65)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # 1. Identify category directories
    category_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    num_categories = len(category_dirs)
    print(f"[Check 1/5] Category Folders: Found {num_categories} (Expected: {EXPECTED_CATEGORIES})")

    category_image_counts = {}
    all_image_paths = []
    for cat_dir in category_dirs:
        cat_files = [f for f in cat_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
        category_image_counts[cat_dir.name] = len(cat_files)
        all_image_paths.extend([(cat_dir.name, f) for f in cat_files])

    total_images_found = len(all_image_paths)
    print(f"[Check 2/5] Total Image Count: Found {total_images_found} (Expected: {EXPECTED_TOTAL_IMAGES})")

    workers = max_workers or min(32, (os.cpu_count() or 4) * 2)
    print(f"[Check 3/5] Inspecting all {total_images_found} images using {workers} parallel threads...")

    dimension_distribution = defaultdict(int)
    color_mode_distribution = defaultdict(int)
    extension_distribution = defaultdict(int)
    corrupted_images = []
    dimension_mismatches = []
    color_mode_mismatches = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(inspect_single_image, item): item for item in all_image_paths}
        
        with tqdm(total=total_images_found, desc="Inspecting Images", unit="img") as pbar:
            for future in as_completed(futures):
                res = future.result()
                ext = res["extension"]
                extension_distribution[ext] += 1

                if res["error"] is not None:
                    corrupted_images.append({
                        "category": res["category"],
                        "filename": res["filename"],
                        "error": res["error"]
                    })
                else:
                    dim = res["dimensions"]
                    mode = res["mode"]
                    dimension_distribution[f"{dim[0]}x{dim[1]}"] += 1
                    color_mode_distribution[mode] += 1

                    if dim != EXPECTED_DIMENSIONS:
                        dimension_mismatches.append({
                            "category": res["category"],
                            "filename": res["filename"],
                            "dimensions": list(dim)
                        })

                    if mode != EXPECTED_MODE:
                        color_mode_mismatches.append({
                            "category": res["category"],
                            "filename": res["filename"],
                            "mode": mode
                        })

                pbar.update(1)

    # 3. Check verification criteria
    passed_categories = (num_categories == EXPECTED_CATEGORIES)
    passed_total = (total_images_found == EXPECTED_TOTAL_IMAGES)
    passed_dimensions = (
        len(dimension_mismatches) == 0 and
        len(dimension_distribution) == 1 and
        f"{EXPECTED_DIMENSIONS[0]}x{EXPECTED_DIMENSIONS[1]}" in dimension_distribution
    )
    passed_color_mode = (
        len(color_mode_mismatches) == 0 and
        len(color_mode_distribution) == 1 and
        EXPECTED_MODE in color_mode_distribution
    )
    passed_corruption = (len(corrupted_images) == 0)

    overall_passed = all([
        passed_categories,
        passed_total,
        passed_dimensions,
        passed_color_mode,
        passed_corruption
    ])

    report: Dict[str, Any] = {
        "dataset_name": "NWPU-RESISC45",
        "dataset_directory": str(dataset_dir.resolve()),
        "summary": {
            "num_categories": num_categories,
            "expected_categories": EXPECTED_CATEGORIES,
            "total_images": total_images_found,
            "expected_total_images": EXPECTED_TOTAL_IMAGES,
            "corrupted_images_count": len(corrupted_images),
            "dimension_mismatches_count": len(dimension_mismatches),
            "color_mode_mismatches_count": len(color_mode_mismatches),
            "status": "PASSED" if overall_passed else "FAILED"
        },
        "distributions": {
            "dimensions": dict(dimension_distribution),
            "color_modes": dict(color_mode_distribution),
            "file_extensions": dict(extension_distribution)
        },
        "category_counts": category_image_counts,
        "corrupted_images": corrupted_images,
        "dimension_mismatches": dimension_mismatches[:50],
        "color_mode_mismatches": color_mode_mismatches[:50]
    }

    # Save report to JSON
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Report] Detailed report saved to: {report_path.resolve()}")

    # Print summary
    print("-" * 65)
    print("DATASET VERIFICATION SUMMARY:")
    print(f"  Categories Count:       {num_categories} / {EXPECTED_CATEGORIES} -> {'PASS' if passed_categories else 'FAIL'}")
    print(f"  Total Images Count:     {total_images_found} / {EXPECTED_TOTAL_IMAGES} -> {'PASS' if passed_total else 'FAIL'}")
    print(f"  Dimensions (256x256):   {dict(dimension_distribution)} -> {'PASS' if passed_dimensions else 'FAIL'}")
    print(f"  Color Mode (RGB):       {dict(color_mode_distribution)} -> {'PASS' if passed_color_mode else 'FAIL'}")
    print(f"  Corrupted/Unreadable:   {len(corrupted_images)} -> {'PASS' if passed_corruption else 'FAIL'}")
    print(f"  Overall Verification:   {'SUCCESS' if overall_passed else 'FAILURE'}")
    print("=" * 65)

    if not overall_passed:
        raise ValueError(f"Dataset verification failed. Check {report_path} for details.")

    return report


if __name__ == "__main__":
    verify_dataset()
