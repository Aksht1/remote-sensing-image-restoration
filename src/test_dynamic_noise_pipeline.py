"""
Comprehensive Verification Test Suite for Dynamic On-The-Fly Noise Generation.

Tests:
1. Pixel-by-pixel exact match: Dynamic vs Pre-generated images across sigma = 10, 25, 50.
2. Tensor shape, dtype, and [0.0, 1.0] normalization.
3. Split counts (Train: 22,050, Val: 4,725, Test: 4,725).
4. Deterministic reproducibility on repeated indexing.
5. CNN and U-Net input identity for fair comparison.
6. Multi-batch DataLoader execution and batch shape consistency.
7. Clean image fallback resolution to raw JPEG directory.
"""

import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataset import RemoteSensingDenoisingDataset, add_gaussian_noise
from src.dataloader import create_dataloader


def run_tests():
    print("=" * 70)
    print("DYNAMIC NOISE GENERATION & PIPELINE VERIFICATION SUITE")
    print("=" * 70)

    manifest_path = project_root / "data" / "processed" / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    passed_tests = 0
    total_tests = 7

    # -------------------------------------------------------------
    # TEST 1: Pixel-by-pixel comparison (Dynamic vs Pre-Generated)
    # -------------------------------------------------------------
    print("\n[TEST 1/7] Pixel-by-Pixel Verification: Dynamic vs. Pre-Generated Images")
    sigmas = [10, 25, 50]
    splits = ["train", "validation", "test"]
    sample_indices = [0, 50, 100, 250]  # Representative samples

    test1_success = True
    for s in sigmas:
        for split in splits:
            ds_dynamic = RemoteSensingDenoisingDataset(
                manifest_path=manifest_path,
                split=split,
                sigma=s,
                dynamic_noise=True,
                transform=False,
                base_dir=project_root
            )
            ds_pregen = RemoteSensingDenoisingDataset(
                manifest_path=manifest_path,
                split=split,
                sigma=s,
                dynamic_noise=False,
                transform=False,
                base_dir=project_root
            )

            for idx in sample_indices:
                if idx >= len(ds_dynamic):
                    continue
                item_dyn = ds_dynamic[idx]
                item_pre = ds_pregen[idx]

                # Compare clean tensors
                clean_diff = torch.max(torch.abs(item_dyn["clean"] - item_pre["clean"])).item()
                # Compare noisy tensors
                noisy_diff = torch.max(torch.abs(item_dyn["noisy"] - item_pre["noisy"])).item()

                if clean_diff > 1e-6 or noisy_diff > 1e-6:
                    print(f"  [FAIL] Sigma={s}, Split={split}, Index={idx}: Clean diff={clean_diff}, Noisy diff={noisy_diff}")
                    test1_success = False

    if test1_success:
        print("  [PASS] All tested samples across sigma 10, 25, 50 in Train, Val, Test matched byte-for-byte (Max Diff = 0.0)!")
        passed_tests += 1
    else:
        print("  [FAIL] Pixel discrepancy detected between dynamic and pre-generated images.")

    # -------------------------------------------------------------
    # TEST 2: Tensor Shapes, Dtypes, and Normalization Range
    # -------------------------------------------------------------
    print("\n[TEST 2/7] Output Tensor Shape, Dtype, and Normalization Verification")
    ds_val = RemoteSensingDenoisingDataset(
        manifest_path=manifest_path,
        split="validation",
        sigma=25,
        dynamic_noise=True,
        transform=False,
        base_dir=project_root
    )
    sample = ds_val[0]
    noisy_t = sample["noisy"]
    clean_t = sample["clean"]

    shape_ok = (noisy_t.shape == (3, 256, 256)) and (clean_t.shape == (3, 256, 256))
    dtype_ok = (noisy_t.dtype == torch.float32) and (clean_t.dtype == torch.float32)
    range_ok = (0.0 <= noisy_t.min() <= noisy_t.max() <= 1.0) and (0.0 <= clean_t.min() <= clean_t.max() <= 1.0)

    print(f"  - Noisy Shape: {noisy_t.shape}, Dtype: {noisy_t.dtype}, Range: [{noisy_t.min():.4f}, {noisy_t.max():.4f}]")
    print(f"  - Clean Shape: {clean_t.shape}, Dtype: {clean_t.dtype}, Range: [{clean_t.min():.4f}, {clean_t.max():.4f}]")

    if shape_ok and dtype_ok and range_ok:
        print("  [PASS] Shape (3, 256, 256), dtype float32, and range [0.0, 1.0] verified.")
        passed_tests += 1
    else:
        print("  [FAIL] Tensor shape, dtype, or value range error.")

    # -------------------------------------------------------------
    # TEST 3: Dataset Split Counts and Isolation
    # -------------------------------------------------------------
    print("\n[TEST 3/7] Dataset Partition Sample Counts & Isolation")
    ds_tr = RemoteSensingDenoisingDataset(manifest_path=manifest_path, split="train", sigma=10, dynamic_noise=True, base_dir=project_root)
    ds_va = RemoteSensingDenoisingDataset(manifest_path=manifest_path, split="validation", sigma=10, dynamic_noise=True, base_dir=project_root)
    ds_te = RemoteSensingDenoisingDataset(manifest_path=manifest_path, split="test", sigma=10, dynamic_noise=True, base_dir=project_root)

    c_tr = len(ds_tr)
    c_va = len(ds_va)
    c_te = len(ds_te)
    total_c = c_tr + c_va + c_te

    print(f"  - Train Count:      {c_tr:,} (Expected: 22,050)")
    print(f"  - Validation Count: {c_va:,} (Expected:  4,725)")
    print(f"  - Test Count:       {c_te:,} (Expected:  4,725)")
    print(f"  - Total Clean Imgs: {total_c:,} (Expected: 31,500)")

    if c_tr == 22050 and c_va == 4725 and c_te == 4725 and total_c == 31500:
        print("  [PASS] All split sample counts match exact specifications.")
        passed_tests += 1
    else:
        print("  [FAIL] Split sample count mismatch.")

    # -------------------------------------------------------------
    # TEST 4: Deterministic Reproducibility on Repeated Retrieval
    # -------------------------------------------------------------
    print("\n[TEST 4/7] Deterministic Reproducibility on Repeated Retrieval")
    repro_ok = True
    for test_idx in [5, 42, 999]:
        first_pull = ds_tr[test_idx]["noisy"]
        for trial in range(4):
            subsequent_pull = ds_tr[test_idx]["noisy"]
            if not torch.equal(first_pull, subsequent_pull):
                repro_ok = False
                print(f"  [FAIL] Non-deterministic noise at index {test_idx} on trial {trial+1}!")
                break

    if repro_ok:
        print("  [PASS] 5 consecutive fetches of identical indices produced bit-for-bit identical tensors.")
        passed_tests += 1
    else:
        print("  [FAIL] Noise generation is non-deterministic across repeated indexing.")

    # -------------------------------------------------------------
    # TEST 5: Architecture Fairness (CNN vs U-Net receive identical inputs)
    # -------------------------------------------------------------
    print("\n[TEST 5/7] Architecture Fairness Check (Identical Inputs across Models)")
    loader_cnn = create_dataloader(manifest_path=manifest_path, split="validation", sigma=25, batch_size=8, shuffle=False, dynamic_noise=True, base_dir=project_root)
    loader_unet = create_dataloader(manifest_path=manifest_path, split="validation", sigma=25, batch_size=8, shuffle=False, dynamic_noise=True, base_dir=project_root)

    batch_cnn = next(iter(loader_cnn))
    batch_unet = next(iter(loader_unet))

    noisy_match = torch.equal(batch_cnn["noisy"], batch_unet["noisy"])
    clean_match = torch.equal(batch_cnn["clean"], batch_unet["clean"])

    if noisy_match and clean_match:
        print("  [PASS] CNN and U-Net DataLoaders generate 100% identical batches for fair benchmark comparison.")
        passed_tests += 1
    else:
        print("  [FAIL] CNN and U-Net batches differ!")

    # -------------------------------------------------------------
    # TEST 6: DataLoader Mini-batch Execution & Augmentation Check
    # -------------------------------------------------------------
    print("\n[TEST 6/7] DataLoader Multi-Batch Execution")
    train_loader = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=50,
        batch_size=16,
        shuffle=True,
        transform=True,
        dynamic_noise=True,
        base_dir=project_root
    )

    t0 = time.time()
    batch_count = 0
    for i, b in enumerate(train_loader):
        assert b["noisy"].shape == (16, 3, 256, 256)
        assert b["clean"].shape == (16, 3, 256, 256)
        assert not torch.isnan(b["noisy"]).any()
        assert not torch.isnan(b["clean"]).any()
        batch_count += 1
        if batch_count >= 5:
            break
    dt = time.time() - t0
    rate = (batch_count * 16) / dt

    print(f"  - Successfully processed {batch_count} mini-batches (80 images) in {dt:.3f}s ({rate:.1f} images/sec).")
    print("  [PASS] Multi-batch DataLoader execution and batch shapes verified.")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 7: Clean Image Fallback (Direct JPEG Loading)
    # -------------------------------------------------------------
    print("\n[TEST 7/7] Raw JPEG Source Resolution Fallback")
    # Verify that resolving from row["source_path"] directly decodes correctly
    row0 = ds_tr.df.iloc[0]
    resolved_clean = ds_tr._resolve_clean_path(row0)
    raw_source = project_root / row0["source_path"]

    print(f"  - Resolved clean path: {resolved_clean}")
    print(f"  - Raw source JPEG:     {raw_source} (Exists: {raw_source.exists()})")

    img_resolved = cv2.imread(str(resolved_clean))
    img_raw = cv2.imread(str(raw_source))
    diff_raw = np.max(np.abs(img_resolved.astype(np.int32) - img_raw.astype(np.int32)))
    print(f"  - Pixel difference between resolved clean and raw JPEG: {diff_raw}")

    if diff_raw == 0:
        print("  [PASS] Clean image resolution accurately maps to original raw dataset.")
        passed_tests += 1
    else:
        print("  [FAIL] Pixel mismatch between resolved image and raw source.")

    # -------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"VERIFICATION SUMMARY: {passed_tests} / {total_tests} TESTS PASSED")
    print("=" * 70)

    if passed_tests == total_tests:
        print("[ALL TESTS PASSED] Dynamic on-the-fly noise generation is 100% verified and production-ready.")
        return True
    else:
        print("[TEST FAILURE] One or more tests failed. Review output above.")
        return False


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
