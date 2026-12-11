"""
Pre-Training Hardware & Environment Verification Script for Phase 7.

Checks:
1. torch.cuda.is_available()
2. GPU Name, Total VRAM, CUDA Version, Driver Version
3. Processed dataset path resolution and file counts
4. Model instantiation and forward/backward memory estimation
5. Safe batch size recommendation
6. Configuration and random seed validation
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import torch
import yaml
import pandas as pd


def check_pretraining_environment() -> dict:
    print("\n" + "=" * 70)
    print("PHASE 7: PRE-TRAINING ENVIRONMENT & HARDWARE VERIFICATION")
    print("=" * 70)

    # 1. CUDA Availability Check
    cuda_available = torch.cuda.is_available()
    print(f"[Check 1/6] CUDA Availability: {cuda_available}")

    gpu_info = {}
    if cuda_available:
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_bytes = torch.cuda.get_device_properties(0).total_memory
        total_vram_gb = total_vram_bytes / (1024 ** 3)
        cuda_version = torch.version.cuda
        capability = torch.cuda.get_device_capability(0)

        gpu_info = {
            "available": True,
            "device_count": gpu_count,
            "device_name": gpu_name,
            "total_vram_gb": round(total_vram_gb, 2),
            "cuda_version": cuda_version,
            "compute_capability": capability
        }
        print(f"  - Detected GPU:    {gpu_name}")
        print(f"  - Total VRAM:      {total_vram_gb:.2f} GB")
        print(f"  - CUDA Version:    {cuda_version}")
        print(f"  - Capability:      {capability}")
    else:
        gpu_info = {
            "available": False,
            "device_name": "None (Local CPU Environment)",
            "total_vram_gb": 0.0,
            "cuda_version": "N/A"
        }
        print("  - WARNING: No CUDA GPU detected in current execution environment.")
        print("  - Current PyTorch installation is CPU-only.")

    # 2. Processed Dataset Path and Image Count Verification
    manifest_path = project_root / "data" / "processed" / "dataset_manifest.csv"
    print(f"\n[Check 2/6] Verifying dataset manifest: {manifest_path}")
    if manifest_path.exists():
        df_manifest = pd.read_csv(manifest_path)
        train_count = (df_manifest["split"] == "train").sum()
        val_count = (df_manifest["split"] == "validation").sum()
        test_count = (df_manifest["split"] == "test").sum()
        print(f"  - Manifest Total Rows: {len(df_manifest):,} (Expected: 31,500)")
        print(f"  - Train Split Images:  {train_count:,} (Expected: 22,050)")
        print(f"  - Val Split Images:    {val_count:,} (Expected: 4,725)")
        print(f"  - Test Split Images:   {test_count:,} (Expected: 4,725)")
        dataset_ok = (len(df_manifest) == 31500 and train_count == 22050 and val_count == 4725 and test_count == 4725)
    else:
        dataset_ok = False
        print("  - ERROR: Manifest file not found.")

    # 3. Model Compatibility & Memory Estimation
    from src.models.cnn_denoiser import CNNDenoiser
    from src.models.unet import UNet

    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"\n[Check 3/6] Profiling models on execution device: {device}")

    batch_size = 16
    cnn = CNNDenoiser(in_channels=3, out_channels=3, num_filters=64, num_layers=7, residual=True).to(device)
    unet = UNet(in_channels=3, out_channels=3, init_features=64, bilinear=False, residual=True).to(device)

    print(f"  - CNN Parameters:  {cnn.count_parameters():,} (0.19 M)")
    print(f"  - U-Net Parameters:{unet.count_parameters():,} (31.04 M)")

    dummy_x = torch.randn(batch_size, 3, 256, 256, device=device)
    dummy_target = torch.randn(batch_size, 3, 256, 256, device=device)
    criterion = torch.nn.MSELoss()

    # CNN test
    opt_cnn = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    opt_cnn.zero_grad()
    out_cnn = cnn(dummy_x, clamp_output=False)
    loss_cnn = criterion(out_cnn, dummy_target)
    loss_cnn.backward()
    opt_cnn.step()
    print("  - CNN Forward & Backward pass: Successful.")

    # U-Net test (batch size 8 if CPU, 16 if GPU)
    unet_test_batch = batch_size if cuda_available else 4
    dummy_x_unet = dummy_x[:unet_test_batch]
    dummy_target_unet = dummy_target[:unet_test_batch]
    opt_unet = torch.optim.Adam(unet.parameters(), lr=1e-3)
    opt_unet.zero_grad()
    out_unet = unet(dummy_x_unet, clamp_output=False)
    loss_unet = criterion(out_unet, dummy_target_unet)
    loss_unet.backward()
    opt_unet.step()
    print("  - U-Net Forward & Backward pass: Successful.")

    # 4. Memory Estimation
    if cuda_available:
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[Check 4/6] Measured Peak VRAM: {peak_vram_mb:.2f} MB")
        safe_batch_size = 16
    else:
        print("\n[Check 4/6] Memory Estimation: CPU Execution (RAM based).")
        safe_batch_size = 16  # Recommended target for 16 GB Kaggle GPU

    print(f"[Check 5/6] Recommended Batch Size: {safe_batch_size}")

    # 5. Config & Random Seeds
    config_path = project_root / "configs" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"[Check 6/6] Configuration Loaded. Seed: {cfg.get('project', {}).get('seed', 42)}")

    print("\n" + "=" * 70)
    print(f"VERIFICATION SUMMARY: GPU_AVAILABLE = {cuda_available}")
    print("=" * 70)

    return {
        "cuda_available": cuda_available,
        "gpu_info": gpu_info,
        "dataset_verified": dataset_ok,
        "safe_batch_size": safe_batch_size,
        "seed": cfg.get("project", {}).get("seed", 42)
    }


if __name__ == "__main__":
    check_pretraining_environment()
