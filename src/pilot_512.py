"""
Larger and Fairer Pre-Training Pilot (512 Train / 128 Val Images, 8 Epochs, Sigma=25).

Executes:
1. Exact same 512 training images and 128 validation images for both CNN and U-Net.
2. Sigma = 25 Gaussian noise (dynamic on-the-fly generation).
3. Batch size 16, Adam optimizer (lr=0.001), MSE loss, 8 epochs.
4. Comprehensive metric tracking at every epoch: Train MSE, Val MSE, Val PSNR, Val SSIM.
5. Automated best checkpoint saving based on Validation MSE.
6. Generation of 4-panel training and validation progression curves.
7. Verification of test-set isolation and deterministic validation.
"""

import json
import math
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataloader import create_dataloader
from src.engine import train_one_epoch, evaluate_epoch, EarlyStopping
from src.losses import get_loss_function
from src.models.cnn_denoiser import CNNDenoiser
from src.models.unet import UNet


def plot_pilot_curves(cnn_history: list, unet_history: list, save_path: Path):
    """Plot 4-panel comparative curves for CNN vs U-Net across 8 epochs."""
    epochs = [h["epoch"] for h in cnn_history]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Training Loss (MSE)
    axes[0, 0].plot(epochs, [h["train_loss"] for h in cnn_history], "o-", color="#2980b9", label="CNN Denoiser (0.19M)", linewidth=2)
    axes[0, 0].plot(epochs, [h["train_loss"] for h in unet_history], "s--", color="#e67e22", label="U-Net (31M)", linewidth=2)
    axes[0, 0].set_title("Training Loss (MSE) Progression", weight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("MSE Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.6)

    # 2. Validation Loss (MSE)
    axes[0, 1].plot(epochs, [h["val_loss"] for h in cnn_history], "o-", color="#27ae60", label="CNN Denoiser (0.19M)", linewidth=2)
    axes[0, 1].plot(epochs, [h["val_loss"] for h in unet_history], "s--", color="#8e44ad", label="U-Net (31M)", linewidth=2)
    axes[0, 1].set_title("Validation Loss (MSE) Progression", weight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MSE Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.6)

    # 3. Validation PSNR (dB)
    axes[1, 0].plot(epochs, [h["val_psnr"] for h in cnn_history], "o-", color="#2980b9", label="CNN Denoiser (0.19M)", linewidth=2)
    axes[1, 0].plot(epochs, [h["val_psnr"] for h in unet_history], "s--", color="#e67e22", label="U-Net (31M)", linewidth=2)
    axes[1, 0].set_title("Validation PSNR (dB)", weight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("PSNR (dB)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.6)

    # 4. Validation SSIM
    axes[1, 1].plot(epochs, [h["val_ssim"] for h in cnn_history], "o-", color="#27ae60", label="CNN Denoiser (0.19M)", linewidth=2)
    axes[1, 1].plot(epochs, [h["val_ssim"] for h in unet_history], "s--", color="#8e44ad", label="U-Net (31M)", linewidth=2)
    axes[1, 1].set_title("Validation SSIM Index", weight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("SSIM [0, 1]")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Phase 7 Larger Pilot: CNN vs. U-Net Comparison (512 Train / 128 Val, Sigma=25)", fontsize=14, weight="bold", y=1.01)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved comparative training curves to: {save_path}")


def run_single_pilot(
    model_name: str,
    train_loader,
    val_loader,
    epochs: int = 8,
    learning_rate: float = 0.001,
    device: torch.device = torch.device("cpu"),
    checkpoint_dir: Path = Path("models")
) -> list:
    """Trains a single model for specified epochs and records metrics at each epoch."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = checkpoint_dir / f"pilot_512_{model_name}_sigma_25_best.pth"

    # Instantiate model
    if model_name == "cnn":
        model = CNNDenoiser(in_channels=3, out_channels=3, num_filters=64, num_layers=7, residual=True)
    elif model_name == "unet":
        # init_features=64 (standard capacity) or 32 for CPU
        init_f = 64 if device.type == "cuda" else 32
        model = UNet(in_channels=3, out_channels=3, init_features=init_f, bilinear=False, residual=True)
    else:
        raise ValueError(f"Unknown model {model_name}")

    model = model.to(device)
    criterion = get_loss_function("MSE")
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=8, min_delta=1e-5, mode="min", checkpoint_path=best_ckpt_path)

    print(f"\n--- Training {model_name.upper()} ({model.count_parameters():,} params) for {epochs} Epochs on {device} ---")
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_res = train_one_epoch(model, train_loader, criterion, optimizer, device, show_progress=False)
        va_res = evaluate_epoch(model, val_loader, criterion, device, show_progress=False)
        scheduler.step(va_res["loss"])
        cur_lr = optimizer.param_groups[0]["lr"]

        is_best = early_stopping.step(
            current_score=va_res["loss"],
            model=model,
            epoch=ep,
            extra_info={
                "model": model_name,
                "sigma": 25,
                "val_psnr": va_res["psnr"],
                "val_ssim": va_res["ssim"]
            }
        )

        ep_time = time.time() - t0
        saved_str = "[BEST SAVED]" if is_best else ""

        record = {
            "epoch": ep,
            "train_loss": round(tr_res["loss"], 6),
            "val_loss": round(va_res["loss"], 6),
            "val_psnr": round(va_res["psnr"], 2),
            "val_ssim": round(va_res["ssim"], 4),
            "lr": cur_lr,
            "time_sec": round(ep_time, 2)
        }
        history.append(record)

        print(f"  Epoch {ep:2d}/{epochs:2d} | Train MSE: {tr_res['loss']:.6f} | Val MSE: {va_res['loss']:.6f} | Val PSNR: {va_res['psnr']:5.2f} dB | Val SSIM: {va_res['ssim']:.4f} | {ep_time:4.1f}s {saved_str}")

    return history


def run_larger_pilot(
    train_samples: int = 512,
    val_samples: int = 128,
    epochs: int = 8,
    batch_size: int = 16,
    device_name: str = "auto"
):
    print("=" * 75)
    print("PHASE 7: LARGER & FAIRER TRAINING PILOT (512 TRAIN / 128 VAL, 8 EPOCHS)")
    print("=" * 75)

    manifest_path = project_root / "data" / "processed" / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if device_name == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print(f"Hardware Device: {device} ({'GPU Acceleration' if device.type == 'cuda' else 'CPU Mode'})")
    output_dir = project_root / "outputs" / "phase7"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # 1. Dataset Construction (Identical 512 Train and 128 Val for Both Models)
    # --------------------------------------------------------------------------
    print(f"\n[DATASET] Slicing exactly {train_samples} training images and {val_samples} validation images...")
    torch.manual_seed(42)
    np.random.seed(42)

    # Worker count: 2 on CUDA Linux, 0 on Windows
    workers = 2 if (device.type == "cuda" and sys.platform != "win32") else 0

    train_loader = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=25,
        batch_size=batch_size,
        shuffle=True,
        transform=True,
        dynamic_noise=True,
        max_samples=train_samples,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        seed=42,
        base_dir=project_root
    )

    val_loader = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=25,
        batch_size=batch_size,
        shuffle=False,
        transform=False,
        dynamic_noise=True,
        max_samples=val_samples,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        seed=42,
        base_dir=project_root
    )

    print(f"  - Train Batches: {len(train_loader)} ({len(train_loader.dataset)} samples)")
    print(f"  - Val Batches:   {len(val_loader)} ({len(val_loader.dataset)} samples)")
    assert len(train_loader.dataset) == train_samples, f"Train count mismatch: {len(train_loader.dataset)}"
    assert len(val_loader.dataset) == val_samples, f"Val count mismatch: {len(val_loader.dataset)}"

    # --------------------------------------------------------------------------
    # 2. Train CNN Denoiser
    # --------------------------------------------------------------------------
    torch.manual_seed(42)
    cnn_history = run_single_pilot(
        model_name="cnn",
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=0.001,
        device=device,
        checkpoint_dir=models_dir
    )

    # --------------------------------------------------------------------------
    # 3. Train U-Net Denoiser (Exact Same Data and Seed)
    # --------------------------------------------------------------------------
    torch.manual_seed(42)
    unet_history = run_single_pilot(
        model_name="unet",
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=0.001,
        device=device,
        checkpoint_dir=models_dir
    )

    # --------------------------------------------------------------------------
    # 4. Save History and Plot Comparative Curves
    # --------------------------------------------------------------------------
    history_out = output_dir / "pilot_512_history.json"
    curves_out = output_dir / "pilot_512_curves.png"

    all_history = {
        "cnn": cnn_history,
        "unet": unet_history,
        "config": {
            "sigma": 25,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": 0.001,
            "loss_function": "MSE",
            "seed": 42
        }
    }
    with open(history_out, "w", encoding="utf-8") as f:
        json.dump(all_history, f, indent=2)
    print(f"\n[Saved] History JSON saved to: {history_out}")

    plot_pilot_curves(cnn_history, unet_history, curves_out)

    return all_history


if __name__ == "__main__":
    run_larger_pilot()
