"""
Main Training Pipeline for Remote Sensing Image Denoising.

Supports:
- Model Selection: CNN Denoiser ('cnn') or U-Net ('unet')
- Noise Level: Sigma 10, 25, 50, or 'all'/'mixed'
- Configurable Hyperparameters: Epochs, batch size, learning rate, weight decay
- Learning Rate Scheduling: ReduceLROnPlateau based on validation loss
- Early Stopping: Configurable patience with automated checkpointing
- Training Curves: Automated visualization of Loss, PSNR, and SSIM curves
- Pilot Mode: Rapid verification on small subsets for smoke-testing and benchmarking
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import yaml

from src.dataloader import create_dataloader
from src.engine import EarlyStopping, evaluate_epoch, train_one_epoch
from src.losses import get_loss_function
from src.models.cnn_denoiser import CNNDenoiser
from src.models.unet import UNet
from src.utils.reproducibility import get_rng_states, set_rng_states, seed_everything


def plot_training_curves(history: dict, save_path: Path):
    """Generate and save 3-panel training curves for Loss, PSNR, and SSIM."""
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]
    val_psnr = [entry["val_psnr"] for entry in history]
    val_ssim = [entry["val_ssim"] for entry in history]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Loss
    axes[0].plot(epochs, train_loss, label="Train Loss (MSE)", color="#2980b9", linewidth=2, marker="o")
    axes[0].plot(epochs, val_loss, label="Validation Loss (MSE)", color="#e74c3c", linewidth=2, marker="s")
    axes[0].set_title("Training & Validation Loss", weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Panel 2: PSNR
    axes[1].plot(epochs, val_psnr, label="Validation PSNR (dB)", color="#27ae60", linewidth=2, marker="^")
    axes[1].set_title("Validation PSNR", weight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    # Panel 3: SSIM
    axes[2].plot(epochs, val_ssim, label="Validation SSIM", color="#8e44ad", linewidth=2, marker="d")
    axes[2].set_title("Validation SSIM", weight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("SSIM Index [0, 1]")
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Model Optimization and Quality Metrics Progression", fontsize=14, weight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved training curves to: {save_path}")


def train_model(
    model_name: str = "cnn",
    sigma: int = 25,
    epochs: int = 40,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-5,
    patience: int = 7,
    device_name: str = "auto",
    pilot: bool = False,
    pilot_samples: int = 100,
    resume_checkpoint: Optional[str] = None,
    checkpoint_dir: Path = Path("models"),
    output_dir: Path = Path("outputs/phase6"),
    manifest_path: Path = Path("data/processed/dataset_manifest.csv"),
    num_workers: Optional[int] = None
) -> dict:
    checkpoint_dir = Path(checkpoint_dir)
    output_dir = Path(output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select Hardware Device
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print("\n" + "=" * 70)
    mode_tag = "PILOT TRAINING BENCHMARK" if pilot else "FULL MODEL TRAINING"
    print(f"{mode_tag}: {model_name.upper()} | Sigma: {sigma} | Device: {device}")
    print("=" * 70)

    # Build DataLoaders
    max_tr = pilot_samples if pilot else None
    max_va = max(int(pilot_samples * 0.25), 10) if pilot else None

    if num_workers is None:
        worker_count = 2 if (torch.cuda.is_available() and sys.platform != "win32") else 0
    else:
        worker_count = num_workers

    train_loader = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=sigma,
        batch_size=batch_size,
        shuffle=True,
        num_workers=worker_count,
        pin_memory=(device.type == "cuda"),
        transform=True,
        max_samples=max_tr,
        seed=42
    )

    val_loader = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=sigma,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
        pin_memory=(device.type == "cuda"),
        transform=False,
        max_samples=max_va,
        seed=42
    )

    print(f"[DataLoader] Train batches: {len(train_loader)} ({len(train_loader.dataset)} samples)")
    print(f"[DataLoader] Val batches:   {len(val_loader)} ({len(val_loader.dataset)} samples)")

    # Instantiate Model
    if model_name.lower() == "cnn":
        model = CNNDenoiser(in_channels=3, out_channels=3, num_filters=64, num_layers=7, residual=True)
    elif model_name.lower() == "unet":
        # init_features=64 for standard capacity; 32 for ultra-fast pilot
        init_f = 32 if pilot else 64
        model = UNet(in_channels=3, out_channels=3, init_features=init_f, bilinear=False, residual=True)
    else:
        raise ValueError(f"Unknown model architecture: {model_name}. Choose 'cnn' or 'unet'.")

    model = model.to(device)
    param_count = model.count_parameters()
    print(f"[Model] {model_name.upper()} instantiated with {param_count:,} parameters ({param_count/1e6:.2f} M).")

    # Objective, Optimizer, Scheduler, EarlyStopping
    criterion = get_loss_function("MSE")
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    ckpt_best_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_best.pth"
    ckpt_latest_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_latest.pth"
    best_ckpt_path = checkpoint_dir / ckpt_best_filename
    latest_ckpt_path = checkpoint_dir / ckpt_latest_filename
    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=0.0001,
        mode="min",
        checkpoint_path=best_ckpt_path,
        latest_checkpoint_path=latest_ckpt_path
    )

    # Determine checkpoint for resumption: resume from latest checkpoint, not best checkpoint
    target_resume: Optional[Path] = None
    if resume_checkpoint:
        if str(resume_checkpoint).lower() == "auto":
            if latest_ckpt_path.exists():
                target_resume = latest_ckpt_path
        elif Path(resume_checkpoint).exists():
            target_resume = Path(resume_checkpoint)
    elif latest_ckpt_path.exists():
        target_resume = latest_ckpt_path

    start_epoch = 1
    if target_resume and target_resume.exists():
        print(f"[Resume] Loading latest checkpoint from: {target_resume}...")
        ckpt = torch.load(target_resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print("  -> Restored optimizer_state_dict.")
        if "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            print("  -> Restored scheduler_state_dict.")
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
            print(f"  -> Last completed epoch: {ckpt['epoch']}. Resuming from epoch {start_epoch}.")
        if "best_score" in ckpt and ckpt["best_score"] is not None:
            early_stopping.best_score = ckpt["best_score"]
            early_stopping.best_epoch = ckpt.get("best_epoch", ckpt["epoch"])
            print(f"  -> Restored best_score: {early_stopping.best_score:.5f} (from epoch {early_stopping.best_epoch}).")
        if "early_stopping_counter" in ckpt:
            early_stopping.counter = ckpt["early_stopping_counter"]
            print(f"  -> Restored early_stopping_counter: {early_stopping.counter}/{early_stopping.patience}.")
        if "rng_states" in ckpt and ckpt["rng_states"] is not None:
            set_rng_states(ckpt["rng_states"], dataloader=train_loader)
            print("  -> Restored RNG states (Python, NumPy, PyTorch CPU/CUDA, and DataLoader generator).")
        print(f"[Resume] Checkpoint recovery successful. Starting at epoch {start_epoch}.")

    hist_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_history.json"
    hist_path = output_dir / hist_filename
    history = []
    if target_resume and hist_path.exists():
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                prev_hist = json.load(f)
                history = [h for h in prev_hist if h.get("epoch", 0) < start_epoch]
            print(f"[Resume] Loaded {len(history)} previous epoch history records.")
        except Exception as e:
            print(f"[Resume] Warning: failed loading previous history: {e}")

    if start_epoch > epochs:
        print(f"[Resume] Model has already completed all {epochs} epochs. Training complete.")
        return {
            "model_name": model_name,
            "history": history,
            "best_checkpoint": str(best_ckpt_path),
            "latest_checkpoint": str(latest_ckpt_path),
            "total_time": 0.0,
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "final_val_psnr": history[-1]["val_psnr"] if history else None,
            "final_val_ssim": history[-1]["val_ssim"] if history else None
        }

    total_start_time = time.time()

    print(f"\n[Training] Commencing training from epoch {start_epoch} to {epochs}...")
    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.time()

        # Training Phase
        train_res = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            show_progress=True
        )

        # Validation Phase
        val_res = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            show_progress=False
        )

        # Step Scheduler
        scheduler.step(val_res["loss"])
        cur_lr = optimizer.param_groups[0]["lr"]

        # Check Early Stopping & Save Best Model (with complete RNG state snapshot)
        rng_states = get_rng_states(dataloader=train_loader)
        is_best = early_stopping.step(
            current_score=val_res["loss"],
            model=model,
            epoch=epoch,
            extra_info={
                "model_name": model_name,
                "sigma": sigma,
                "val_psnr": val_res["psnr"],
                "val_ssim": val_res["ssim"],
                "val_mse": val_res["mse"],
                "val_mae": val_res["mae"],
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_states": rng_states,
                "seed": 42,
                "config": {
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "model_name": model_name,
                    "sigma": sigma,
                    "weight_decay": weight_decay
                }
            }
        )

        ep_duration = time.time() - ep_start
        saved_tag = "[BEST SAVED]" if is_best else ""

        print(
            f"Epoch {epoch:2d}/{epochs:2d} ({ep_duration:4.1f}s) | "
            f"Train Loss: {train_res['loss']:.5f} | "
            f"Val Loss: {val_res['loss']:.5f} | "
            f"Val PSNR: {val_res['psnr']:5.2f} dB | "
            f"Val SSIM: {val_res['ssim']:.4f} | "
            f"LR: {cur_lr:.6f} {saved_tag}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_res["loss"],
            "val_loss": val_res["loss"],
            "val_psnr": val_res["psnr"],
            "val_ssim": val_res["ssim"],
            "val_mse": val_res["mse"],
            "val_mae": val_res["mae"],
            "lr": cur_lr,
            "epoch_duration": ep_duration
        })

        if early_stopping.early_stop:
            print(f"\n[EarlyStopping] Triggered at epoch {epoch}. Best score at epoch {early_stopping.best_epoch}.")
            break

    total_time = time.time() - total_start_time
    print(f"\n[Training Complete] Finished in {total_time:.1f}s. Best checkpoint saved to: {best_ckpt_path}")

    # Save History JSON
    hist_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_history.json"
    hist_path = output_dir / hist_filename
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[History] Metrics history saved to: {hist_path}")

    # Save Training Curves
    curves_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_curves.png"
    curves_path = output_dir / curves_filename
    plot_training_curves(history, curves_path)

    # Save Experiment Configuration and Summary JSON
    config_filename = f"{'pilot_' if pilot else ''}{model_name}_sigma_{sigma}_config.json"
    config_path = output_dir / config_filename
    best_h = next((h for h in history if h["epoch"] == early_stopping.best_epoch), history[-1] if history else {})
    config_payload = {
        "model_name": model_name,
        "sigma": sigma,
        "epochs_planned": epochs,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "best_epoch": early_stopping.best_epoch,
        "best_val_loss": early_stopping.best_score,
        "best_val_psnr": best_h.get("val_psnr"),
        "best_val_ssim": best_h.get("val_ssim"),
        "best_val_mae": best_h.get("val_mae"),
        "early_stopping_triggered": early_stopping.early_stop,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "device": str(device),
        "seed": 42,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "total_time_seconds": total_time,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "history_path": str(hist_path),
        "curves_path": str(curves_path)
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    print(f"[Config] Experiment configuration saved to: {config_path}")

    return {
        "model_name": model_name,
        "sigma": sigma,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "best_epoch": early_stopping.best_epoch,
        "best_val_loss": early_stopping.best_score,
        "best_val_psnr": best_h.get("val_psnr"),
        "best_val_ssim": best_h.get("val_ssim"),
        "best_val_mae": best_h.get("val_mae"),
        "final_lr": cur_lr,
        "early_stopping_triggered": early_stopping.early_stop,
        "history": history,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "config_path": str(config_path),
        "curves_path": str(curves_path),
        "total_time": total_time,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "final_val_psnr": history[-1]["val_psnr"] if history else None,
        "final_val_ssim": history[-1]["val_ssim"] if history else None
    }


def main():
    parser = argparse.ArgumentParser(description="NWPU-RESISC45 Denoising Model Training Pipeline")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "unet"], help="Model architecture")
    parser.add_argument("--sigma", type=int, default=25, choices=[10, 25, 50], help="Noise standard deviation")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu, cuda, or auto)")
    parser.add_argument("--pilot", action="store_true", help="Run pilot training on small subset")
    parser.add_argument("--pilot-samples", type=int, default=100, help="Number of samples for pilot training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--checkpoint-dir", type=str, default="models", help="Checkpoint output folder")
    parser.add_argument("--output-dir", type=str, default="outputs/phase6", help="Outputs directory")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker processes count")
    args = parser.parse_args()

    train_model(
        model_name=args.model,
        sigma=args.sigma,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device_name=args.device,
        pilot=args.pilot,
        pilot_samples=args.pilot_samples,
        resume_checkpoint=args.resume,
        checkpoint_dir=Path(args.checkpoint_dir),
        output_dir=Path(args.output_dir),
        num_workers=args.num_workers
    )


if __name__ == "__main__":
    main()
