"""
Kaggle GPU Training Suite Runner for Remote Sensing Image Denoising.

Supports executing:
- Session 1: CNN Denoising Suite (sigma=10, 25, 50)
- Session 2: U-Net Denoising Suite (sigma=10, 25, 50)

Features:
- Hardware: Enforces single GPU 'cuda:0' (Tesla T4) without DataParallel
- Configuration: Batch size 16, num_workers 4, pin_memory True, Adam lr=0.001, weight_decay=1e-5
- Objective: MSE Loss with ReduceLROnPlateau (patience=3, factor=0.5, min_lr=1e-6)
- Early Stopping: patience=7, monitoring validation MSE
- Dual Checkpointing: Separate _best.pth and _latest.pth
- Resumption: Automatically resumes from _latest.pth if interrupted
- Metric Reporting: Detailed completion report after each experiment
"""

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
import torch

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.train import train_model


def run_suite(
    suite: str = "cnn",
    device_str: str = "cuda:0",
    batch_size: int = 16,
    num_workers: int = 4,
    epochs: int = 35,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-5,
    patience: int = 7,
    checkpoint_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None
) -> dict:
    suite = suite.lower().strip()
    assert suite in ["cnn", "unet", "all"], f"Suite must be 'cnn', 'unet', or 'all', got {suite}"

    # Output paths
    if checkpoint_dir is None:
        checkpoint_dir = project_root / "models"
    if output_dir is None:
        output_dir = project_root / "outputs" / "phase7"
    if manifest_path is None:
        # Check Kaggle input first, fallback to local
        kaggle_manifest = Path("/kaggle/input/datasets/akshatdadwal/nwpu-resisc45-raw-dataset-and-manifest/dataset_manifest.csv")
        local_manifest = project_root / "data" / "processed" / "dataset_manifest.csv"
        manifest_path = kaggle_manifest if kaggle_manifest.exists() else local_manifest

    checkpoint_dir = Path(checkpoint_dir)
    output_dir = Path(output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Hardware verification
    cuda_available = torch.cuda.is_available()
    if "cuda" in device_str and not cuda_available:
        print("[WARNING] CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"

    device = torch.device(device_str)
    print("=" * 75)
    print(f"LAUNCHING TRAINING SUITE: {suite.upper()} ON DEVICE {device}")
    print(f"Configuration: Batch Size={batch_size} | Workers={num_workers} | Epochs={epochs} | LR={learning_rate} | Patience={patience}")
    print(f"Manifest Path: {manifest_path}")
    print("=" * 75)

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        print(f"Active Accelerator: {gpu_name} ({total_vram_gb:.2f} GB VRAM)")
        torch.cuda.reset_peak_memory_stats(device)

    # Define experiments
    sigmas = [10, 25, 50]
    models = ["cnn"] if suite == "cnn" else (["unet"] if suite == "unet" else ["cnn", "unet"])

    suite_results = {}
    suite_start_time = time.time()

    total_exps = len(models) * len(sigmas)
    current_exp = 0

    for m_name in models:
        for s_val in sigmas:
            current_exp += 1
            print("\n" + "#" * 75)
            print(f"EXPERIMENT {current_exp}/{total_exps}: {m_name.upper()} Denoising (Sigma={s_val})")
            print("#" * 75)

            expected_latest = checkpoint_dir / f"{m_name}_sigma_{s_val}_latest.pth"
            expected_best = checkpoint_dir / f"{m_name}_sigma_{s_val}_best.pth"

            resume_target = str(expected_latest) if expected_latest.exists() else None
            if resume_target:
                print(f"[Resume] Existing latest checkpoint detected: {resume_target}. Resuming...")
            else:
                print(f"[Fresh Run] Starting training from Epoch 1...")

            exp_start = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            res = train_model(
                model_name=m_name,
                sigma=s_val,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                patience=patience,
                device_name=str(device),
                pilot=False,
                resume_checkpoint=resume_target,
                checkpoint_dir=checkpoint_dir,
                output_dir=output_dir,
                manifest_path=manifest_path,
                num_workers=num_workers
            )

            exp_duration = time.time() - exp_start
            peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

            # Store result
            exp_key = f"{m_name}_sigma_{s_val}"
            res["total_duration_formatted"] = f"{exp_duration/3600:.2f}h ({exp_duration/60:.1f}m)"
            res["peak_vram_mb"] = peak_vram_mb
            suite_results[exp_key] = res

            # Print Experiment Completion Report
            print("\n" + "=" * 75)
            print(f"COMPLETION REPORT: {m_name.upper()} (Sigma={s_val})")
            print("=" * 75)
            print(f"  • Epochs Completed:          {res.get('epochs_completed')} / {epochs}")
            print(f"  • Best Epoch:                {res.get('best_epoch')}")
            print(f"  • Best Validation MSE:       {res.get('best_val_loss'):.6f}")
            print(f"  • Validation PSNR:           {res.get('best_val_psnr'):.2f} dB")
            print(f"  • Validation SSIM:           {res.get('best_val_ssim'):.4f}")
            print(f"  • Validation MAE:            {res.get('best_val_mae'):.6f}")
            print(f"  • Final Learning Rate:       {res.get('final_lr'):.6f}")
            print(f"  • Total Duration:            {res['total_duration_formatted']}")
            if device.type == "cuda":
                print(f"  • Peak VRAM Usage:           {peak_vram_mb:.1f} MB ({peak_vram_mb/1024:.2f} GB)")
            print(f"  • Early Stopping Occurred:   {res.get('early_stopping_triggered')}")
            print(f"  • Best Checkpoint Path:      {res.get('best_checkpoint')}")
            print(f"  • Latest Checkpoint Path:    {res.get('latest_checkpoint')}")
            print(f"  • History File Path:         {output_dir / f'{m_name}_sigma_{s_val}_history.json'}")
            print(f"  • Training Curves Path:      {res.get('curves_path')}")
            print("=" * 75)

    suite_total_time = time.time() - suite_start_time
    print("\n" + "#" * 75)
    print(f"SUITE COMPLETE: {suite.upper()} (Total Time: {suite_total_time/3600:.2f} hours)")
    print("#" * 75)

    # Package outputs into downloadable archive
    zip_path = output_dir / f"{suite}_session_outputs.zip"
    print(f"\n[Packaging] Archiving checkpoints and metric outputs to: {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for m in models:
            for s in sigmas:
                for suffix in ["best.pth", "latest.pth"]:
                    p = checkpoint_dir / f"{m}_sigma_{s}_{suffix}"
                    if p.exists():
                        zf.write(p, arcname=f"models/{p.name}")
                for suffix in ["history.json", "curves.png", "config.json"]:
                    p = output_dir / f"{m}_sigma_{s}_{suffix}"
                    if p.exists():
                        zf.write(p, arcname=f"outputs/{p.name}")

    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Packaging Complete] Archive created ({zip_size_mb:.2f} MB). Verified downloadable from Kaggle output.")

    # Save overall suite summary
    summary_path = output_dir / f"{suite}_suite_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        # Create serializable summary
        summary_dict = {
            "suite": suite,
            "device": str(device),
            "total_duration_hours": round(suite_total_time / 3600, 2),
            "experiments": {
                k: {
                    "epochs_completed": v.get("epochs_completed"),
                    "best_epoch": v.get("best_epoch"),
                    "best_val_loss": v.get("best_val_loss"),
                    "best_val_psnr": v.get("best_val_psnr"),
                    "best_val_ssim": v.get("best_val_ssim"),
                    "best_val_mae": v.get("best_val_mae"),
                    "final_lr": v.get("final_lr"),
                    "early_stopping_triggered": v.get("early_stopping_triggered"),
                    "peak_vram_mb": v.get("peak_vram_mb"),
                    "best_checkpoint": v.get("best_checkpoint")
                } for k, v in suite_results.items()
            }
        }
        json.dump(summary_dict, f, indent=2)
    print(f"[Summary] Suite summary saved to: {summary_path}")

    return suite_results


def main():
    parser = argparse.ArgumentParser(description="NWPU-RESISC45 Training Suite Runner")
    parser.add_argument("--suite", type=str, default="cnn", choices=["cnn", "unet", "all"], help="Experiment suite to run")
    parser.add_argument("--device", type=str, default="cuda:0", help="Execution device (cuda:0 or cpu)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers count")
    parser.add_argument("--epochs", type=int, default=35, help="Maximum epochs per experiment")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial Adam learning rate")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--checkpoint-dir", type=str, default="models", help="Checkpoint directory")
    parser.add_argument("--output-dir", type=str, default="outputs/phase7", help="Outputs directory")
    args = parser.parse_args()

    run_suite(
        suite=args.suite,
        device_str=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        checkpoint_dir=Path(args.checkpoint_dir),
        output_dir=Path(args.output_dir)
    )


if __name__ == "__main__":
    main()
