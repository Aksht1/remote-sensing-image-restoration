"""
Training & Evaluation Engine for Remote Sensing Image Denoising.

Provides modular execution routines:
- train_one_epoch: Runs single training iteration with progress tracking
- evaluate_epoch: Runs evaluation loop calculating Loss, PSNR, SSIM, MSE, MAE
- EarlyStopping: Monitored validation metric tracker with checkpoint saving
"""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluate import evaluate_batch


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_grad_norm: Optional[float] = 1.0,
    show_progress: bool = True
) -> Dict[str, float]:
    """
    Train model for one epoch over the dataset.

    Returns:
        Dictionary containing average training loss and execution time.
    """
    model.train()
    running_loss = 0.0
    total_samples = 0
    start_time = time.time()

    iterator = tqdm(dataloader, desc="Training Batch", leave=False) if show_progress else dataloader

    for batch in iterator:
        noisy = batch["noisy"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        batch_size = noisy.size(0)

        optimizer.zero_grad()
        # Output unclipped during training for optimal unconstrained gradient flow
        pred = model(noisy, clamp_output=False)
        loss = criterion(pred, clean)

        loss.backward()

        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)

        optimizer.step()

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"loss": f"{loss.item():.5f}"})

    elapsed = time.time() - start_time
    epoch_loss = running_loss / max(total_samples, 1)

    return {
        "loss": epoch_loss,
        "elapsed_seconds": elapsed,
        "samples_per_second": total_samples / max(elapsed, 1e-5)
    }


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    show_progress: bool = False
) -> Dict[str, float]:
    """
    Evaluate model over validation or test dataset.
    Calculates Loss, PSNR, SSIM, MSE, and MAE.
    """
    model.eval()
    running_loss = 0.0
    total_samples = 0
    psnr_list = []
    ssim_list = []
    mse_list = []
    mae_list = []

    start_time = time.time()
    iterator = tqdm(dataloader, desc="Evaluating", leave=False) if show_progress else dataloader

    with torch.no_grad():
        for batch in iterator:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            batch_size = noisy.size(0)

            # Output strictly clamped to [0.0, 1.0] for evaluation
            pred = model(noisy, clamp_output=True)
            loss = criterion(pred, clean)

            running_loss += loss.item() * batch_size
            total_samples += batch_size

            # Evaluate batch metrics
            metrics = evaluate_batch(pred, clean)
            psnr_list.append(metrics["psnr"])
            ssim_list.append(metrics["ssim"])
            mse_list.append(metrics["mse"])
            mae_list.append(metrics["mae"])

    elapsed = time.time() - start_time
    avg_loss = running_loss / max(total_samples, 1)

    return {
        "loss": avg_loss,
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
        "mse": float(np.mean(mse_list)),
        "mae": float(np.mean(mae_list)),
        "elapsed_seconds": elapsed
    }


class EarlyStopping:
    """
    Monitors a metric and terminates training when no improvement is observed
    over a set patience threshold. Handles both best and latest checkpoint serialization.
    """

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 0.0001,
        mode: str = "min",
        checkpoint_path: Union[str, Path] = "models/checkpoint_best.pth",
        latest_checkpoint_path: Optional[Union[str, Path]] = None
    ):
        """
        Args:
            patience: Number of epochs to wait after last improvement
            min_delta: Minimum change in monitored metric to qualify as improvement
            mode: 'min' for loss, 'max' for PSNR/SSIM
            checkpoint_path: Destination path for saving best model weights
            latest_checkpoint_path: Destination path for saving latest epoch weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode.lower().strip()
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.latest_checkpoint_path = Path(latest_checkpoint_path) if latest_checkpoint_path else None
        if self.latest_checkpoint_path:
            self.latest_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.best_epoch = 0

    def step(self, current_score: float, model: nn.Module, epoch: int, extra_info: Optional[dict] = None) -> bool:
        """
        Evaluates current score.
        Saves best checkpoint ONLY if validation score improves.
        Saves latest checkpoint after every completed epoch if latest_checkpoint_path is set.

        Returns:
            True if a new best checkpoint was saved, False otherwise.
        """
        if self.mode == "min":
            is_better = (self.best_score is None) or (current_score < self.best_score - self.min_delta)
        else:
            is_better = (self.best_score is None) or (current_score > self.best_score + self.min_delta)

        if is_better:
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            # Save best checkpoint
            self.save_checkpoint(
                model=model,
                epoch=epoch,
                score=current_score,
                extra_info=extra_info,
                path=self.checkpoint_path,
                is_best=True
            )
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        # Save latest checkpoint after every completed epoch
        if self.latest_checkpoint_path:
            self.save_checkpoint(
                model=model,
                epoch=epoch,
                score=current_score,
                extra_info=extra_info,
                path=self.latest_checkpoint_path,
                is_best=is_better
            )

        return is_better

    def save_checkpoint(
        self,
        model: nn.Module,
        epoch: int,
        score: float,
        extra_info: Optional[dict] = None,
        path: Optional[Path] = None,
        is_best: bool = True
    ):
        """Save model state dictionary, optimizer, scheduler, early-stopping state, and metadata."""
        dest_path = Path(path) if path is not None else self.checkpoint_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "current_score": score,
            "early_stopping_counter": self.counter,
            "early_stopping_patience": self.patience,
            "is_best": is_best,
            "model_state_dict": model.state_dict(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        if extra_info:
            checkpoint.update(extra_info)
        torch.save(checkpoint, dest_path)
