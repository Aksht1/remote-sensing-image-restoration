"""
Evaluation Metrics Computation Suite for Remote Sensing Image Denoising.

Computes the core quantitative restoration metrics required by the PRD:
- PSNR (Peak Signal-to-Noise Ratio, in dB)
- SSIM (Structural Similarity Index Measure)
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)
"""

from typing import Dict, Union
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute Mean Squared Error."""
    return torch.mean((pred - target) ** 2).item()


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute Mean Absolute Error."""
    return torch.mean(torch.abs(pred - target)).item()


def compute_psnr(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).

    Args:
        pred: Restored image (Tensor or NumPy array)
        target: Clean ground truth
        data_range: Maximum possible pixel value (1.0 for normalized tensors, 255 for uint8)
    """
    if isinstance(pred, torch.Tensor):
        mse = torch.mean((pred - target) ** 2).item()
    else:
        mse = float(np.mean((pred - target) ** 2))

    if mse <= 1e-10:
        return 100.0  # Perfect reconstruction cap
    return 10.0 * np.log10((data_range ** 2) / mse)


def compute_ssim(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0
) -> float:
    """
    Compute Structural Similarity Index (SSIM).

    Args:
        pred: Restored image
        target: Clean ground truth
        data_range: 1.0 for normalized, 255 for uint8
    """
    # Convert PyTorch tensors to NumPy arrays in (H, W, C) format
    if isinstance(pred, torch.Tensor):
        # [C, H, W] -> [H, W, C]
        p_np = pred.detach().cpu().numpy()
        t_np = target.detach().cpu().numpy()
        if p_np.ndim == 3 and p_np.shape[0] in {1, 3}:
            p_np = np.transpose(p_np, (1, 2, 0))
            t_np = np.transpose(t_np, (1, 2, 0))
    else:
        p_np = pred
        t_np = target

    p_np = np.clip(p_np, 0.0, data_range)
    t_np = np.clip(t_np, 0.0, data_range)

    # Calculate multichannel SSIM
    return float(skimage_ssim(
        t_np,
        p_np,
        channel_axis=2 if p_np.ndim == 3 and p_np.shape[2] == 3 else None,
        data_range=data_range
    ))


def evaluate_batch(
    pred_batch: torch.Tensor,
    target_batch: torch.Tensor
) -> Dict[str, float]:
    """
    Compute average metrics across a mini-batch of images:
    pred_batch:   [B, 3, H, W] in [0.0, 1.0]
    target_batch: [B, 3, H, W] in [0.0, 1.0]
    """
    pred_clamped = torch.clamp(pred_batch, 0.0, 1.0)
    target_clamped = torch.clamp(target_batch, 0.0, 1.0)

    b_size = pred_batch.size(0)
    psnr_vals = []
    ssim_vals = []

    for i in range(b_size):
        p_img = pred_clamped[i]
        t_img = target_clamped[i]
        psnr_vals.append(compute_psnr(p_img, t_img, data_range=1.0))
        ssim_vals.append(compute_ssim(p_img, t_img, data_range=1.0))

    mse_val = compute_mse(pred_clamped, target_clamped)
    mae_val = compute_mae(pred_clamped, target_clamped)

    return {
        "psnr": float(np.mean(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
        "mse": mse_val,
        "mae": mae_val
    }


def evaluate_model_on_dataset(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    show_progress: bool = True
) -> Dict[str, float]:
    """
    Evaluate trained model across an entire dataset (e.g. held-out test split).
    Returns average PSNR, SSIM, MSE, and MAE across all samples.
    """
    from tqdm import tqdm

    model.eval()
    psnr_all = []
    ssim_all = []
    mse_all = []
    mae_all = []

    iterator = tqdm(dataloader, desc="Evaluating Dataset", leave=False) if show_progress else dataloader

    with torch.no_grad():
        for batch in iterator:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            # Ensure model output is clamped during evaluation
            pred = model(noisy, clamp_output=True)
            metrics = evaluate_batch(pred, clean)
            psnr_all.append(metrics["psnr"])
            ssim_all.append(metrics["ssim"])
            mse_all.append(metrics["mse"])
            mae_all.append(metrics["mae"])

    return {
        "psnr": float(np.mean(psnr_all)),
        "ssim": float(np.mean(ssim_all)),
        "mse": float(np.mean(mse_all)),
        "mae": float(np.mean(mae_all))
    }
