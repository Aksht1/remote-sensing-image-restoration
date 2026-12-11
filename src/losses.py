"""
Loss Functions for Remote Sensing Image Denoising.

Provides loss functions for training restoration models:
- MSELoss: Mean Squared Error (default per PRD)
- L1Loss: Mean Absolute Error (sharper edge penalty)
- CombinedLoss: Weighted linear combination of MSE and L1
"""

import torch
import torch.nn as nn


class MSELoss(nn.Module):
    """Mean Squared Error Loss (L2)."""

    def __init__(self):
        super().__init__()
        self.criterion = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(pred, target)


class L1Loss(nn.Module):
    """Mean Absolute Error Loss (L1)."""

    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(pred, target)


class CombinedLoss(nn.Module):
    """
    Weighted combination of MSE (L2) and L1 losses:
    loss = alpha * MSE + (1 - alpha) * L1
    """

    def __init__(self, alpha: float = 0.8):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.mse(pred, target) + (1.0 - self.alpha) * self.l1(pred, target)


def get_loss_function(name: str = "MSE", **kwargs) -> nn.Module:
    """
    Factory function to instantiate loss functions.

    Args:
        name: 'MSE', 'L1', or 'Combined'
    """
    name_clean = name.upper().strip()
    if name_clean == "MSE":
        return MSELoss()
    elif name_clean in {"L1", "MAE"}:
        return L1Loss()
    elif name_clean == "COMBINED":
        alpha = kwargs.get("alpha", 0.8)
        return CombinedLoss(alpha=alpha)
    else:
        raise ValueError(f"Unknown loss function '{name}'. Supported: MSE, L1, Combined.")
