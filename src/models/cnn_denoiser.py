"""
CNN Baseline Architecture for Remote Sensing Image Denoising.

A modular convolutional neural network designed for satellite image restoration.
Features:
- Input:  [B, 3, 256, 256] RGB image normalized to [0.0, 1.0]
- Output: [B, 3, 256, 256] Restored clean RGB image normalized to [0.0, 1.0]
- Feature Extraction: Initial 3x3 convolution mapping 3 color channels to 64 feature maps
- Non-linear Processing: Stack of 3x3 Conv2d + BatchNorm2d + ReLU blocks preserving spatial size
- Reconstruction: Final 3x3 convolution projecting feature maps back to 3 RGB channels
- Global Residual Connection: Predicts noise residual R(y), recovering clean image x = clamp(y - R(y), 0, 1)
"""

from typing import Optional
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Standard intermediate convolutional block: Conv2d -> BatchNorm2d -> ReLU.
    Padding of 1 with 3x3 kernel strictly preserves spatial resolution.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNDenoiser(nn.Module):
    """
    Baseline Convolutional Neural Network for Remote Sensing Image Denoising.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_filters: int = 64,
        num_layers: int = 7,
        residual: bool = True
    ):
        """
        Args:
            in_channels: Number of input color channels (3 for RGB satellite images)
            out_channels: Number of output color channels (3 for restored RGB image)
            num_filters: Number of intermediate convolutional feature channels (default: 64)
            num_layers: Total number of convolutional layers (default: 7 layers)
            residual: If True, learns noise residual and outputs y - residual
        """
        super().__init__()
        self.residual = residual
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

        if num_layers < 3:
            raise ValueError("CNNDenoiser requires at least 3 layers (input, hidden, output).")

        # 1. Feature Extraction Layer
        # Maps input RGB image [B, 3, H, W] -> [B, 64, H, W]
        self.input_layer = nn.Sequential(
            nn.Conv2d(in_channels, num_filters, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )

        # 2. Deep Feature Processing Layers
        # Stack of Conv + BatchNorm + ReLU blocks [B, 64, H, W] -> [B, 64, H, W]
        hidden_layers = []
        for _ in range(num_layers - 2):
            hidden_layers.append(ConvBlock(num_filters, num_filters))
        self.hidden_layers = nn.Sequential(*hidden_layers)

        # 3. Reconstruction Layer
        # Projects feature maps back to image space [B, 64, H, W] -> [B, 3, H, W]
        self.reconstruction_layer = nn.Conv2d(
            num_filters, out_channels, kernel_size=3, stride=1, padding=1, bias=True
        )

    def forward(self, x: torch.Tensor, clamp_output: Optional[bool] = None) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input noisy tensor of shape [B, 3, H, W] with values in [0.0, 1.0]
            clamp_output: If True, clamp to [0.0, 1.0]. If None, clamp only in eval mode (not self.training).
        Returns:
            Restored clean tensor of shape [B, 3, H, W]
        """
        # Step 1: Feature Extraction
        feat = self.input_layer(x)  # [B, num_filters, H, W]

        # Step 2: Non-linear representation learning
        feat = self.hidden_layers(feat)  # [B, num_filters, H, W]

        # Step 3: Reconstruction
        noise_pred = self.reconstruction_layer(feat)  # [B, 3, H, W]

        # Step 4: Residual subtraction
        if self.residual:
            restored = x - noise_pred
        else:
            restored = noise_pred

        # Step 5: Output clipping behavior
        # During training, allow full gradient flow without zeroing saturated pixel gradients.
        # During evaluation, strictly clamp to valid normalized range [0.0, 1.0].
        should_clamp = clamp_output if clamp_output is not None else (not self.training)
        if should_clamp:
            return torch.clamp(restored, 0.0, 1.0)
        return restored

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
