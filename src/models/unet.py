"""
U-Net Architecture for Remote Sensing Image Restoration.

Multi-scale encoder-decoder architecture with skip connections.
Features:
- Input:  [B, 3, 256, 256] RGB noisy satellite image
- Output: [B, 3, 256, 256] Restored clean RGB image
- Encoder: 4 stages of progressive downsampling (DoubleConv + MaxPool2d)
- Bottleneck: Deep latent representation capturing high-level spatial context
- Decoder: 4 stages of upsampling (ConvTranspose2d) + skip connection feature concatenation
- Skip Connections: Forwards low-level high-frequency textures, edges, and infrastructure details
- Reconstruction: Final 1x1 convolution mapping latent features to 3 RGB channels
- Residual Mode: Learns residual noise R(y), recovering clean image x = clamp(y - R(y), 0, 1)
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two sequential 3x3 convolutions, each followed by Batch Normalization and ReLU.
    (Conv2d -> BatchNorm2d -> ReLU) x 2
    """

    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downscaling stage: MaxPool2d(2x2) followed by DoubleConv.
    Halves spatial dimensions (H, W -> H/2, W/2) and doubles channel depth.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upscaling stage: Upsamples feature maps, concatenates skip connection from encoder,
    and applies DoubleConv. Doubles spatial dimensions (H, W -> 2H, 2W).
    """

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        super().__init__()
        # in_channels is the concatenated channel count or the input channel count
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1: Feature map from previous deeper decoder layer to upsample
            x2: Skip connection feature map from matching encoder level
        """
        x1 = self.up(x1)

        # Pad x1 if odd spatial dimensions differ from skip connection x2
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        if diff_x > 0 or diff_y > 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                            diff_y // 2, diff_y - diff_y // 2])

        # Concatenate skip connection along channel dimension (dim=1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net Architecture for Remote Sensing Image Denoising.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        init_features: int = 64,
        bilinear: bool = False,
        residual: bool = True
    ):
        """
        Args:
            in_channels: Number of input color channels (3 for RGB)
            out_channels: Number of output color channels (3 for restored RGB)
            init_features: Initial channel width (default: 64 -> 64, 128, 256, 512, 1024)
            bilinear: Use bilinear interpolation instead of transposed conv
            residual: If True, learns noise residual and outputs clamp(y - residual, 0, 1)
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_features = init_features
        self.bilinear = bilinear
        self.residual = residual

        f = init_features  # Base feature width (64)

        # Encoder Levels
        # Level 1: [B, 3, 256, 256] -> [B, f, 256, 256]
        self.inc = DoubleConv(in_channels, f)

        # Level 2: [B, f, 256, 256] -> [B, 2f, 128, 128]
        self.down1 = Down(f, f * 2)

        # Level 3: [B, 2f, 128, 128] -> [B, 4f, 64, 64]
        self.down2 = Down(f * 2, f * 4)

        # Level 4: [B, 4f, 64, 64] -> [B, 8f, 32, 32]
        self.down3 = Down(f * 4, f * 8)

        # Bottleneck: [B, 8f, 32, 32] -> [B, 16f, 16, 16] (or 8f if bilinear)
        factor = 2 if bilinear else 1
        self.down4 = Down(f * 8, (f * 16) // factor)

        # Decoder Levels with Skip Connections
        # Level 4: [B, 16f, 16, 16] + Skip4 [B, 8f, 32, 32] -> [B, 8f, 32, 32]
        self.up1 = Up(f * 16, (f * 8) // factor, bilinear)

        # Level 3: [B, 8f, 32, 32] + Skip3 [B, 4f, 64, 64] -> [B, 4f, 64, 64]
        self.up2 = Up(f * 8, (f * 4) // factor, bilinear)

        # Level 2: [B, 4f, 64, 64] + Skip2 [B, 2f, 128, 128] -> [B, 2f, 128, 128]
        self.up3 = Up(f * 4, (f * 2) // factor, bilinear)

        # Level 1: [B, 2f, 128, 128] + Skip1 [B, f, 256, 256] -> [B, f, 256, 256]
        self.up4 = Up(f * 2, f, bilinear)

        # Output Projection Layer: [B, f, 256, 256] -> [B, 3, 256, 256]
        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, clamp_output: Optional[bool] = None) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input noisy tensor of shape [B, 3, 256, 256] in [0.0, 1.0]
            clamp_output: If True, clamp to [0.0, 1.0]. If None, clamp only in eval mode (not self.training).
        Returns:
            Restored clean tensor of shape [B, 3, 256, 256]
        """
        # Encoder flow with skip feature retention
        x1 = self.inc(x)     # Level 1: [B, 64, 256, 256] (skip 1)
        x2 = self.down1(x1)  # Level 2: [B, 128, 128, 128] (skip 2)
        x3 = self.down2(x2)  # Level 3: [B, 256, 64, 64] (skip 3)
        x4 = self.down3(x3)  # Level 4: [B, 512, 32, 32] (skip 4)
        x5 = self.down4(x4)  # Bottleneck: [B, 1024, 16, 16]

        # Decoder flow with skip feature concatenation
        d = self.up1(x5, x4)  # [B, 512, 32, 32]
        d = self.up2(d, x3)   # [B, 256, 64, 64]
        d = self.up3(d, x2)   # [B, 128, 128, 128]
        d = self.up4(d, x1)   # [B, 64, 256, 256]

        # Output projection
        noise_pred = self.outc(d)  # [B, 3, 256, 256]

        if self.residual:
            restored = x - noise_pred
        else:
            restored = noise_pred

        # Output clipping behavior: allow full gradient flow during training;
        # strictly clamp to [0.0, 1.0] during evaluation/inference.
        should_clamp = clamp_output if clamp_output is not None else (not self.training)
        if should_clamp:
            return torch.clamp(restored, 0.0, 1.0)
        return restored

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
