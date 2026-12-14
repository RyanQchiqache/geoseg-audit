"""Lightweight U-Net used by the generic training smoke pipeline.

This is intentionally small, fully CPU-runnable, and free of any encoder
pretrained-weight download. It exists so the framework can exercise the full
"build model -> forward -> backward" contract without pulling in
segmentation-models-pytorch or a Hugging Face backbone. The legacy
``models/models_factory.py`` remains the production path for SMP/HF models;
this module is the in-framework stand-in.

Torch is imported eagerly because the module only makes sense with it. The
rest of the package still keeps a torch-optional core.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _EncoderBlock(nn.Module):
    """Conv -> ReLU -> Conv -> ReLU, optional 2x spatial downsample."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down = nn.MaxPool2d(2) if downsample else nn.Identity()

    def forward(self, x: "torch.Tensor") -> "tuple[torch.Tensor, torch.Tensor]":  # type: ignore[name-defined]
        feature = self.conv(x)
        return feature, self.down(feature)


class _DecoderBlock(nn.Module):
    """Upsample 2x, concatenate a same-size skip, then Conv -> ReLU -> Conv -> ReLU.

    ``in_channels`` is the channel depth of the incoming (deeper) feature map;
    ``out_channels`` is the target depth and must match the skip's channel depth,
    so after upsample + concat the block sees ``2 * out_channels`` channels.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(2 * out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: "torch.Tensor", skip: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class LightweightUNet(nn.Module):
    """A small 4-level U-Net for CPU smoke tests and framework validation.

    Forward contract: input ``(B, in_channels, H, W)`` -> output
    ``(B, num_classes, H, W)``. H and W must be divisible by 8 for clean
    round-trips through the 2x downsampling path (any H, W >= 8 works in
    practice because each level pads before MaxPool and ConvTranspose restores
    the spatial size).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 16) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if base_channels < 1:
            raise ValueError(f"base_channels must be >= 1, got {base_channels}")
        c = base_channels
        self.enc1 = _EncoderBlock(in_channels, c, downsample=True)
        self.enc2 = _EncoderBlock(c, 2 * c, downsample=True)
        self.enc3 = _EncoderBlock(2 * c, 4 * c, downsample=True)
        self.enc4 = _EncoderBlock(4 * c, 4 * c, downsample=False)
        self.dec3 = _DecoderBlock(4 * c, 4 * c)
        self.dec2 = _DecoderBlock(4 * c, 2 * c)
        self.dec1 = _DecoderBlock(2 * c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        x, _ = self.enc4(x)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        return self.head(x)
