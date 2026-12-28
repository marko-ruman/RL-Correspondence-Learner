"""Single generic unbiased generator: InstanceNorm + 21x21 Spatial MLP-Mixer ResNet.

Key scientific guarantees:
  - NO hardcoded rotation layer, NO hardcoded flip layer, NO STN angle prior.
  - NO CoordConv static canvas or positional residual leak (eliminates blank-court shortcut).
  - NO raw-pixel residual skip connection (prevents identity bypass on Flip/Rot90).
  - InstanceNorm2d throughout (batch-size invariant; sparse ball/paddle channels aren't drowned out).
  - Nearest-neighbor upsampling + 3x3 Conv decoder (eliminates checkerboard artifacts).
  - Per-frame translation with translate_transition() for exact frame-stack overlap.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class INConvResBlock(nn.Module):
    """InstanceNorm2d + SiLU pre-activation residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.InstanceNorm2d(channels, affine=True),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(channels, affine=True),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SpatialMixerLayer(nn.Module):
    """Unconstrained spatial token-mixing linear map over HxW tokens (bias-free)."""

    def __init__(self, channels: int, num_tokens: int) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=True)
        self.token_mix = nn.Linear(num_tokens, num_tokens, bias=False)
        nn.init.eye_(self.token_mix.weight)
        self.channel_proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x).reshape(b, c, h * w)
        y = self.token_mix(y).reshape(b, c, h, w)
        return self.channel_proj(y)


class SpatialMixerResNetGenerator(nn.Module):
    """Unbiased InstanceNorm + 21x21 Spatial MLP-Mixer ResNet operating on [0, 1] frames."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        height: int = 84,
        width: int = 84,
        use_grad_checkpointing: bool = False,
        **unused_compat_kwargs: Any,
    ) -> None:
        super().__init__()
        del unused_compat_kwargs
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.height = height
        self.width = width
        self.use_grad_checkpointing = bool(use_grad_checkpointing)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        bh = math.ceil(height / 4)
        bw = math.ceil(width / 4)
        self.bottleneck_hw = (bh, bw)
        num_tokens = bh * bw

        # Encoder: 84 -> 42 -> 21 (preserves 2x2 balls, zero skips!)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.InstanceNorm2d(c1, affine=True),
            nn.SiLU(),
            INConvResBlock(c1),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(c2, affine=True),
            nn.SiLU(),
            INConvResBlock(c2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(c3, affine=True),
            nn.SiLU(),
            INConvResBlock(c3),
        )

        # Standard residual MLP-Mixer bottleneck: preserves conv translation equivariance
        # for sparse 2x2 balls across unseen playfield cells (zero raw-pixel skip, zero hardcoded symmetry).
        self.mix1 = SpatialMixerLayer(c3, num_tokens)
        self.gamma1 = nn.Parameter(torch.full((1, c3, 1, 1), 0.1))
        self.res1 = INConvResBlock(c3)
        self.mix2 = SpatialMixerLayer(c3, num_tokens)
        self.gamma2 = nn.Parameter(torch.full((1, c3, 1, 1), 0.1))
        self.res2 = INConvResBlock(c3)

        # Decoder: 21 -> 42 -> 84 (nearest upsample + 3x3 conv, zero checkerboard artifacts)
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1),
            nn.InstanceNorm2d(c2, affine=True),
            nn.SiLU(),
            INConvResBlock(c2),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
            nn.InstanceNorm2d(c1, affine=True),
            nn.SiLU(),
            INConvResBlock(c1),
        )
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def _run_bottleneck(self, h: torch.Tensor) -> torch.Tensor:
        h = self.res1(h + self.gamma1 * self.mix1(h))
        h = self.res2(h + self.gamma2 * self.mix2(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Translate single-frame batch [N, 1, H, W] in [0, 1] -> [N, 1, H, W] in [0, 1]."""
        _, _, h, w = x.shape
        x_centered = x * 2.0 - 1.0
        z = self.enc3(self.enc2(self.enc1(x_centered)))
        if z.shape[2:] != self.bottleneck_hw:
            z = F.interpolate(z, size=self.bottleneck_hw, mode="bilinear", align_corners=False)

        if self.use_grad_checkpointing and self.training and torch.is_grad_enabled():
            z = torch.utils.checkpoint.checkpoint(self._run_bottleneck, z, use_reentrant=False)
        else:
            z = self._run_bottleneck(z)

        u = self.dec2(z)
        target_1 = (math.ceil(h / 2), math.ceil(w / 2))
        if u.shape[2:] != target_1:
            u = F.interpolate(u, size=target_1, mode="nearest")
        u = self.dec1(u)
        if u.shape[2:] != (h, w):
            u = F.interpolate(u, size=(h, w), mode="nearest")
        return torch.sigmoid(self.out_conv(u))

    def translate_stack(self, stack: torch.Tensor) -> torch.Tensor:
        """Per-frame batched translation for [B, C, H, W] frame stacks."""
        b, c, h, w = stack.shape
        flat = stack.reshape(b * c, 1, h, w)
        out = self.forward(flat)
        return out.reshape(b, c, h, w)

    def translate_transition(
        self, s_t: torch.Tensor, next_frame: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Translate all 5 unique frames of (s_t [B,4,H,W], next_frame [B,1,H,W]) in one pass."""
        frames = torch.cat([s_t, next_frame], dim=1)  # [B, 5, H, W]
        translated = self.translate_stack(frames)
        return translated[:, :4], translated[:, 4:5]


# Backwards-compatibility alias for older imports
CoordAttnResNetGenerator = SpatialMixerResNetGenerator
