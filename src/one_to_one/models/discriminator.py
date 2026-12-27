"""Spectral-Normalized PatchGAN Discriminator (1-frame or 7-ch motion stack) and GPU pool."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


def stack_to_motion_input(stack: torch.Tensor, motion_gain: float = 5.0) -> torch.Tensor:
    """Convert [N, 4, H, W] frames in [0, 1] -> [N, 7, H, W] (frames + scaled frame diffs).

    Explicit temporal difference channels let the discriminator immediately detect
    steganographically erased / frozen paddles and balls.
    """
    centered = stack * 2.0 - 1.0
    diffs = ((stack[:, 1:] - stack[:, :-1]) * float(motion_gain)).clamp(-1.0, 1.0)
    return torch.cat([centered, diffs], dim=1)


class SNPatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator with spectral normalization for rock-solid LSGAN training."""

    def __init__(
        self,
        in_channels: int = 1,
        ndf: int = 64,
        use_motion_stack: bool = False,
        motion_gain: float = 5.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.use_motion_stack = bool(use_motion_stack)
        self.motion_gain = float(motion_gain)
        eff_in_ch = (
            self.in_channels * 2 - 1
            if (self.use_motion_stack and self.in_channels > 1)
            else self.in_channels
        )
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(eff_in_ch, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, ndf * 4, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch logits for single-frame [N, 1, 84, 84] or motion stack [N, 4, 84, 84] in [0, 1]."""
        if self.use_motion_stack and x.shape[1] > 1:
            inp = stack_to_motion_input(x, motion_gain=self.motion_gain)
        else:
            inp = x * 2.0 - 1.0
        return self.net(inp)


class GPUImagePool:
    """Pure-PyTorch image history pool (Shrivastava et al. 2017) with zero CPU roundtrips."""

    def __init__(self, pool_size: int = 64) -> None:
        self.pool_size = int(pool_size)
        self._buf: torch.Tensor | None = None
        self._count = 0

    @torch.no_grad()
    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size <= 0:
            return images.detach()
        imgs = images.detach()
        b = imgs.shape[0]
        if self._buf is None:
            self._buf = torch.empty(
                (self.pool_size, *imgs.shape[1:]), dtype=imgs.dtype, device=imgs.device
            )
            self._count = 0

        out = imgs.clone()
        for i in range(b):
            if self._count < self.pool_size:
                self._buf[self._count] = imgs[i]
                self._count += 1
            else:
                if torch.rand((), device=imgs.device).item() > 0.5:
                    idx = int(torch.randint(0, self.pool_size, (1,), device=imgs.device).item())
                    out[i] = self._buf[idx]
                    self._buf[idx] = imgs[i]
        return out
