"""Spectral-Normalized PatchGAN Discriminator and GPU-native replay image pool."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class SNPatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator with spectral normalization for rock-solid LSGAN training."""

    def __init__(self, in_channels: int = 1, ndf: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1)),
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
        """Return patch logits for single-frame [N, 1, 84, 84] or stacked inputs in [0, 1]."""
        return self.net(x * 2.0 - 1.0)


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
