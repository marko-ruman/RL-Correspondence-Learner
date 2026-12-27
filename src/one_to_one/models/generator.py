"""Single generic unbiased generator: CoordConv + 21x21 Multi-Head Self-Attention ResNet.

Key scientific guarantees:
  - NO hardcoded rotation layer, NO hardcoded flip layer, NO STN angle prior.
  - NO raw-pixel residual skip connection (prevents identity bypass on Flip/Rot90).
  - GroupNorm throughout (batch-size invariant, zero Dropout noise).
  - Nearest-neighbor upsampling + 3x3 Conv decoder (eliminates checkerboard artifacts).
  - Per-frame translation with translate_transition() for exact frame-stack overlap.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_group_norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    g = min(groups, channels)
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)


def _build_2d_sincos_pos_embed(dim: int, height: int, width: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional encoding of shape [1, dim, H, W]."""
    if dim % 4 != 0:
        raise ValueError(f"Positional embedding dim must be divisible by 4, got {dim}")
    half = dim // 2
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / max(quarter, 1)
    omega = 1.0 / (10000.0 ** omega)

    ys = torch.arange(height, dtype=torch.float32)
    xs = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)
    emb = torch.cat([emb_y, emb_x], dim=1)  # [H*W, dim]
    assert emb.shape[1] == half * 2 == dim
    return emb.transpose(0, 1).reshape(1, dim, height, width)


class ConvResBlock(nn.Module):
    """GroupNorm + SiLU residual block."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = _make_group_norm(channels, groups)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = _make_group_norm(channels, groups)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class SpatialTransformerResBlock(nn.Module):
    """Global spatial self-attention + FFN with LayerScale (0.1) + local ConvResBlock."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        groups: int = 8,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm_attn = _make_group_norm(channels, groups)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma_attn = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale_init)))

        hidden = channels * mlp_ratio
        self.norm_ffn = _make_group_norm(channels, groups)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.gamma_ffn = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale_init)))

        self.local_conv = ConvResBlock(channels, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm_attn(x))
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, n).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.permute(0, 1, 3, 2).reshape(b, c, h, w)
        x = x + self.gamma_attn * self.proj(out)
        x = x + self.gamma_ffn * self.ffn(self.norm_ffn(x))
        x = self.local_conv(x)
        return x


class CoordAttnResNetGenerator(nn.Module):
    """Unbiased CoordConv + Spatial Attention ResNet generator operating on [0, 1] frames."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        bottleneck_channels: int = 160,
        num_attn_blocks: int = 2,
        num_heads: int = 4,
        height: int = 84,
        width: int = 84,
        use_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.height = height
        self.width = width
        self.use_grad_checkpointing = bool(use_grad_checkpointing)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = bottleneck_channels

        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([yy, xx], dim=0).unsqueeze(0))

        bh = math.ceil(height / 8)
        bw = math.ceil(width / 8)
        self.register_buffer("sincos_pos", _build_2d_sincos_pos_embed(c4, bh, bw))
        self.learn_pos = nn.Parameter(torch.zeros(1, c4, bh, bw))

        # Encoder: 84 -> 42 -> 21 -> 11 (exact match to AtariWorldModel bottleneck, NO skips!)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels + 2, c1, kernel_size=3, padding=1),
            _make_group_norm(c1),
            nn.SiLU(),
            ConvResBlock(c1),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            _make_group_norm(c2),
            nn.SiLU(),
            ConvResBlock(c2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            _make_group_norm(c3),
            nn.SiLU(),
            ConvResBlock(c3),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            _make_group_norm(c4),
            nn.SiLU(),
        )

        # Global spatial routing bottleneck at 11x11 (121 tokens: 13.3x cheaper than 21x21!)
        self.bottleneck = nn.ModuleList(
            [SpatialTransformerResBlock(c4, num_heads=num_heads) for _ in range(num_attn_blocks)]
        )

        # Decoder: 11 -> 21 -> 42 -> 84 (nearest upsample + 3x3 conv, zero checkerboard artifacts)
        self.dec3 = nn.Sequential(
            nn.Upsample(size=(math.ceil(height / 4), math.ceil(width / 4)), mode="nearest"),
            nn.Conv2d(c4, c3, kernel_size=3, padding=1),
            _make_group_norm(c3),
            nn.SiLU(),
            ConvResBlock(c3),
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1),
            _make_group_norm(c2),
            nn.SiLU(),
            ConvResBlock(c2),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
            _make_group_norm(c1),
            nn.SiLU(),
            ConvResBlock(c1),
        )
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Translate single-frame batch [N, 1, H, W] in [0, 1] -> [N, 1, H, W] in [0, 1]."""
        b, _, h, w = x.shape
        x_centered = x * 2.0 - 1.0
        coords = self.coord_grid.to(device=x.device, dtype=x.dtype)
        if (h, w) != coords.shape[2:]:
            coords = F.interpolate(coords, size=(h, w), mode="bilinear", align_corners=True)
        inp = torch.cat([x_centered, coords.expand(b, -1, -1, -1)], dim=1)

        z = self.enc4(self.enc3(self.enc2(self.enc1(inp))))
        pos = self.sincos_pos.to(device=z.device, dtype=z.dtype) + self.learn_pos.to(dtype=z.dtype)
        if z.shape[2:] != pos.shape[2:]:
            pos = F.interpolate(pos, size=z.shape[2:], mode="bilinear", align_corners=True)
        z = z + pos
        for blk in self.bottleneck:
            if self.use_grad_checkpointing and self.training and torch.is_grad_enabled():
                z = torch.utils.checkpoint.checkpoint(blk, z, use_reentrant=False)
            else:
                z = blk(z)

        u = self.dec3(z)
        target_2 = (math.ceil(h / 4), math.ceil(w / 4))
        if u.shape[2:] != target_2:
            u = F.interpolate(u, size=target_2, mode="nearest")
        u = self.dec2(u)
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
