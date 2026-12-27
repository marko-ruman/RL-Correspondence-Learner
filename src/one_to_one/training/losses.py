"""Paper E 4-component RL-CycleGAN losses (all computed strictly in float32)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def lsgan_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """LSGAN generator loss: 0.5 * E[(D(G(x)) - 1)^2]."""
    fl = fake_logits.float()
    return 0.5 * F.mse_loss(fl, torch.ones_like(fl))


def lsgan_discriminator_loss(
    real_logits: torch.Tensor, fake_logits: torch.Tensor
) -> torch.Tensor:
    """LSGAN discriminator loss: 0.5 * (E[(D(x) - 1)^2] + E[D(G(x))^2])."""
    rl = real_logits.float()
    fl = fake_logits.float()
    return 0.5 * (F.mse_loss(rl, torch.ones_like(rl)) + F.mse_loss(fl, torch.zeros_like(fl)))


def cycle_loss(recon: torch.Tensor, real: torch.Tensor, mode: str = "mse") -> torch.Tensor:
    """Cycle-consistency loss supporting mode in {'mse', 'l1', 'hybrid'}.

    Default 'mse' strongly penalizes sparse foreground drops (2x2 ball / paddle)
    compared to flat pixel L1 on 98%-background Atari frames.
    """
    r = recon.float()
    t = real.float()
    m = mode.lower()
    if m == "mse":
        return F.mse_loss(r, t)
    if m == "l1":
        return F.l1_loss(r, t)
    if m == "hybrid":
        return F.l1_loss(r, t) + 10.0 * F.mse_loss(r, t)
    raise ValueError(f"Unsupported cycle_loss mode: {mode!r} (expected mse, l1, or hybrid)")


def q_consistency_loss(
    q_net: nn.Module,
    s_recon: torch.Tensor,
    s_real: torch.Tensor,
    q_scale: float = 1.0,
    loss_type: str = "smooth_l1",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Q-weighted cycle consistency loss, Eq. (10).

    NOTE: Do NOT wrap q_net(s_recon) in torch.no_grad() so gradients flow cleanly
    through frozen Q_S back into G_T and G_S. Returns (normalized_loss, raw_l1_loss).
    """
    q_recon = q_net(s_recon.float()).float()
    with torch.no_grad():
        q_real = q_net(s_real.float()).float()
    scale = max(float(q_scale), 1e-6)
    raw = F.l1_loss(q_recon, q_real)

    lt = loss_type.lower()
    if lt == "smooth_l1":
        norm = F.smooth_l1_loss(q_recon / scale, q_real / scale, beta=1.0)
    elif lt == "l2":
        norm = F.mse_loss(q_recon / scale, q_real / scale)
    elif lt == "l1":
        norm = raw / scale
    else:
        raise ValueError(f"Unsupported q_loss_type: {loss_type!r} (expected smooth_l1, l2, or l1)")
    return norm, raw


def model_dynamics_loss(
    world_model: nn.Module,
    g_s_t: torch.Tensor,
    a_t: torch.Tensor,
    g_next_frame: torch.Tensor,
    norm: str = "l2",
) -> torch.Tensor:
    """Dynamics-consistency loss L_M, Eq. (12).

    Uses ONLY pred_next_frame from AtariWorldModel (discards reward_logits and done_logit).
    Calls world_model(..., clamp_output=False) so gradients never vanish at [0, 1] edges.
    Supports norm in {'l1', 'l2', 'smooth_l1'} for Ablation A (Novotný Q2).
    """
    pred_next_frame, _, _ = world_model(g_s_t.float(), a_t.long(), clamp_output=False)
    pred_f = pred_next_frame.float()
    tgt_f = g_next_frame.float()

    mode = norm.lower()
    if mode == "l1":
        return F.l1_loss(pred_f, tgt_f)
    if mode == "l2":
        return F.mse_loss(pred_f, tgt_f)
    if mode == "smooth_l1":
        return F.smooth_l1_loss(pred_f, tgt_f, beta=0.05)
    raise ValueError(f"Unsupported model_loss_norm: {norm!r} (expected l1, l2, or smooth_l1)")
