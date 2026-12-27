"""Unconstrained bottleneck MLP RL-CycleGAN trainer (thesis notation: G_S: T->S, G_T: S->T)."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from ..utils import seed_everything
from .planar_mdp import PlanarSymClutterMDP


ABLATION_PRESETS: dict[str, tuple[bool, bool, bool, bool]] = {
    # preset -> (use_gan, use_cyc, use_q, use_m)
    "gan_only": (True, False, False, False),
    "cyclegan": (True, True, False, False),
    "q_only": (True, True, True, False),
    "m_only": (True, True, False, True),
    "no_gan": (False, True, True, True),
    "no_cyc": (True, False, True, True),
    "full": (True, True, True, True),
}


class BottleneckMLPGenerator(nn.Module):
    """Unconstrained bottleneck MLP generator (NO rotation/flip layer, NO residual skip).

    bottleneck < dim forces finite-capacity compression so L_Cyc, L_M, and L_Q compete
    meaningfully over the 2-D control core vs 30-D high-variance nuisance clutter.
    """

    def __init__(self, dim: int = 32, hidden: int = 64, bottleneck: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SNMLPDiscriminator(nn.Module):
    """Spectral-Normalized MLP discriminator for stable LSGAN training."""

    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(dim, hidden)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden, hidden)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class MLPTrainConfig:
    ablation: str = "full"
    seed: int = 0
    steps: int = 1000
    batch_size: int = 128
    lr_g: float = 3e-3
    lr_d: float = 3e-3
    hidden: int = 48
    bottleneck: int = 4
    lambda_cyc: float = 2.0
    lambda_q: float = 2.0
    lambda_m: float = 25.0
    q_norm: str = "l2"
    m_norm: str = "l2"
    ema_decay: float = 0.99
    eval_every: int = 100
    val_fraction: float = 0.10


def _norm_loss(diff: torch.Tensor, mode: str) -> torch.Tensor:
    """Sum over feature/action dims, mean over batch (matches thesis ||.||_2^2 norm)."""
    if mode == "l1":
        return diff.abs().sum(dim=-1).mean()
    if mode == "l2":
        return diff.pow(2).sum(dim=-1).mean()
    raise ValueError(f"Unsupported norm mode: {mode!r}")


class MLPRLCycleGANTrainer:
    """Fast CPU trainer implementing thesis Eq. (total_loss) with exact Q_S* and F_S."""

    def __init__(
        self,
        mdp: PlanarSymClutterMDP,
        src_data: dict[str, np.ndarray],
        tgt_data: dict[str, np.ndarray],
        cfg: MLPTrainConfig,
    ) -> None:
        if cfg.ablation not in ABLATION_PRESETS:
            raise ValueError(f"Unknown ablation={cfg.ablation!r}; choose from {list(ABLATION_PRESETS)}")
        self.mdp = mdp
        self.cfg = cfg
        seed_everything(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed + 700)

        # Disjoint train/val split for strictly unsupervised checkpoint selection
        ns = src_data["s"].shape[0]
        nt = tgt_data["s"].shape[0]
        vs = max(1, int(round(ns * cfg.val_fraction)))
        vt = max(1, int(round(nt * cfg.val_fraction)))

        self.src_s_tr = torch.tensor(src_data["s"][:-vs], dtype=torch.float32)
        self.src_s_va = torch.tensor(src_data["s"][-vs:], dtype=torch.float32)
        self.tgt_s_tr = torch.tensor(tgt_data["s"][:-vt], dtype=torch.float32)
        self.tgt_a_tr = torch.tensor(tgt_data["a"][:-vt], dtype=torch.long)
        self.tgt_sn_tr = torch.tensor(tgt_data["s_next"][:-vt], dtype=torch.float32)
        self.tgt_s_va = torch.tensor(tgt_data["s"][-vt:], dtype=torch.float32)
        self.tgt_a_va = torch.tensor(tgt_data["a"][-vt:], dtype=torch.long)
        self.tgt_sn_va = torch.tensor(tgt_data["s_next"][-vt:], dtype=torch.float32)

        # Thesis notation: G_S : S_T -> S_S, G_T : S_S -> S_T
        self.G_S = BottleneckMLPGenerator(mdp.dim, cfg.hidden, cfg.bottleneck)
        self.G_T = BottleneckMLPGenerator(mdp.dim, cfg.hidden, cfg.bottleneck)
        self.D_S = SNMLPDiscriminator(mdp.dim, cfg.hidden)
        self.D_T = SNMLPDiscriminator(mdp.dim, cfg.hidden)
        self.G_S_ema = copy.deepcopy(self.G_S).eval()
        self.G_T_ema = copy.deepcopy(self.G_T).eval()

        self.opt_G = torch.optim.Adam(
            itertools.chain(self.G_S.parameters(), self.G_T.parameters()), lr=cfg.lr_g, betas=(0.5, 0.999)
        )
        self.opt_D = torch.optim.Adam(
            itertools.chain(self.D_S.parameters(), self.D_T.parameters()), lr=cfg.lr_d, betas=(0.5, 0.999)
        )
        self.sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_G, T_max=max(1, cfg.steps), eta_min=3e-4)
        self.sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_D, T_max=max(1, cfg.steps), eta_min=3e-4)

        self.use_gan, use_cyc, use_q, use_m = ABLATION_PRESETS[cfg.ablation]
        self.lam_cyc = float(cfg.lambda_cyc) if use_cyc else 0.0
        self.lam_q = float(cfg.lambda_q) if use_q else 0.0
        self.lam_m = float(cfg.lambda_m) if use_m else 0.0

    @torch.no_grad()
    def _update_ema(self, step: int) -> None:
        d = min(self.cfg.ema_decay, (1.0 + step) / (10.0 + step))
        for pe, p in zip(self.G_S_ema.parameters(), self.G_S.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for pe, p in zip(self.G_T_ema.parameters(), self.G_T.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def _unsup_val_score(self) -> dict[str, float]:
        self.G_S_ema.eval()
        self.G_T_ema.eval()
        s_s = self.src_s_va
        s_t = self.tgt_s_va
        a_t = self.tgt_a_va
        s_tn = self.tgt_sn_va

        fake_s = self.G_S_ema(s_t)
        fake_sn = self.G_S_ema(s_tn)
        fake_t = self.G_T_ema(s_s)
        rec_s = self.G_S_ema(fake_t)
        rec_t = self.G_T_ema(fake_s)

        l_cyc = float(((rec_s - s_s).abs().mean() + (rec_t - s_t).abs().mean()).item())
        l_q = float(_norm_loss(self.mdp.q_source(s_s) - self.mdp.q_source(rec_s), self.cfg.q_norm).item())
        l_m = float(_norm_loss(self.mdp.f_source(fake_s, a_t) - fake_sn, self.cfg.m_norm).item())
        score = self.lam_cyc * l_cyc + self.lam_q * l_q + self.lam_m * l_m
        return {"val_cyc": l_cyc, "val_q": l_q, "val_m": l_m, "val_score": score}

    def train(self) -> tuple[BottleneckMLPGenerator, dict[str, Any]]:
        bs = self.cfg.batch_size
        n_s_tr = self.src_s_tr.shape[0]
        n_t_tr = self.tgt_s_tr.shape[0]
        best_val = float("inf")
        best_state = copy.deepcopy(self.G_S_ema.state_dict())
        best_val_metrics: dict[str, float] = {}
        burn_in = self.cfg.steps // 3

        for step in range(1, self.cfg.steps + 1):
            i_s = self.rng.integers(0, n_s_tr, size=bs)
            i_t = self.rng.integers(0, n_t_tr, size=bs)
            real_s = self.src_s_tr[i_s]
            real_t = self.tgt_s_tr[i_t]
            a_t = self.tgt_a_tr[i_t]
            real_tn = self.tgt_sn_tr[i_t]

            # Generator update
            self.opt_G.zero_grad(set_to_none=True)
            fake_s = self.G_S(real_t)
            fake_sn = self.G_S(real_tn)
            fake_t = self.G_T(real_s)
            rec_s = self.G_S(fake_t)
            rec_t = self.G_T(fake_s)

            loss_g = torch.tensor(0.0)
            if self.use_gan:
                g_adv_s = 0.5 * F.mse_loss(self.D_S(fake_s), torch.ones(bs, 1))
                g_adv_t = 0.5 * F.mse_loss(self.D_T(fake_t), torch.ones(bs, 1))
                loss_g = loss_g + g_adv_s + g_adv_t
            if self.lam_cyc > 0.0:
                l_cyc = (rec_s - real_s).abs().mean() + (rec_t - real_t).abs().mean()
                loss_g = loss_g + self.lam_cyc * l_cyc
            if self.lam_q > 0.0:
                q_real = self.mdp.q_source(real_s).detach()
                q_rec = self.mdp.q_source(rec_s)
                l_q = _norm_loss(q_real - q_rec, self.cfg.q_norm)
                loss_g = loss_g + self.lam_q * l_q
            if self.lam_m > 0.0:
                pred_sn = self.mdp.f_source(fake_s, a_t)
                l_m = _norm_loss(pred_sn - fake_sn, self.cfg.m_norm)
                loss_g = loss_g + self.lam_m * l_m

            loss_g.backward()
            nn.utils.clip_grad_norm_(itertools.chain(self.G_S.parameters(), self.G_T.parameters()), 5.0)
            self.opt_G.step()
            self._update_ema(step)

            # Discriminator update
            if self.use_gan:
                self.opt_D.zero_grad(set_to_none=True)
                d_s = 0.5 * (
                    F.mse_loss(self.D_S(real_s), torch.ones(bs, 1))
                    + F.mse_loss(self.D_S(fake_s.detach()), torch.zeros(bs, 1))
                )
                d_t = 0.5 * (
                    F.mse_loss(self.D_T(real_t), torch.ones(bs, 1))
                    + F.mse_loss(self.D_T(fake_t.detach()), torch.zeros(bs, 1))
                )
                (d_s + d_t).backward()
                nn.utils.clip_grad_norm_(itertools.chain(self.D_S.parameters(), self.D_T.parameters()), 5.0)
                self.opt_D.step()
                self.sched_D.step()

            self.sched_G.step()

            if step % self.cfg.eval_every == 0 or step == self.cfg.steps:
                vm = self._unsup_val_score()
                if (not self.use_gan and self.lam_cyc == 0 and self.lam_q == 0 and self.lam_m == 0) or (
                    step >= burn_in and vm["val_score"] <= best_val
                ):
                    best_val = vm["val_score"]
                    best_state = copy.deepcopy(self.G_S_ema.state_dict())
                    best_val_metrics = vm

        # For pure gan_only, use final EMA checkpoint (no non-adversarial val score)
        if self.cfg.ablation == "gan_only":
            best_state = copy.deepcopy(self.G_S_ema.state_dict())
            best_val_metrics = self._unsup_val_score()

        out_g = BottleneckMLPGenerator(self.mdp.dim, self.cfg.hidden, self.cfg.bottleneck)
        out_g.load_state_dict(best_state)
        out_g.eval()
        return out_g, best_val_metrics
