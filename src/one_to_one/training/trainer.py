"""Clean, resumable, auto-AMP RL-CycleGAN trainer with strictly unsupervised selection."""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
try:
    from torch.amp import GradScaler as _TorchGradScaler, autocast as _torch_autocast

    def _make_grad_scaler(enabled: bool):
        return _TorchGradScaler("cuda", enabled=enabled)

except ImportError:
    from torch.cuda.amp import GradScaler as _TorchGradScaler
    from torch.amp import autocast as _torch_autocast

    def _make_grad_scaler(enabled: bool):
        return _TorchGradScaler(enabled=enabled)

from ..evaluation.visualization import save_train_preview_grid
from ..models.discriminator import GPUImagePool, SNPatchGANDiscriminator
from ..models.ema import ModelEMA
from ..models.generator import SpatialMixerResNetGenerator
from ..models.source_loader import AtariReplayBuffer, MixedReplaySampler
from ..utils import ensure_dir, get_git_commit, resolve_amp_dtype, seed_everything
from .losses import (
    cycle_loss,
    lsgan_discriminator_loss,
    lsgan_generator_loss,
    model_dynamics_loss,
    q_consistency_loss,
)


METHOD_WEIGHT_PRESETS: dict[str, tuple[bool, bool]] = {
    # method -> (use_q, use_m); lambda_cyc is ALWAYS identical across all 4 methods!
    "cyclegan": (False, False),
    "q_only": (True, False),
    "m_only": (False, True),
    "full": (True, True),
}


@dataclass
class TrainConfig:
    benchmark_name: str
    method: str
    seed: int = 0
    total_steps: int = 12_000
    batch_size: int = 16
    grad_accum_steps: int = 1
    use_grad_checkpointing: bool = False
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    ema_decay: float = 0.999
    cycle_loss_mode: str = "mse"
    lambda_cyc: float = 500.0
    cycle_noise_std: float = 0.04
    cyc_warmup_init_frac: float = 1.0
    cyc_warmup_steps: int = 0
    use_motion_disc: bool = True
    lambda_q: float = 0.5
    q_loss_type: str = "smooth_l1"
    q_warmup_start: int = 1500
    q_warmup_steps: int = 2000
    lambda_m: float = 2000.0
    normalize_q_loss: bool = True
    model_loss_norm: str = "l2"
    grad_clip: float = 5.0
    pool_size: int = 64
    eval_every: int = 1000
    val_batches: int = 8
    log_every: int = 200
    preview_every: int = 2000
    amp_dtype: str = "auto"
    base_channels: int = 32
    bottleneck_channels: int = 160
    num_attn_blocks: int = 2
    num_heads: int = 4
    ndf: int = 64
    explore_prob: float = 0.0
    out_dir: str = "runs/debug"

    @property
    def eff_lambda_q(self) -> float:
        use_q, _ = METHOD_WEIGHT_PRESETS[self.method]
        return float(self.lambda_q) if use_q else 0.0

    @property
    def eff_lambda_m(self) -> float:
        _, use_m = METHOD_WEIGHT_PRESETS[self.method]
        return float(self.lambda_m) if use_m else 0.0


def _build_lr_lambda(total_steps: int, decay_start_frac: float = 0.5):
    decay_start = int(total_steps * decay_start_frac)

    def lr_lambda(step: int) -> float:
        if step <= decay_start:
            return 1.0
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    return lr_lambda


def _pick_random_frames(stack: torch.Tensor) -> torch.Tensor:
    """Pick 1 random frame per sample from [B, 4, H, W] -> [B, 1, H, W] for diverse D updates."""
    b, c, _, _ = stack.shape
    idx = torch.randint(0, c, (b,), device=stack.device)
    return stack[torch.arange(b, device=stack.device), idx].unsqueeze(1)


class RLCycleGANTrainer:
    """Trains G_T: T->S and G_S: S->T with CycleGAN + optional L_Q + optional L_M."""

    def __init__(
        self,
        cfg: TrainConfig,
        source_sampler: MixedReplaySampler,
        target_sampler: MixedReplaySampler,
        q_net: nn.Module | None,
        world_model: nn.Module | None,
        device: torch.device,
    ) -> None:
        if cfg.method not in METHOD_WEIGHT_PRESETS:
            raise ValueError(f"Unknown method={cfg.method!r}; expected one of {list(METHOD_WEIGHT_PRESETS)}")
        if cfg.eff_lambda_q > 0.0 and q_net is None:
            raise ValueError(f"method={cfg.method} requires q_net")
        if cfg.eff_lambda_m > 0.0 and world_model is None:
            raise ValueError(f"method={cfg.method} requires world_model")

        self.cfg = cfg
        self.device = device
        self.out_dir = ensure_dir(cfg.out_dir)
        self.source_sampler = source_sampler
        self.target_sampler = target_sampler

        self.q_net = q_net
        self.world_model = world_model
        if self.q_net is not None:
            self.q_net.eval()
            for p in self.q_net.parameters():
                p.requires_grad_(False)
        if self.world_model is not None:
            self.world_model.eval()
            for p in self.world_model.parameters():
                p.requires_grad_(False)

        seed_everything(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed + 1337)

        self.amp_dtype, self.use_scaler = resolve_amp_dtype(device, cfg.amp_dtype)
        self.scaler_g = _make_grad_scaler(enabled=self.use_scaler)
        self.scaler_d = _make_grad_scaler(enabled=self.use_scaler)

        # Single generic unbiased generator architecture for ALL methods & benchmarks
        self.G_T = SpatialMixerResNetGenerator(
            in_channels=1,
            out_channels=1,
            base_channels=cfg.base_channels,
            use_grad_checkpointing=cfg.use_grad_checkpointing,
        ).to(device)
        self.G_S = SpatialMixerResNetGenerator(
            in_channels=1,
            out_channels=1,
            base_channels=cfg.base_channels,
            use_grad_checkpointing=cfg.use_grad_checkpointing,
        ).to(device)
        d_in_ch = 4 if cfg.use_motion_disc else 1
        self.D_S = SNPatchGANDiscriminator(
            in_channels=d_in_ch, ndf=cfg.ndf, use_motion_stack=cfg.use_motion_disc
        ).to(device)
        self.D_T = SNPatchGANDiscriminator(
            in_channels=d_in_ch, ndf=cfg.ndf, use_motion_stack=cfg.use_motion_disc
        ).to(device)

        self.G_T_ema = ModelEMA(self.G_T, decay=cfg.ema_decay)
        self.G_S_ema = ModelEMA(self.G_S, decay=cfg.ema_decay)
        self.pool_S = GPUImagePool(cfg.pool_size)
        self.pool_T = GPUImagePool(cfg.pool_size)

        self.opt_G = torch.optim.Adam(
            itertools.chain(self.G_T.parameters(), self.G_S.parameters()),
            lr=cfg.lr_g,
            betas=(0.5, 0.999),
        )
        self.opt_D = torch.optim.Adam(
            itertools.chain(self.D_S.parameters(), self.D_T.parameters()),
            lr=cfg.lr_d,
            betas=(0.5, 0.999),
        )
        lr_fn = _build_lr_lambda(cfg.total_steps, decay_start_frac=0.5)
        self.sched_G = torch.optim.lr_scheduler.LambdaLR(self.opt_G, lr_fn)
        self.sched_D = torch.optim.lr_scheduler.LambdaLR(self.opt_D, lr_fn)

        self.q_scale = self._estimate_q_scale() if (cfg.normalize_q_loss and self.q_net is not None) else 1.0
        self.start_step = 0
        self.best_val_score = float("inf")
        self.best_val_step = -1

    def current_lambda_q(self, step: int) -> float:
        """Linearly warm up lambda_q after initial translation stabilizes."""
        target = self.cfg.eff_lambda_q
        if target <= 0.0 or step <= self.cfg.q_warmup_start:
            return 0.0
        if self.cfg.q_warmup_steps <= 0:
            return target
        frac = min(1.0, (step - self.cfg.q_warmup_start) / float(self.cfg.q_warmup_steps))
        return target * frac

    def current_lambda_cyc(self, step: int) -> float:
        """Linearly ramp lambda_cyc so L_M can break orientation symmetry early on."""
        if self.cfg.cyc_warmup_steps <= 0 or step >= self.cfg.cyc_warmup_steps:
            return float(self.cfg.lambda_cyc)
        progress = max(0, step - 1) / float(self.cfg.cyc_warmup_steps)
        frac = self.cfg.cyc_warmup_init_frac + (1.0 - self.cfg.cyc_warmup_init_frac) * progress
        return float(self.cfg.lambda_cyc) * min(1.0, max(0.0, frac))

    def _add_cycle_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Anti-steganography noise destroys invisible sub-threshold ripples before reverse G."""
        std = float(self.cfg.cycle_noise_std)
        if std <= 0.0:
            return x
        return (x + torch.randn_like(x) * std).clamp(0.0, 1.0)

    @torch.no_grad()
    def _estimate_q_scale(self, n_batches: int = 8) -> float:
        assert self.q_net is not None
        vals = []
        r_gen = np.random.default_rng(self.cfg.seed + 99)
        for _ in range(n_batches):
            s_s, _, _, _, _ = self.source_sampler.sample(
                min(self.cfg.batch_size, max(1, len(self.source_sampler.primary_val_idx))),
                split="val",
                rng=r_gen,
            )
            t = torch.as_tensor(s_s, dtype=torch.float32, device=self.device).div_(255.0)
            vals.append(self.q_net(t).float().cpu())
        all_q = torch.cat(vals, dim=0)
        scale = float(all_q.std().item())
        return max(scale, 0.1)

    def _to_float_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device).div_(255.0)

    def _autocast_ctx(self):
        return _torch_autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=(self.amp_dtype is not None),
        )

    def save_checkpoint(self, path: Path, step: int, is_full_state: bool = False) -> None:
        payload: dict[str, Any] = {
            "step": step,
            "cfg": asdict(self.cfg),
            "q_scale": self.q_scale,
            "best_val_score": self.best_val_score,
            "best_val_step": self.best_val_step,
            "G_T_ema": self.G_T_ema.module.state_dict(),
            "G_S_ema": self.G_S_ema.module.state_dict(),
        }
        if is_full_state:
            payload.update(
                {
                    "G_T": self.G_T.state_dict(),
                    "G_S": self.G_S.state_dict(),
                    "D_S": self.D_S.state_dict(),
                    "D_T": self.D_T.state_dict(),
                    "opt_G": self.opt_G.state_dict(),
                    "opt_D": self.opt_D.state_dict(),
                    "sched_G": self.sched_G.state_dict(),
                    "sched_D": self.sched_D.state_dict(),
                    "ema_updates": self.G_T_ema.num_updates,
                }
            )
        torch.save(payload, path)

    def load_resume(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.G_T.load_state_dict(ckpt["G_T"])
        self.G_S.load_state_dict(ckpt["G_S"])
        self.D_S.load_state_dict(ckpt["D_S"])
        self.D_T.load_state_dict(ckpt["D_T"])
        self.G_T_ema.module.load_state_dict(ckpt["G_T_ema"])
        self.G_S_ema.module.load_state_dict(ckpt["G_S_ema"])
        self.G_T_ema.num_updates = int(ckpt.get("ema_updates", ckpt["step"]))
        self.G_S_ema.num_updates = int(ckpt.get("ema_updates", ckpt["step"]))
        self.opt_G.load_state_dict(ckpt["opt_G"])
        self.opt_D.load_state_dict(ckpt["opt_D"])
        self.sched_G.load_state_dict(ckpt["sched_G"])
        self.sched_D.load_state_dict(ckpt["sched_D"])
        self.q_scale = float(ckpt.get("q_scale", self.q_scale))
        self.best_val_score = float(ckpt.get("best_val_score", float("inf")))
        self.best_val_step = int(ckpt.get("best_val_step", -1))
        self.start_step = int(ckpt["step"])

    @torch.no_grad()
    def evaluate_unsupervised(self) -> dict[str, float]:
        """Strictly unsupervised validation on held-out chronological split of (M_S, M_T)."""
        gt = self.G_T_ema.module.eval()
        gs = self.G_S_ema.module.eval()
        r_gen = np.random.default_rng(self.cfg.seed + 2027)

        cyc_s_vals, cyc_t_vals, q_vals, q_raw_vals, m_vals = [], [], [], [], []
        bs = self.cfg.batch_size
        for _ in range(self.cfg.val_batches):
            s_s, _, _, _, _ = self.source_sampler.sample(bs, split="val", rng=r_gen)
            s_t, a_t, _, f_t_next, _ = self.target_sampler.sample(bs, split="val", rng=r_gen)
            s_s_f = self._to_float_tensor(s_s)
            s_t_f = self._to_float_tensor(s_t)
            f_tn_f = self._to_float_tensor(f_t_next)
            a_t_t = torch.as_tensor(a_t, dtype=torch.long, device=self.device)

            with self._autocast_ctx():
                fake_s, fake_s_next = gt.translate_transition(s_t_f, f_tn_f)
                fake_t = gs.translate_stack(s_s_f)
                recon_s = gt.translate_stack(fake_t)
                recon_t = gs.translate_stack(fake_s)

            cyc_s_vals.append(float(cycle_loss(recon_s, s_s_f, mode=self.cfg.cycle_loss_mode).item()))
            cyc_t_vals.append(float(cycle_loss(recon_t, s_t_f, mode=self.cfg.cycle_loss_mode).item()))
            if self.q_net is not None:
                qn, qr = q_consistency_loss(
                    self.q_net, recon_s, s_s_f, q_scale=self.q_scale, loss_type=self.cfg.q_loss_type
                )
                q_vals.append(float(qn.item()))
                q_raw_vals.append(float(qr.item()))
            if self.world_model is not None:
                ml = model_dynamics_loss(
                    self.world_model, fake_s, a_t_t, fake_s_next, norm=self.cfg.model_loss_norm
                )
                m_vals.append(float(ml.item()))

        val_cyc = 0.5 * (float(np.mean(cyc_s_vals)) + float(np.mean(cyc_t_vals)))
        val_q = float(np.mean(q_vals)) if q_vals else 0.0
        val_q_raw = float(np.mean(q_raw_vals)) if q_raw_vals else 0.0
        val_m = float(np.mean(m_vals)) if m_vals else 0.0

        # Active unsupervised objective (no target reward ever touched!)
        val_score = (
            self.cfg.lambda_cyc * (float(np.mean(cyc_s_vals)) + float(np.mean(cyc_t_vals)))
            + self.cfg.eff_lambda_q * val_q
            + self.cfg.eff_lambda_m * val_m
        )
        return {
            "val_cyc": val_cyc,
            "val_q_norm": val_q,
            "val_q_raw": val_q_raw,
            "val_m": val_m,
            "val_score": val_score,
        }

    def train_step(self, step: int = 1) -> dict[str, float]:
        self.G_T.train()
        self.G_S.train()
        self.D_S.train()
        self.D_T.train()

        bs = self.cfg.batch_size
        accum = max(1, int(self.cfg.grad_accum_steps))
        cur_lq = self.current_lambda_q(step)
        cur_lcyc = self.current_lambda_cyc(step)

        # -------------------- Generator step (split branches + grad accum) --------------------
        for p in self.D_S.parameters():
            p.requires_grad_(False)
        for p in self.D_T.parameters():
            p.requires_grad_(False)
        self.opt_G.zero_grad(set_to_none=True)

        d_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        tot_g = 0.0
        tot_gan = 0.0
        tot_cyc = 0.0
        tot_q = 0.0
        tot_q_raw = 0.0
        tot_m = 0.0

        for _ in range(accum):
            # 1. Target branch: T -> S -> T (+ L_M)
            s_t, a_t, _, f_t_next, _ = self.target_sampler.sample(bs, split="train", rng=self.rng)
            real_t = self._to_float_tensor(s_t)
            real_t_next = self._to_float_tensor(f_t_next)
            a_t_t = torch.as_tensor(a_t, dtype=torch.long, device=self.device)

            with self._autocast_ctx():
                fake_s, fake_s_next = self.G_T.translate_transition(real_t, real_t_next)
                fake_s_d = fake_s if self.cfg.use_motion_disc else _pick_random_frames(fake_s)
                # G_S is per-frame, so 1-frame L_Cyc_T has identical expectation and is ~4x cheaper;
                # add anti-steganography noise ONLY to reverse-G cycle input (never to L_M!).
                fake_s_cyc_in = self._add_cycle_noise(fake_s[:, -1:])
                recon_t = self.G_S(fake_s_cyc_in)
                logits_ds_fake = self.D_S(fake_s_d)

            loss_gan_s = lsgan_generator_loss(logits_ds_fake)
            loss_cyc_t = cycle_loss(recon_t, real_t[:, -1:], mode=self.cfg.cycle_loss_mode)
            loss_t_branch = loss_gan_s + cur_lcyc * loss_cyc_t
            m_val_log = 0.0
            if self.cfg.eff_lambda_m > 0.0 and self.world_model is not None:
                l_m = model_dynamics_loss(
                    self.world_model,
                    fake_s,
                    a_t_t,
                    fake_s_next,
                    norm=self.cfg.model_loss_norm,
                )
                loss_t_branch = loss_t_branch + self.cfg.eff_lambda_m * l_m
                m_val_log = float(l_m.detach().item())

            scaled_t = loss_t_branch / accum
            if self.use_scaler:
                self.scaler_g.scale(scaled_t).backward()
            else:
                scaled_t.backward()

            real_t_d = (real_t if self.cfg.use_motion_disc else _pick_random_frames(real_t)).detach()
            fake_s_d_det = fake_s_d.detach()

            # Free T->S->T graph references before S->T->S forward pass
            del fake_s, fake_s_next, fake_s_cyc_in, recon_t, logits_ds_fake, loss_t_branch, scaled_t

            # 2. Source branch: S -> T -> S (+ L_Q)
            s_s, _, _, _, _ = self.source_sampler.sample(bs, split="train", rng=self.rng)
            real_s = self._to_float_tensor(s_s)

            use_full_stack_s = cur_lq > 0.0 and self.q_net is not None
            if use_full_stack_s or self.cfg.use_motion_disc:
                with self._autocast_ctx():
                    fake_t = self.G_S.translate_stack(real_s)
                    fake_t_d = fake_t if self.cfg.use_motion_disc else _pick_random_frames(fake_t)
                    if use_full_stack_s:
                        recon_s = self.G_T.translate_stack(self._add_cycle_noise(fake_t))
                    else:
                        recon_s = self.G_T(self._add_cycle_noise(fake_t[:, -1:]))
                    logits_dt_fake = self.D_T(fake_t_d)
                loss_cyc_s = cycle_loss(
                    recon_s,
                    real_s if use_full_stack_s else real_s[:, -1:],
                    mode=self.cfg.cycle_loss_mode,
                )
            else:
                real_s_1 = real_s[:, -1:]
                with self._autocast_ctx():
                    fake_t = self.G_S(real_s_1)
                    recon_s = self.G_T(self._add_cycle_noise(fake_t))
                    fake_t_d = fake_t
                    logits_dt_fake = self.D_T(fake_t_d)
                loss_cyc_s = cycle_loss(recon_s, real_s_1, mode=self.cfg.cycle_loss_mode)

            loss_gan_t = lsgan_generator_loss(logits_dt_fake)
            loss_s_branch = loss_gan_t + cur_lcyc * loss_cyc_s
            q_val_log = 0.0
            q_raw_log = 0.0
            if use_full_stack_s:
                l_q, l_q_raw = q_consistency_loss(
                    self.q_net, recon_s, real_s, q_scale=self.q_scale, loss_type=self.cfg.q_loss_type
                )
                loss_s_branch = loss_s_branch + cur_lq * l_q
                q_val_log = float(l_q.detach().item())
                q_raw_log = float(l_q_raw.detach().item())

            scaled_s = loss_s_branch / accum
            if self.use_scaler:
                self.scaler_g.scale(scaled_s).backward()
            else:
                scaled_s.backward()

            real_s_d = (real_s if self.cfg.use_motion_disc else _pick_random_frames(real_s)).detach()
            fake_t_d_det = fake_t_d.detach()

            tot_gan += float((loss_gan_s + loss_gan_t).detach().item())
            tot_cyc += float((0.5 * (loss_cyc_s + loss_cyc_t)).detach().item())
            tot_q += q_val_log
            tot_q_raw += q_raw_log
            tot_m += m_val_log
            tot_g += (
                float((loss_gan_s + loss_gan_t).detach().item())
                + cur_lcyc * float((loss_cyc_s + loss_cyc_t).detach().item())
                + cur_lq * q_val_log
                + self.cfg.eff_lambda_m * m_val_log
            )
            d_batches.append((real_s_d, fake_s_d_det, real_t_d, fake_t_d_det))
            del fake_t, recon_s, logits_dt_fake, loss_s_branch, scaled_s

        if self.use_scaler:
            self.scaler_g.unscale_(self.opt_G)
            if self.cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(
                    itertools.chain(self.G_T.parameters(), self.G_S.parameters()),
                    self.cfg.grad_clip,
                )
            self.scaler_g.step(self.opt_G)
            self.scaler_g.update()
        else:
            if self.cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(
                    itertools.chain(self.G_T.parameters(), self.G_S.parameters()),
                    self.cfg.grad_clip,
                )
            self.opt_G.step()

        self.G_T_ema.update(self.G_T)
        self.G_S_ema.update(self.G_S)

        # -------------------- Discriminator step --------------------
        for p in self.D_S.parameters():
            p.requires_grad_(True)
        for p in self.D_T.parameters():
            p.requires_grad_(True)
        self.opt_D.zero_grad(set_to_none=True)

        tot_d = 0.0
        for real_s_d, fake_s_d_det, real_t_d, fake_t_d_det in d_batches:
            pool_s_fake = self.pool_S.query(fake_s_d_det)
            pool_t_fake = self.pool_T.query(fake_t_d_det)
            with self._autocast_ctx():
                d_s_loss = lsgan_discriminator_loss(self.D_S(real_s_d), self.D_S(pool_s_fake))
                d_t_loss = lsgan_discriminator_loss(self.D_T(real_t_d), self.D_T(pool_t_fake))
            loss_d = d_s_loss + d_t_loss
            tot_d += float(loss_d.detach().item())
            scaled_d = loss_d / accum
            if self.use_scaler:
                self.scaler_d.scale(scaled_d).backward()
            else:
                scaled_d.backward()

        if self.use_scaler:
            self.scaler_d.unscale_(self.opt_D)
            if self.cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(
                    itertools.chain(self.D_S.parameters(), self.D_T.parameters()),
                    self.cfg.grad_clip,
                )
            self.scaler_d.step(self.opt_D)
            self.scaler_d.update()
        else:
            if self.cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(
                    itertools.chain(self.D_S.parameters(), self.D_T.parameters()),
                    self.cfg.grad_clip,
                )
            self.opt_D.step()

        self.sched_G.step()
        self.sched_D.step()

        return {
            "loss_g": tot_g / accum,
            "loss_gan": tot_gan / accum,
            "loss_cyc": tot_cyc / accum,
            "loss_q_norm": tot_q / accum,
            "loss_q_raw": tot_q_raw / accum,
            "loss_m": tot_m / accum,
            "loss_d": tot_d / accum,
            "eff_lambda_cyc": cur_lcyc,
            "eff_lambda_q": cur_lq,
            "lr": float(self.opt_G.param_groups[0]["lr"]),
        }

    def run(self) -> dict[str, Any]:
        meta = {
            "cfg": asdict(self.cfg),
            "device": str(self.device),
            "amp_dtype": str(self.amp_dtype),
            "use_scaler": self.use_scaler,
            "q_scale": self.q_scale,
            "git_commit": get_git_commit(),
            "g_params": sum(p.numel() for p in self.G_T.parameters()),
            "d_params": sum(p.numel() for p in self.D_S.parameters()),
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        metrics_path = self.out_dir / "metrics.jsonl"
        q_done = (self.cfg.q_warmup_start + self.cfg.q_warmup_steps) if self.cfg.eff_lambda_q > 0.0 else 0
        warmup_done = max(q_done, int(self.cfg.cyc_warmup_steps))
        burn_in = min(self.cfg.total_steps, max(self.cfg.total_steps // 3, warmup_done))
        t0 = time.time()

        # Fixed validation sample for consistent visual previews
        prev_rng = np.random.default_rng(self.cfg.seed + 777)
        ps_s, _, _, _, _ = self.source_sampler.sample(min(4, self.cfg.batch_size), split="val", rng=prev_rng)
        ps_t, _, _, _, _ = self.target_sampler.sample(min(4, self.cfg.batch_size), split="val", rng=prev_rng)
        ps_s_f = self._to_float_tensor(ps_s)
        ps_t_f = self._to_float_tensor(ps_t)

        with open(metrics_path, "a", encoding="utf-8") as log_f:
            for step in range(self.start_step + 1, self.cfg.total_steps + 1):
                stats = self.train_step(step)
                if step == 1 or step % self.cfg.log_every == 0 or step == self.cfg.total_steps:
                    rec = {"step": step, "elapsed_s": round(time.time() - t0, 1), **stats}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(
                        f"[{self.cfg.benchmark_name}/{self.cfg.method}/s{self.cfg.seed}] "
                        f"step {step:6d}/{self.cfg.total_steps} | "
                        f"G={stats['loss_g']:.3f} D={stats['loss_d']:.3f} "
                        f"cyc={stats['loss_cyc']:.4f} q={stats['loss_q_norm']:.4f} m={stats['loss_m']:.4f} "
                        f"lr={stats['lr']:.2e} ({rec['elapsed_s']}s)",
                        flush=True,
                    )

                if step % self.cfg.preview_every == 0 or step == self.cfg.total_steps:
                    save_train_preview_grid(
                        self.G_T_ema.module,
                        self.G_S_ema.module,
                        ps_t_f,
                        ps_s_f,
                        self.out_dir / f"preview_step_{step:06d}.png",
                    )

                if step % self.cfg.eval_every == 0 or step == self.cfg.total_steps:
                    val_stats = self.evaluate_unsupervised()
                    rec = {"step": step, "split": "val", **val_stats}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    self.save_checkpoint(self.out_dir / "latest.pt", step=step, is_full_state=True)
                    if step >= burn_in and val_stats["val_score"] < self.best_val_score:
                        self.best_val_score = val_stats["val_score"]
                        self.best_val_step = step
                        self.save_checkpoint(self.out_dir / "best_unsup.pt", step=step, is_full_state=False)
                        print(
                            f"  -> New best_unsup.pt at step {step} (val_score={self.best_val_score:.5f})",
                            flush=True,
                        )

        # Ensure best_unsup.pt exists even for very short smoke runs
        if not (self.out_dir / "best_unsup.pt").exists():
            self.save_checkpoint(self.out_dir / "best_unsup.pt", step=self.cfg.total_steps, is_full_state=False)
            self.best_val_step = self.cfg.total_steps

        self.save_checkpoint(self.out_dir / "final_ema.pt", step=self.cfg.total_steps, is_full_state=False)
        summary = {
            **meta,
            "best_val_score": self.best_val_score,
            "best_val_step": self.best_val_step,
            "total_elapsed_s": round(time.time() - t0, 1),
        }
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
