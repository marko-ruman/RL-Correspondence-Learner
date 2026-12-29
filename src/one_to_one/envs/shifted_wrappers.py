"""Deterministic visual-shift wrappers & oracle inverse helpers for Paper E benchmarks.

The VisualShiftFrameStack wrapper sits directly between WarpFrame (84x84 uint8) and
the output so that:
  - Each frame advances the drifting background clutter phase smoothly by 1 step.
  - Overlapping frames in (s_t, s_{t+1}) are temporally coherent.
  - Parallel clean (un-shifted) frame stacks are exposed ONLY in info['clean_obs']
    strictly for evaluation logging (never used during training).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from .atari_wrappers import (
    ClipRewardWithRawInfo,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
    WarpFrame,
    register_ale,
)


BENCHMARK_ENV_IDS: dict[str, str] = {
    "pong_flip_contrast": "PongNoFrameskip-v4",
    "breakout_clutter": "BreakoutNoFrameskip-v4",
    "pong_clutter_contrast": "PongNoFrameskip-v4",
    "pong_flip_clutter": "PongNoFrameskip-v4",
    "pong_rot90": "PongNoFrameskip-v4",
    "breakout_diff1": "BreakoutNoFrameskip-v4",
    "pong_diff2": "PongNoFrameskip-v4",
    "breakout_identity": "BreakoutNoFrameskip-v4",
    "pong_identity": "PongNoFrameskip-v4",
}


def _smooth_checker_clutter(
    h: int,
    w: int,
    px: float,
    py: float,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    """Generate smooth drifting sinusoidal + soft-checkerboard texture in [vmin, vmax]."""
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    wave1 = np.sin(0.28 * (xs + px)) * np.cos(0.24 * (ys + py))
    wave2 = np.sin(0.16 * (xs - 0.7 * py) + 0.19 * (ys + 0.5 * px))
    checker = np.sin(0.55 * (xs + 0.5 * px)) * np.sin(0.55 * (ys - 0.5 * py))
    raw = 0.45 * wave1 + 0.35 * wave2 + 0.20 * checker  # roughly in [-1, 1]
    norm = np.clip(0.5 + 0.5 * raw, 0.0, 1.0)
    return vmin + (vmax - vmin) * norm


def apply_shift_to_frame(
    frame: np.ndarray,
    shift_type: str,
    px: float = 0.0,
    py: float = 0.0,
    shift_kwargs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply a frozen deterministic visual shift to a single 84x84 uint8 grayscale frame."""
    kw = shift_kwargs or {}
    f = np.asarray(frame, dtype=np.uint8)
    if f.shape != (84, 84):
        raise ValueError(f"Expected (84, 84) frame, got {f.shape}")

    if shift_type == "pong_flip_contrast":
        r0 = int(kw.get("flip_rows_start", 14))
        r1 = int(kw.get("flip_rows_end", 78))
        offset = float(kw.get("invert_offset", 245.0))
        scale = float(kw.get("invert_scale", 0.90))
        out = f.copy()
        out[r0:r1] = out[r0:r1][::-1]
        out = np.clip(offset - scale * out.astype(np.float32), 0.0, 255.0).astype(np.uint8)
        return out

    if shift_type == "breakout_clutter":
        r0 = int(kw.get("rows_start", 14))
        r1 = int(kw.get("rows_end", 84))
        c0 = int(kw.get("cols_start", 4))
        c1 = int(kw.get("cols_end", 80))
        bg_thresh = int(kw.get("bg_threshold", 10))
        c_min = float(kw.get("clutter_min", 30.0))
        c_max = float(kw.get("clutter_max", 105.0))
        fg_scale = float(kw.get("fg_scale", 0.85))
        fg_offset = float(kw.get("fg_offset", 95.0))

        out = np.clip(f.astype(np.float32) * fg_scale + fg_offset, 0.0, 255.0)
        bg_mask = f[r0:r1, c0:c1] < bg_thresh
        texture = _smooth_checker_clutter(r1 - r0, c1 - c0, px, py, c_min, c_max)
        patch = out[r0:r1, c0:c1]
        patch[bg_mask] = texture[bg_mask]
        out[r0:r1, c0:c1] = patch
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    if shift_type == "pong_clutter_contrast":
        r0 = int(kw.get("rows_start", 14))
        r1 = int(kw.get("rows_end", 78))
        bg_val = int(kw.get("bg_value", 87))
        bg_tol = int(kw.get("bg_tol", 4))
        c_min = float(kw.get("clutter_min", 165.0))
        c_max = float(kw.get("clutter_max", 225.0))
        offset = float(kw.get("invert_offset", 245.0))
        scale = float(kw.get("invert_scale", 0.90))

        out = np.clip(offset - scale * f.astype(np.float32), 0.0, 255.0)
        bg_mask = np.abs(f[r0:r1].astype(np.int16) - bg_val) <= bg_tol
        texture = _smooth_checker_clutter(r1 - r0, f.shape[1], px, py, c_min, c_max)
        patch = out[r0:r1]
        patch[bg_mask] = texture[bg_mask]
        out[r0:r1] = patch
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    if shift_type == "pong_flip_clutter":
        r0 = int(kw.get("flip_rows_start", 14))
        r1 = int(kw.get("flip_rows_end", 78))
        bg_val = int(kw.get("bg_value", 87))
        bg_tol = int(kw.get("bg_tol", 4))
        c_min = float(kw.get("clutter_min", 165.0))
        c_max = float(kw.get("clutter_max", 225.0))
        offset = float(kw.get("invert_offset", 245.0))
        scale = float(kw.get("invert_scale", 0.90))

        flipped = f.copy()
        flipped[r0:r1] = flipped[r0:r1][::-1]
        out = np.clip(offset - scale * flipped.astype(np.float32), 0.0, 255.0)
        bg_mask = np.abs(flipped[r0:r1].astype(np.int16) - bg_val) <= bg_tol
        texture = _smooth_checker_clutter(r1 - r0, flipped.shape[1], px, py, c_min, c_max)
        patch = out[r0:r1]
        patch[bg_mask] = texture[bg_mask]
        out[r0:r1] = patch
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    if shift_type in ("identity", "breakout_identity", "pong_identity"):
        return f.copy()

    if shift_type == "pong_rot90":
        k = int(kw.get("k", 1))
        return np.rot90(f, k=k).copy()

    raise ValueError(f"Unknown shift_type: {shift_type}")


def oracle_inverse_transform(
    frame_or_stack: np.ndarray,
    shift_type: str,
    shift_kwargs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Exact analytic inverse for pure geometric/affine shifts (ceiling evaluation only)."""
    kw = shift_kwargs or {}
    arr = np.asarray(frame_or_stack)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[None, ...]

    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        f = arr[i].astype(np.float32)
        if shift_type == "pong_flip_contrast":
            r0 = int(kw.get("flip_rows_start", 14))
            r1 = int(kw.get("flip_rows_end", 78))
            offset = float(kw.get("invert_offset", 245.0))
            scale = float(kw.get("invert_scale", 0.90))
            inv = np.clip((offset - f) / max(scale, 1e-6), 0.0, 255.0)
            inv[r0:r1] = inv[r0:r1][::-1]
            out[i] = inv.astype(arr.dtype)
        elif shift_type == "pong_rot90":
            k = int(kw.get("k", 1))
            out[i] = np.rot90(arr[i], k=-k).copy()
        else:
            raise ValueError(f"No analytic oracle inverse defined for shift_type={shift_type}")
    return out[0] if is_2d else out


def flip_pong_playfield(arr: np.ndarray, r0: int = 14, r1: int = 78) -> np.ndarray:
    """Flip the Pong playfield rows [r0:r1] vertically on [..., H, W] array or tensor."""
    if isinstance(arr, torch.Tensor):
        out = arr.clone()
        out[..., r0:r1, :] = torch.flip(out[..., r0:r1, :], dims=(-2,))
        return out
    out_np = arr.copy()
    out_np[..., r0:r1, :] = out_np[..., r0:r1, :][..., ::-1, :]
    return out_np


class VisualShiftFrameStack(gym.Wrapper):
    """Apply visual shift per-frame and stack k consecutive frames.

    Exposes parallel un-shifted stack in info['clean_obs'] when return_clean_info=True
    (for evaluation logging ONLY — never consumed by training).
    """

    def __init__(
        self,
        env: gym.Env,
        shift_type: str,
        shift_kwargs: dict[str, Any] | None = None,
        k: int = 4,
        seed: int = 0,
        return_clean_info: bool = True,
    ) -> None:
        super().__init__(env)
        self.shift_type = shift_type
        self.shift_kwargs = dict(shift_kwargs or {})
        self.k = k
        self.return_clean_info = return_clean_info
        self._rng = np.random.default_rng(seed)
        self._px = 0.0
        self._py = 0.0
        self._vx = float(self.shift_kwargs.get("drift_vx", 0.18))
        self._vy = float(self.shift_kwargs.get("drift_vy", 0.12))

        self.frames: deque[np.ndarray] = deque(maxlen=k)
        self.clean_frames: deque[np.ndarray] = deque(maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(k, shp[0], shp[1]), dtype=np.uint8
        )

    def _advance_phase(self) -> None:
        self._px += self._vx + float(self._rng.uniform(-0.04, 0.04))
        self._py += self._vy + float(self._rng.uniform(-0.04, 0.04))

    def _transform(self, clean_frame: np.ndarray) -> np.ndarray:
        return apply_shift_to_frame(
            clean_frame,
            shift_type=self.shift_type,
            px=self._px,
            py=self._py,
            shift_kwargs=self.shift_kwargs,
        )

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        clean_obs, info = self.env.reset(**kwargs)
        self._px = float(self._rng.uniform(0.0, 2.0 * np.pi / 0.16))
        self._py = float(self._rng.uniform(0.0, 2.0 * np.pi / 0.16))
        shifted = self._transform(clean_obs)
        self.frames.clear()
        self.clean_frames.clear()
        for _ in range(self.k):
            self.frames.append(shifted)
            self.clean_frames.append(clean_obs)
        info = dict(info)
        if self.return_clean_info:
            info["clean_obs"] = np.stack(self.clean_frames, axis=0)
        return np.stack(self.frames, axis=0), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clean_obs, reward, term, trunc, info = self.env.step(action)
        self._advance_phase()
        shifted = self._transform(clean_obs)
        self.frames.append(shifted)
        self.clean_frames.append(clean_obs)
        info = dict(info)
        if self.return_clean_info:
            info["clean_obs"] = np.stack(self.clean_frames, axis=0)
        return np.stack(self.frames, axis=0), reward, term, trunc, info


def make_shifted_atari_env(
    shift_type: str,
    env_id: str | None = None,
    shift_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    clip_rewards: bool = True,
    episodic_life: bool = False,
    noop_max: int = 30,
    frame_skip: int = 4,
    repeat_action_probability: float = 0.0,
    full_action_space: bool = True,
    fire_reset: bool | None = None,
    return_clean_info: bool = True,
) -> gym.Env:
    """Create standardized shifted Atari env (18-action ALE space)."""
    register_ale()
    eid = env_id or BENCHMARK_ENV_IDS[shift_type]
    kwargs: dict[str, Any] = {
        "full_action_space": full_action_space,
        "repeat_action_probability": repeat_action_probability,
    }
    kw = shift_kwargs or {}
    if kw.get("ale_mode") is not None:
        kwargs["mode"] = int(kw["ale_mode"])
    if kw.get("ale_difficulty") is not None:
        kwargs["difficulty"] = int(kw["ale_difficulty"])
    if "NoFrameskip" not in eid:
        kwargs["frameskip"] = 1
    env = gym.make(eid, **kwargs)
    env.reset(seed=seed)
    if noop_max > 0:
        env = NoopResetEnv(env, noop_max=noop_max)
    env = MaxAndSkipEnv(env, skip=frame_skip)
    if episodic_life:
        env = EpisodicLifeEnv(env)
    use_fire = ("Breakout" in eid) if fire_reset is None else fire_reset
    if use_fire:
        env = FireResetEnv(env)
    env = WarpFrame(env, width=84, height=84)
    env = ClipRewardWithRawInfo(env, clip=clip_rewards)
    env = VisualShiftFrameStack(
        env,
        shift_type=shift_type,
        shift_kwargs=shift_kwargs,
        k=4,
        seed=seed + 10_000,
        return_clean_info=return_clean_info,
    )
    return env


class TranslatedEnvWrapper(gym.ObservationWrapper):
    """Wrap a shifted Atari env with a frozen correspondence generator G_T (outputs uint8)."""

    def __init__(
        self,
        env: gym.Env,
        generator: torch.nn.Module,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(env)
        self.generator = generator.to(device).eval()
        for p in self.generator.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.observation_space = env.observation_space

    @torch.no_grad()
    def observation(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).div_(255.0).unsqueeze(0)
        if hasattr(self.generator, "translate_stack"):
            y = self.generator.translate_stack(x)
        else:
            y = self.generator(x)
        out = y.squeeze(0).clamp(0.0, 1.0).mul_(255.0).round_().byte().cpu().numpy()
        return out


class OracleEnvWrapper(gym.ObservationWrapper):
    """Wrap a shifted Atari env with the analytic oracle inverse (ceiling evaluation only)."""

    def __init__(
        self,
        env: gym.Env,
        shift_type: str,
        shift_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(env)
        self.shift_type = shift_type
        self.shift_kwargs = shift_kwargs

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return oracle_inverse_transform(obs, self.shift_type, self.shift_kwargs)
