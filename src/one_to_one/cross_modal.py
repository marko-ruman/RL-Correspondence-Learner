"""Unpaired cross-modality transfer: Raw (optionally 90-deg rotated) Pixels <-> Physics Vector.

Directly validates the thesis claim that source and target state spaces S_S and S_T can be
completely different modalities (e.g. R^d kinematic vectors vs. 4x64x64 camera pixels)
with ZERO paired (image, vector) examples and ZERO hardcoded geometric rotation layers.

Exact thesis norms are used throughout:
  - L_GAN: LSGAN adversarial losses in both vector (D_S) and pixel (D_T) spaces.
  - L_Cyc: L1 cycle-consistency losses in both spaces.
  - L_Q:   L2 (normalized MSE) action-value consistency loss on s_S -> G_S -> G_T.
  - L_M:   L2 (MSE) forward dynamics consistency loss F_S(G_T(s_{T,t}), a_t) vs G_T(s_{T,t+1}).
"""

from __future__ import annotations

import copy
import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from .evaluation.metrics import bootstrap_ci
from .utils import ensure_dir, seed_everything


# ---------------------------------------------------------------------------
# Task specifications (standard Gymnasium physics envs, zero synthetic clutter)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossModalTaskSpec:
    name: str
    env_id: str
    state_dim: int
    num_actions: int
    dim_names: tuple[str, ...]
    antisym_dims: tuple[int, ...]
    crop: tuple[int, int, int, int]  # (r0, r1, c0, c1)
    rot90_k: int
    frame_skip: int = 1
    img_size: int = 64
    stack_size: int = 2
    source_dqn_steps: int = 60_000
    source_early_stop: float = 475.0
    source_buffer_steps: int = 20_000
    target_buffer_steps: int = 15_000
    eval_episodes: int = 20
    discrete_torques: tuple[float, ...] | None = None
    # --- "Real camera" appearance model (bg_mode == "photo"); all defaults keep old tasks unchanged ---
    bg_mode: str = "none"  # "photo" = static REAL photograph behind the object + uncalibrated camera
    bg_dir: str = "data/real_backgrounds"
    cam_tilt_deg: float = 0.0  # extra random camera roll on top of rot90_k*90 (uncalibrated extrinsics)
    cam_scale_jitter: float = 0.0
    cam_shift_px: float = 0.0
    bg_lo: float = 0.08  # photo intensity range after robust stretch (dim scene, bright object)
    bg_hi: float = 0.55
    obj_level: float = 0.92
    blur_sigma_max: float = 0.0  # per-scene lens defocus
    noise_sigma: float = 0.0  # per-frame sensor noise (intensity units in [0,1])
    gain_jitter: float = 0.0  # per-EPISODE global exposure change (+-)
    # Optional target physics mismatch (F_T != F_S) for cross-physics sim-to-real
    target_gravity: float | None = None
    target_mass: float | None = None
    target_length: float | None = None


TASK_SPECS: dict[str, CrossModalTaskSpec] = {
    "cartpole_rot90": CrossModalTaskSpec(
        name="cartpole_rot90",
        env_id="CartPole-v1",
        state_dim=4,
        num_actions=2,
        dim_names=("x", "x_dot", "theta", "theta_dot"),
        antisym_dims=(2, 3),
        crop=(130, 350, 140, 460),
        rot90_k=1,
        frame_skip=2,
        source_dqn_steps=60_000,
        source_early_stop=475.0,
        source_buffer_steps=20_000,
        target_buffer_steps=15_000,
        eval_episodes=20,
    ),
    "pendulum_rot90": CrossModalTaskSpec(
        name="pendulum_rot90",
        env_id="Pendulum-v1",
        state_dim=3,
        num_actions=5,
        dim_names=("cos_theta", "sin_theta", "theta_dot"),
        antisym_dims=(1, 2),
        crop=(100, 400, 100, 400),
        rot90_k=1,
        frame_skip=1,
        source_dqn_steps=80_000,
        source_early_stop=-220.0,
        source_buffer_steps=20_000,
        target_buffer_steps=15_000,
        eval_episodes=20,
        discrete_torques=(-2.0, -1.0, 0.0, 1.0, 2.0),
    ),
    # Same frozen vector Q_S / F_S as pendulum_rot90, but the target is a *real-photo camera*:
    # a real natural photograph behind the pendulum, unknown camera roll (90 deg +- tilt), zoom,
    # shift, lens blur and sensor noise. Different seed == different photo & different camera pose.
    "pendulum_realcam": CrossModalTaskSpec(
        name="pendulum_realcam",
        env_id="Pendulum-v1",
        state_dim=3,
        num_actions=5,
        dim_names=("cos_theta", "sin_theta", "theta_dot"),
        antisym_dims=(1, 2),
        crop=(100, 400, 100, 400),
        rot90_k=1,
        frame_skip=1,
        source_dqn_steps=80_000,
        source_early_stop=-220.0,
        source_buffer_steps=20_000,
        target_buffer_steps=15_000,
        eval_episodes=20,
        discrete_torques=(-2.0, -1.0, 0.0, 1.0, 2.0),
        bg_mode="photo",
        cam_tilt_deg=12.0,
        cam_scale_jitter=0.10,
        cam_shift_px=3.0,
        blur_sigma_max=0.8,
        noise_sigma=0.02,
        gain_jitter=0.0,
    ),
    # Harder: additionally a different global exposure every episode (lighting drift).
    "pendulum_realcam_hard": CrossModalTaskSpec(
        name="pendulum_realcam_hard",
        env_id="Pendulum-v1",
        state_dim=3,
        num_actions=5,
        dim_names=("cos_theta", "sin_theta", "theta_dot"),
        antisym_dims=(1, 2),
        crop=(100, 400, 100, 400),
        rot90_k=1,
        frame_skip=1,
        source_dqn_steps=80_000,
        source_early_stop=-220.0,
        source_buffer_steps=20_000,
        target_buffer_steps=15_000,
        eval_episodes=20,
        discrete_torques=(-2.0, -1.0, 0.0, 1.0, 2.0),
        bg_mode="photo",
        cam_tilt_deg=12.0,
        cam_scale_jitter=0.10,
        cam_shift_px=3.0,
        blur_sigma_max=0.8,
        noise_sigma=0.03,
        gain_jitter=0.15,
    ),
    # Cross-physics sim-to-real (F_T != F_S): heavier/shorter pendulum under stronger gravity
    # (+10% gravity, +10% mass, -5% length -> +16% grav accel, ~5x higher 1-step F_S error) + real-photo camera.
    "pendulum_diffphys_realcam": CrossModalTaskSpec(
        name="pendulum_diffphys_realcam",
        env_id="Pendulum-v1",
        state_dim=3,
        num_actions=5,
        dim_names=("cos_theta", "sin_theta", "theta_dot"),
        antisym_dims=(1, 2),
        crop=(100, 400, 100, 400),
        rot90_k=1,
        frame_skip=1,
        source_dqn_steps=80_000,
        source_early_stop=-220.0,
        source_buffer_steps=20_000,
        target_buffer_steps=15_000,
        eval_episodes=20,
        discrete_torques=(-2.0, -1.0, 0.0, 1.0, 2.0),
        bg_mode="photo",
        cam_tilt_deg=12.0,
        cam_scale_jitter=0.10,
        cam_shift_px=3.0,
        blur_sigma_max=0.8,
        noise_sigma=0.02,
        gain_jitter=0.0,
        target_gravity=11.0,
        target_mass=1.10,
        target_length=0.95,
    ),
}


def _step_with_skip(
    env: gym.Env, spec: CrossModalTaskSpec, action: int
) -> tuple[np.ndarray, float, bool, bool]:
    if spec.discrete_torques is not None:
        env_action: Any = np.array([spec.discrete_torques[int(action)]], dtype=np.float32)
    else:
        env_action = int(action)
    tot_r = 0.0
    term = False
    trunc = False
    obs: Any = None
    for _ in range(max(1, spec.frame_skip)):
        obs, r, t, tr, _ = env.step(env_action)
        tot_r += float(r)
        term = term or bool(t)
        trunc = trunc or bool(tr)
        if term or trunc:
            break
    return np.asarray(obs, dtype=np.float32), tot_r, term, trunc


def get_task_spec(task_name: str) -> CrossModalTaskSpec:
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown cross-modal task {task_name!r}; expected one of {sorted(TASK_SPECS)}")
    return TASK_SPECS[task_name]


# ---------------------------------------------------------------------------
# Environment returning BOTH physics vector s_S and rotated pixel stack s_T
# ---------------------------------------------------------------------------


def list_background_photos(bg_dir: str | Path) -> list[Path]:
    p = Path(bg_dir)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    files = sorted([*p.glob("*.jpg"), *p.glob("*.jpeg"), *p.glob("*.png")])
    if not files:
        raise FileNotFoundError(
            f"No real background photos in {p}. Run: python scripts/08_fetch_real_backgrounds.py"
        )
    return files


class RealCameraScene:
    """A fixed 'room + camera': one real photograph + an uncalibrated camera pose.

    Everything is drawn from `scene_seed` ONLY, so the training data (M_T), the held-out probe
    and the closed-loop evaluation of the same seed see the very same camera. None of these
    parameters is ever shown to the method (no labels, no paired data, no hardcoded layer).
    """

    def __init__(self, spec: CrossModalTaskSpec, scene_seed: int) -> None:
        self.spec = spec
        rng = np.random.default_rng(10_000 + int(scene_seed))
        files = list_background_photos(spec.bg_dir)
        self.photo_path = files[int(scene_seed) % len(files)]
        img = cv2.imread(str(self.photo_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Could not read {self.photo_path}")
        h, w = img.shape
        side = int(min(h, w) * rng.uniform(0.7, 1.0))
        r0 = int(rng.integers(0, h - side + 1))
        c0 = int(rng.integers(0, w - side + 1))
        crop = img[r0 : r0 + side, c0 : c0 + side]
        n = spec.img_size
        bg = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        lo, hi = np.percentile(bg, [2.0, 98.0])
        bg = np.clip((bg - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
        bg = spec.bg_lo + (spec.bg_hi - spec.bg_lo) * bg

        tilt = float(rng.uniform(-spec.cam_tilt_deg, spec.cam_tilt_deg))
        scale = 1.0 + float(rng.uniform(-spec.cam_scale_jitter, spec.cam_scale_jitter))
        shift = rng.uniform(-spec.cam_shift_px, spec.cam_shift_px, size=2)
        ctr = ((n - 1) / 2.0, (n - 1) / 2.0)
        # cv2 angle > 0 is counter-clockwise, i.e. the same sense as np.rot90(k=1)
        M = cv2.getRotationMatrix2D(ctr, 90.0 * (spec.rot90_k % 4) + tilt, scale)
        M[:, 2] += shift
        self.M = M
        self.tilt_deg = tilt
        self.scale = scale
        self.blur_sigma = float(rng.uniform(0.0, spec.blur_sigma_max))
        self.bg_warped = cv2.warpAffine(
            bg, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

    def render(self, alpha: np.ndarray, gain: float, noise_rng: np.random.Generator) -> np.ndarray:
        n = self.spec.img_size
        a = cv2.warpAffine(
            alpha, self.M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        comp = self.bg_warped * (1.0 - a) + self.spec.obj_level * a
        comp = comp * float(gain)
        if self.blur_sigma > 0.1:
            comp = cv2.GaussianBlur(comp, (0, 0), self.blur_sigma)
        if self.spec.noise_sigma > 0.0:
            comp = comp + noise_rng.normal(0.0, self.spec.noise_sigma, size=comp.shape)
        return np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8)


class CrossModalEnv:
    """Standard Gymnasium physics env exposing vector state and camera pixels."""

    def __init__(self, spec: CrossModalTaskSpec, seed: int = 0, scene_seed: int | None = None) -> None:
        self.spec = spec
        self.env = gym.make(spec.env_id, render_mode="rgb_array")
        if spec.target_gravity is not None:
            self.env.unwrapped.g = float(spec.target_gravity)
        if spec.target_mass is not None:
            self.env.unwrapped.m = float(spec.target_mass)
        if spec.target_length is not None:
            self.env.unwrapped.l = float(spec.target_length)
        self._frames: deque[np.ndarray] = deque(maxlen=spec.stack_size)
        self._seed = int(seed)
        self.scene: RealCameraScene | None = None
        self._gain = 1.0
        self._noise_rng = np.random.default_rng(int(seed) + 31_337)
        if spec.bg_mode == "photo":
            self.scene = RealCameraScene(spec, int(seed if scene_seed is None else scene_seed))

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        r0, r1, c0, c1 = self.spec.crop
        patch = rgb[r0:r1, c0:c1]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        inv = 255 - gray  # white background -> 0, dark cart/pole/pendulum -> bright foreground
        if self.scene is not None:
            mask = (inv > 25).astype(np.float32)
            alpha = cv2.resize(
                mask, (self.spec.img_size, self.spec.img_size), interpolation=cv2.INTER_AREA
            )
            return self.scene.render(np.clip(alpha, 0.0, 1.0), self._gain, self._noise_rng)
        small = cv2.resize(inv, (self.spec.img_size, self.spec.img_size), interpolation=cv2.INTER_AREA)
        if self.spec.rot90_k % 4 != 0:
            small = np.rot90(small, k=self.spec.rot90_k).copy()
        return small.astype(np.uint8)

    def _render_frame(self) -> np.ndarray:
        if self.spec.discrete_torques is not None and hasattr(self.env.unwrapped, "last_u"):
            # Remove Pendulum's rendered red torque-arrow UI overlay so pixels reflect pure physics
            self.env.unwrapped.last_u = None
        rgb = self.env.render()
        if rgb is None:
            raise RuntimeError(f"rgb_array render returned None for {self.spec.env_id}")
        return self._preprocess(rgb)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        use_seed = self._seed if seed is None else int(seed)
        vec, _ = self.env.reset(seed=use_seed)
        if self.scene is not None:
            g = self.spec.gain_jitter
            self._gain = 1.0 + (float(self._noise_rng.uniform(-g, g)) if g > 0 else 0.0)
        frame = self._render_frame()
        self._frames.clear()
        for _ in range(self.spec.stack_size):
            self._frames.append(frame)
        return np.asarray(vec, dtype=np.float32), np.stack(self._frames, axis=0)

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, float, bool, bool]:
        vec, reward, term, trunc = _step_with_skip(self.env, self.spec, action)
        frame = self._render_frame()
        self._frames.append(frame)
        return vec, np.stack(self._frames, axis=0), reward, term, trunc

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# Compact source Q_S and forward world model F_S in standardized vector space
# ---------------------------------------------------------------------------


class VectorQNetwork(nn.Module):
    def __init__(self, state_dim: int, num_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class VectorWorldModel(nn.Module):
    """Residual forward dynamics F_S(s_norm, a) -> next s_norm."""

    def __init__(self, state_dim: int, num_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.net = nn.Sequential(
            nn.Linear(state_dim + num_actions, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, state_dim),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if a.ndim == 1:
            a_oh = F.one_hot(a.long(), num_classes=self.num_actions).to(s.dtype)
        else:
            a_oh = a.to(s.dtype)
        return s + self.net(torch.cat([s, a_oh], dim=-1))


class _VectorReplay:
    def __init__(self, capacity: int, state_dim: int) -> None:
        self.cap = int(capacity)
        self.s = np.zeros((self.cap, state_dim), dtype=np.float32)
        self.sn = np.zeros((self.cap, state_dim), dtype=np.float32)
        self.a = np.zeros(self.cap, dtype=np.int64)
        self.r = np.zeros(self.cap, dtype=np.float32)
        self.d = np.zeros(self.cap, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s: np.ndarray, a: int, r: float, sn: np.ndarray, done: bool) -> None:
        i = self.ptr
        self.s[i] = s
        self.a[i] = int(a)
        self.r[i] = float(r)
        self.sn[i] = sn
        self.d[i] = 1.0 if done else 0.0
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.sn[idx], self.d[idx]


def _eval_vector_q(
    spec: CrossModalTaskSpec,
    q_net: VectorQNetwork,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    device: torch.device,
    episodes: int = 10,
    seed: int = 50_000,
) -> float:
    env = gym.make(spec.env_id)
    rets = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_r = 0.0
        while not done:
            z = (np.asarray(obs, dtype=np.float32) - s_mean) / s_std
            with torch.no_grad():
                a = int(q_net(torch.as_tensor(z, device=device).unsqueeze(0)).argmax(dim=1).item())
            obs, r, term, trunc = _step_with_skip(env, spec, a)
            ep_r += r
            done = bool(term or trunc)
        rets.append(ep_r)
    env.close()
    return float(np.mean(rets))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-8)


def ensure_source_bundle(
    spec: CrossModalTaskSpec,
    source_dir: str | Path,
    device: torch.device | str = "cpu",
    seed: int = 0,
    dqn_steps_override: int | None = None,
    buffer_steps_override: int | None = None,
) -> dict[str, Any]:
    """Train & cache standardized source Q_S, F_S, and unpaired M_S buffer."""
    out = ensure_dir(source_dir)
    bundle_path = out / "source_bundle.pt"
    if bundle_path.exists():
        return torch.load(bundle_path, map_location=device, weights_only=False)

    dev = torch.device(device)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    # 1. Estimate normalization stats from initial random interaction (no pixel rendering needed)
    raw_env = gym.make(spec.env_id)
    init_states = []
    obs, _ = raw_env.reset(seed=seed)
    for _ in range(5_000):
        a = int(rng.integers(spec.num_actions))
        obs, _, term, trunc = _step_with_skip(raw_env, spec, a)
        init_states.append(obs)
        if term or trunc:
            obs, _ = raw_env.reset()
    arr_init = np.stack(init_states, axis=0)
    s_mean = arr_init.mean(axis=0).astype(np.float32)
    s_std = np.maximum(arr_init.std(axis=0), 1e-3).astype(np.float32)

    # 2. Train Double-DQN Q_S in standardized vector space
    dqn_steps = int(dqn_steps_override or spec.source_dqn_steps)
    q_net = VectorQNetwork(spec.state_dim, spec.num_actions).to(dev)
    q_tgt = copy.deepcopy(q_net).eval()
    opt_q = torch.optim.Adam(q_net.parameters(), lr=1e-3)
    buf = _VectorReplay(50_000, spec.state_dim)

    obs, _ = raw_env.reset(seed=seed + 1)
    best_ret = -1e9
    best_q_state = copy.deepcopy(q_net.state_dict())
    consec_hits = 0
    eps_decay = max(1, dqn_steps // 2)
    eval_every = max(2_000, dqn_steps // 10)
    updates = 0

    for step in range(1, dqn_steps + 1):
        eps = max(0.03, 1.0 - step / eps_decay)
        if rng.random() < eps:
            a = int(rng.integers(spec.num_actions))
        else:
            z = (np.asarray(obs, dtype=np.float32) - s_mean) / s_std
            with torch.no_grad():
                a = int(q_net(torch.as_tensor(z, device=dev).unsqueeze(0)).argmax(dim=1).item())
        nxt, r, term, trunc = _step_with_skip(raw_env, spec, a)
        done = bool(term or trunc)
        # For CartPole/Pendulum, only true termination kills bootstrap
        buf.push((obs - s_mean) / s_std, a, r, (nxt - s_mean) / s_std, bool(term))
        obs = nxt if not done else raw_env.reset()[0]

        if step >= 1_000 and step % 2 == 0 and buf.size >= 128:
            bs, ba, br, bsn, bd = buf.sample(128, rng)
            ts = torch.as_tensor(bs, device=dev)
            ta = torch.as_tensor(ba, device=dev)
            tr = torch.as_tensor(br, device=dev)
            tsn = torch.as_tensor(bsn, device=dev)
            td = torch.as_tensor(bd, device=dev)

            q_sa = q_net(ts).gather(1, ta.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                na = q_net(tsn).argmax(dim=1, keepdim=True)
                qn = q_tgt(tsn).gather(1, na).squeeze(1)
                tgt = tr + 0.99 * (1.0 - td) * qn
            loss = F.smooth_l1_loss(q_sa, tgt)
            opt_q.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            opt_q.step()
            updates += 1
            if updates % 200 == 0:
                q_tgt.load_state_dict(q_net.state_dict())

        if step % eval_every == 0 or step == dqn_steps:
            ev = _eval_vector_q(spec, q_net, s_mean, s_std, dev, episodes=10, seed=50_000)
            print(f"[source Q_S/{spec.name}] step {step:6d}/{dqn_steps} | eval={ev:7.2f} | eps={eps:.2f}", flush=True)
            if ev >= best_ret:
                best_ret = ev
                best_q_state = copy.deepcopy(q_net.state_dict())
            if ev >= spec.source_early_stop and step >= dqn_steps // 3:
                consec_hits += 1
                if consec_hits >= 2:
                    break
            else:
                consec_hits = 0

    q_net.load_state_dict(best_q_state)
    q_net.eval()

    # 3. Collect 100% random unpaired source buffer M_S (matched to M_T's deployment-independent support)
    n_ms = int(buffer_steps_override or spec.source_buffer_steps)
    ms_s = np.zeros((n_ms, spec.state_dim), dtype=np.float32)
    ms_a = np.zeros(n_ms, dtype=np.int64)
    ms_sn = np.zeros((n_ms, spec.state_dim), dtype=np.float32)
    ms_term = np.zeros(n_ms, dtype=bool)
    obs, _ = raw_env.reset(seed=seed + 101)
    for i in range(n_ms):
        a = int(rng.integers(spec.num_actions))
        nxt, _, term, trunc = _step_with_skip(raw_env, spec, a)
        ms_s[i] = obs
        ms_a[i] = a
        ms_sn[i] = nxt
        ms_term[i] = bool(term or trunc)
        obs = nxt if not (term or trunc) else raw_env.reset()[0]

    # Collect extra eps=0.20 expert transitions ONLY to train F_S accurately on wider rollout states
    n_exp = 5_000 if buffer_steps_override is None else min(5_000, n_ms)
    exp_s = np.zeros((n_exp, spec.state_dim), dtype=np.float32)
    exp_a = np.zeros(n_exp, dtype=np.int64)
    exp_sn = np.zeros((n_exp, spec.state_dim), dtype=np.float32)
    exp_term = np.zeros(n_exp, dtype=bool)
    obs, _ = raw_env.reset(seed=seed + 202)
    for i in range(n_exp):
        if rng.random() < 0.20:
            a = int(rng.integers(spec.num_actions))
        else:
            z = (np.asarray(obs, dtype=np.float32) - s_mean) / s_std
            with torch.no_grad():
                a = int(q_net(torch.as_tensor(z, device=dev).unsqueeze(0)).argmax(dim=1).item())
        nxt, _, term, trunc = _step_with_skip(raw_env, spec, a)
        exp_s[i] = obs
        exp_a[i] = a
        exp_sn[i] = nxt
        exp_term[i] = bool(term or trunc)
        obs = nxt if not (term or trunc) else raw_env.reset()[0]
    raw_env.close()

    # Keep Q_S's training (s_mean, s_std) directly so Q_S(z) is exact
    ms_s_norm = ((ms_s - s_mean) / s_std).astype(np.float32)
    ms_sn_norm = ((ms_sn - s_mean) / s_std).astype(np.float32)
    exp_s_norm = ((exp_s - s_mean) / s_std).astype(np.float32)
    exp_sn_norm = ((exp_sn - s_mean) / s_std).astype(np.float32)
    wm_s_all = np.concatenate([ms_s_norm, exp_s_norm], axis=0)
    wm_a_all = np.concatenate([ms_a, exp_a], axis=0)
    wm_sn_all = np.concatenate([ms_sn_norm, exp_sn_norm], axis=0)
    wm_term_all = np.concatenate([ms_term, exp_term], axis=0)
    non_term = ~wm_term_all
    s_nt = wm_s_all[non_term]
    a_nt = wm_a_all[non_term]
    sn_nt = wm_sn_all[non_term]

    # 4. Train residual forward world model F_S in standardized space
    split = int(0.9 * len(s_nt))
    tr_s, tr_a, tr_sn = s_nt[:split], a_nt[:split], sn_nt[:split]
    va_s, va_a, va_sn = s_nt[split:], a_nt[split:], sn_nt[split:]

    wm = VectorWorldModel(spec.state_dim, spec.num_actions).to(dev)
    opt_wm = torch.optim.AdamW(wm.parameters(), lr=2e-3, weight_decay=1e-5)
    for ep in range(40):
        perm = rng.permutation(len(tr_s))
        for start in range(0, len(tr_s), 256):
            idx = perm[start : start + 256]
            ts = torch.as_tensor(tr_s[idx], device=dev)
            ta = torch.as_tensor(tr_a[idx], device=dev)
            tsn = torch.as_tensor(tr_sn[idx], device=dev)
            pred = wm(ts, ta)
            loss = F.mse_loss(pred, tsn)
            opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            opt_wm.step()
    wm.eval()
    with torch.no_grad():
        va_pred = wm(torch.as_tensor(va_s, device=dev), torch.as_tensor(va_a, device=dev)).cpu().numpy()
    wm_r2_per_dim = _r2_score(va_sn, va_pred)
    wm_r2 = float(np.mean(wm_r2_per_dim))
    oracle_ret = _eval_vector_q(spec, q_net, s_mean, s_std, dev, episodes=spec.eval_episodes, seed=60_000)
    print(f"[source F_S/{spec.name}] held-out R2={wm_r2:.5f} per_dim={np.round(wm_r2_per_dim, 4)} | oracle_ret={oracle_ret:.2f}", flush=True)

    bundle = {
        "task_name": spec.name,
        "state_dim": spec.state_dim,
        "num_actions": spec.num_actions,
        "s_mean": s_mean,
        "s_std": s_std,
        "q_state": q_net.state_dict(),
        "wm_state": wm.state_dict(),
        "oracle_return": oracle_ret,
        "wm_r2": wm_r2,
        "wm_r2_per_dim": wm_r2_per_dim.tolist(),
        "ms_s_norm": ms_s_norm,
        "ms_a": ms_a,
        "ms_sn_norm": ms_sn_norm,
        "ms_term": ms_term,
    }
    torch.save(bundle, bundle_path)
    return bundle


# ---------------------------------------------------------------------------
# Target pixel buffer M_T (strictly NO vector labels used in training!)
# ---------------------------------------------------------------------------


def collect_target_pixel_data(
    spec: CrossModalTaskSpec,
    out_path: str | Path,
    seed: int = 0,
    steps_override: int | None = None,
    probe_steps: int = 500,
) -> Path:
    """Collect random pixel transitions M_T (plus separate held-out eval probe for R^2)."""
    p = Path(out_path)
    if p.exists():
        return p
    ensure_dir(p.parent)
    n_steps = int(steps_override or spec.target_buffer_steps)
    rng = np.random.default_rng(seed + 1000)
    env = CrossModalEnv(spec, seed=seed, scene_seed=seed)

    frames = np.zeros((n_steps, spec.img_size, spec.img_size), dtype=np.uint8)
    actions = np.zeros(n_steps, dtype=np.int64)
    dones = np.zeros(n_steps, dtype=bool)
    ep_starts = np.zeros(n_steps, dtype=bool)
    term_next_frames: dict[int, np.ndarray] = {}

    _, pix = env.reset(seed=seed)
    ep_start = True
    t0 = time.time()
    for i in range(n_steps):
        a = int(rng.integers(spec.num_actions))
        _, next_pix, _, term, trunc = env.step(a)
        done = bool(term or trunc)
        frames[i] = pix[-1]
        actions[i] = a
        dones[i] = done
        ep_starts[i] = ep_start
        if done:
            term_next_frames[i] = next_pix[-1].copy()
            _, pix = env.reset(seed=seed + i + 1)
            ep_start = True
        else:
            pix = next_pix
            ep_start = False

    # Separate held-out evaluation probe (NEVER seen by training or val checkpoint selection!)
    probe_pix = np.zeros((probe_steps, spec.stack_size, spec.img_size, spec.img_size), dtype=np.uint8)
    probe_vec = np.zeros((probe_steps, spec.state_dim), dtype=np.float32)
    vec, pix = env.reset(seed=seed + 77_000)
    for i in range(probe_steps):
        a = int(rng.integers(spec.num_actions))
        vec, pix, _, term, trunc = env.step(a)
        probe_pix[i] = pix
        probe_vec[i] = vec
        if term or trunc:
            vec, pix = env.reset(seed=seed + 77_001 + i)
    env.close()

    term_keys = np.array(sorted(term_next_frames.keys()), dtype=np.int64)
    term_vals = (
        np.stack([term_next_frames[int(k)] for k in term_keys], axis=0)
        if len(term_keys) > 0
        else np.zeros((0, spec.img_size, spec.img_size), dtype=np.uint8)
    )
    np.savez_compressed(
        p,
        frames=frames,
        actions=actions,
        dones=dones,
        ep_starts=ep_starts,
        term_keys=term_keys,
        term_vals=term_vals,
        probe_pix=probe_pix,
        probe_vec=probe_vec,
    )
    print(f"[M_T/{spec.name}/s{seed}] Saved {n_steps} pixel transitions -> {p} ({time.time() - t0:.1f}s)", flush=True)
    return p


class _PixelStackDataset:
    """Disjoint chronological train/val sampler for [4, 64, 64] target pixel transitions."""

    def __init__(self, npz_path: str | Path, stack_size: int = 4, val_fraction: float = 0.10) -> None:
        data = np.load(npz_path)
        self.frames: np.ndarray = data["frames"]
        self.actions: np.ndarray = data["actions"]
        self.dones: np.ndarray = data["dones"]
        self.ep_starts: np.ndarray = data["ep_starts"]
        self.stack_size = int(stack_size)
        self.n = len(self.frames)

        # Non-terminal indices only for clean dynamics equivalence F_S(G_T(s_t), a_t) = G_T(s_{t+1})
        valid = np.arange(0, max(0, self.n - 1), dtype=np.int64)
        valid = valid[~self.dones[valid]]
        n_val = max(1, int(round(len(valid) * val_fraction))) if len(valid) >= 20 else 0
        split = len(valid) - n_val
        self.train_idx = valid[: max(1, split - stack_size)]
        self.val_idx = valid[split:] if n_val > 0 else valid[:1]

    def _get_stack(self, idx: int) -> np.ndarray:
        out = np.empty((self.stack_size, *self.frames.shape[1:]), dtype=np.uint8)
        cur = int(idx)
        hit = False
        for k in range(self.stack_size - 1, -1, -1):
            out[k] = self.frames[cur]
            if hit or self.ep_starts[cur] or cur == 0:
                hit = True
                for m in range(k - 1, -1, -1):
                    out[m] = self.frames[cur]
                break
            prev = cur - 1
            if self.dones[prev]:
                hit = True
                for m in range(k - 1, -1, -1):
                    out[m] = self.frames[cur]
                break
            cur = prev
        return out

    def sample(self, batch_size: int, split: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pool = self.train_idx if split == "train" else self.val_idx
        idxs = rng.choice(pool, size=batch_size, replace=len(pool) < batch_size)
        s_list, sn_list = [], []
        for idx in idxs:
            i = int(idx)
            s_i = self._get_stack(i)
            sn_i = np.empty_like(s_i)
            sn_i[:-1] = s_i[1:]
            sn_i[-1] = self.frames[i + 1]
            s_list.append(s_i)
            sn_list.append(sn_i)
        return np.stack(s_list, axis=0), self.actions[idxs].copy(), np.stack(sn_list, axis=0)


# ---------------------------------------------------------------------------
# Cross-modality generators & discriminators (zero hardcoded geometric layers!)
# ---------------------------------------------------------------------------


def _gn(c: int) -> nn.GroupNorm:
    g = min(8, c)
    while c % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, c)


class PixelToVectorEncoder(nn.Module):
    """G_T: [B, 4, 64, 64] -> [B, d] standardized physics vector."""

    def __init__(self, in_channels: int = 4, state_dim: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),  # 32x32
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 16x16
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 8x8
            _gn(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 4x4
            _gn(256),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, state_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class VectorToPixelDecoder(nn.Module):
    """G_S: [B, d] -> [B, 4, 64, 64] camera pixel stack in [0, 1]."""

    def __init__(self, state_dim: int = 4, out_channels: int = 4) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256 * 4 * 4),
            nn.SiLU(inplace=True),
        )

        def _up_block(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(ci, co, 3, padding=1),
                _gn(co),
                nn.SiLU(inplace=True),
            )

        self.dec = nn.Sequential(
            _up_block(256, 128),  # 8x8
            _up_block(128, 64),  # 16x16
            _up_block(64, 32),  # 32x32
            _up_block(32, 32),  # 64x64
            nn.Conv2d(32, out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.shape[0], 256, 4, 4)
        return self.dec(h)


class VectorDiscriminator(nn.Module):
    """D_S: spectral-normalized MLP discriminator in source vector space."""

    def __init__(self, state_dim: int = 4, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(state_dim, hidden)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden, hidden)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden, 1)),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class PixelPatchDiscriminator(nn.Module):
    """D_T: spectral-normalized PatchGAN discriminator in target pixel space."""

    def __init__(self, in_channels: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, 32, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(32, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 1, 3, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Trainer (exact thesis norms: L1 L_Cyc, L2 L_Q, L2 L_M)
# ---------------------------------------------------------------------------


@dataclass
class CrossModalTrainConfig:
    task_name: str
    method: str = "full"  # cyclegan | q_only | m_only | full
    seed: int = 0
    total_steps: int = 4_000
    batch_size: int = 64
    lr_g: float = 3e-4
    lr_d: float = 2e-4
    ema_decay: float = 0.995
    lambda_cyc_s: float = 5.0
    lambda_cyc_t: float = 25.0
    lambda_coral: float = 25.0
    lambda_q: float = 5.0
    lambda_m: float = 25.0
    cyc_warmup_start: int = 400
    cyc_warmup_steps: int = 800
    q_warmup_start: int = 600
    q_warmup_steps: int = 800
    eval_every: int = 500
    log_every: int = 500
    grad_clip: float = 5.0

    @property
    def eff_lambda_q(self) -> float:
        return self.lambda_q if self.method in ("q_only", "full") else 0.0

    @property
    def eff_lambda_m(self) -> float:
        return self.lambda_m if self.method in ("m_only", "full") else 0.0


class CrossModalTrainer:
    def __init__(
        self,
        spec: CrossModalTaskSpec,
        cfg: CrossModalTrainConfig,
        source_bundle: dict[str, Any],
        target_npz: str | Path,
        out_dir: str | Path,
        device: torch.device | str = "cpu",
    ) -> None:
        if cfg.method not in ("cyclegan", "q_only", "m_only", "full"):
            raise ValueError(f"Unknown method={cfg.method!r}")
        self.spec = spec
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dir = ensure_dir(out_dir)
        seed_everything(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)

        # Unpaired source vector pool (90/10 chronological train/val split)
        ms_s = np.asarray(source_bundle["ms_s_norm"], dtype=np.float32)
        split = max(1, int(0.9 * len(ms_s)))
        self.s_train = ms_s[:split]
        self.s_val = ms_s[split:] if split < len(ms_s) else ms_s[:1]
        s_tr_t = torch.as_tensor(self.s_train, dtype=torch.float32, device=self.device)
        self.s_mu = s_tr_t.mean(dim=0)
        if s_tr_t.shape[0] > 1:
            self.s_cov = torch.cov(s_tr_t.T)
        else:
            self.s_cov = torch.eye(spec.state_dim, device=self.device)
        self.s_mean = np.asarray(source_bundle["s_mean"], dtype=np.float32)
        self.s_std = np.asarray(source_bundle["s_std"], dtype=np.float32)
        ms_sn = np.asarray(source_bundle["ms_sn_norm"], dtype=np.float32)
        ms_term = np.asarray(source_bundle["ms_term"], dtype=bool)
        nt = ~ms_term
        if np.any(nt):
            self.delta_var = float(max(np.mean((ms_sn[nt] - ms_s[nt]) ** 2), 1e-4))
        else:
            self.delta_var = 1.0

        # Strictly frozen source Q_S and F_S
        self.q_net = VectorQNetwork(spec.state_dim, spec.num_actions).to(self.device)
        self.q_net.load_state_dict(source_bundle["q_state"])
        self.q_net.eval()
        for p in self.q_net.parameters():
            p.requires_grad_(False)

        self.wm = VectorWorldModel(spec.state_dim, spec.num_actions).to(self.device)
        self.wm.load_state_dict(source_bundle["wm_state"])
        self.wm.eval()
        for p in self.wm.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            sample_s = torch.as_tensor(self.s_val[: min(512, len(self.s_val))], device=self.device)
            self.q_var = float(max(self.q_net(sample_s).var().item(), 1e-2))

        self.target_ds = _PixelStackDataset(target_npz, stack_size=spec.stack_size, val_fraction=0.10)

        self.G_T = PixelToVectorEncoder(spec.stack_size, spec.state_dim).to(self.device)
        self.G_S = VectorToPixelDecoder(spec.state_dim, spec.stack_size).to(self.device)
        self.D_S = VectorDiscriminator(spec.state_dim).to(self.device)
        self.D_T = PixelPatchDiscriminator(spec.stack_size).to(self.device)
        self.G_T_ema = copy.deepcopy(self.G_T).eval()
        for p in self.G_T_ema.parameters():
            p.requires_grad_(False)

        self.opt_G = torch.optim.Adam(
            list(self.G_T.parameters()) + list(self.G_S.parameters()), lr=cfg.lr_g, betas=(0.5, 0.999)
        )
        self.opt_D = torch.optim.Adam(
            list(self.D_S.parameters()) + list(self.D_T.parameters()), lr=cfg.lr_d, betas=(0.5, 0.999)
        )
        self.sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_G, T_max=max(1, cfg.total_steps))
        self.sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_D, T_max=max(1, cfg.total_steps))
        self.best_val_score = float("inf")
        self.best_val_step = -1

    def _current_lambda_q(self, step: int) -> float:
        base = self.cfg.eff_lambda_q
        if base <= 0.0:
            return 0.0
        if step < self.cfg.q_warmup_start:
            return 0.0
        if self.cfg.q_warmup_steps <= 0:
            return base
        frac = min(1.0, (step - self.cfg.q_warmup_start) / self.cfg.q_warmup_steps)
        return base * frac

    def _update_ema(self) -> None:
        d = self.cfg.ema_decay
        with torch.no_grad():
            for pe, p in zip(self.G_T_ema.parameters(), self.G_T.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)

    def _sample_s(self, batch_size: int, split: str) -> torch.Tensor:
        pool = self.s_train if split == "train" else self.s_val
        idx = self.rng.integers(0, len(pool), size=batch_size)
        return torch.as_tensor(pool[idx], dtype=torch.float32, device=self.device)

    def train_step(self, step: int) -> dict[str, float]:
        self.G_T.train()
        self.G_S.train()
        self.D_S.train()
        self.D_T.train()

        s_s = self._sample_s(self.cfg.batch_size, "train")
        x_np, a_np, xn_np = self.target_ds.sample(self.cfg.batch_size, "train", self.rng)
        x_t = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).div_(255.0)
        a_t = torch.as_tensor(a_np, dtype=torch.long, device=self.device)
        xn_t = torch.as_tensor(xn_np, dtype=torch.float32, device=self.device).div_(255.0)

        # ---- Discriminators (LSGAN) ----
        with torch.no_grad():
            fake_s = self.G_T(x_t)
            fake_t = self.G_S(s_s)
        d_s_loss = 0.5 * (
            torch.mean((self.D_S(s_s) - 1.0) ** 2) + torch.mean(self.D_S(fake_s) ** 2)
        )
        d_t_loss = 0.5 * (
            torch.mean((self.D_T(x_t) - 1.0) ** 2) + torch.mean(self.D_T(fake_t) ** 2)
        )
        loss_d = d_s_loss + d_t_loss
        self.opt_D.zero_grad(set_to_none=True)
        loss_d.backward()
        if self.cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(list(self.D_S.parameters()) + list(self.D_T.parameters()), self.cfg.grad_clip)
        self.opt_D.step()

        # ---- Generators (Exact thesis norms: L1 L_Cyc, L2 L_Q, L2 L_M) ----
        cyc_w = (
            1.0
            if self.cfg.cyc_warmup_steps <= 0
            else min(1.0, max(0.0, (step - self.cfg.cyc_warmup_start) / self.cfg.cyc_warmup_steps))
        )
        z_from_t = self.G_T(x_t)
        x_from_s = self.G_S(s_s)
        rec_s = self.G_T(x_from_s)
        rec_t = self.G_S(z_from_t.detach() if step < self.cfg.cyc_warmup_start else z_from_t)

        loss_gan = torch.mean((self.D_S(z_from_t) - 1.0) ** 2) + torch.mean((self.D_T(x_from_s) - 1.0) ** 2)
        if z_from_t.shape[0] > 1:
            loss_coral = F.mse_loss(z_from_t.mean(dim=0), self.s_mu) + F.mse_loss(
                torch.cov(z_from_t.T), self.s_cov
            )
        else:
            loss_coral = z_from_t.new_tensor(0.0)
        loss_cyc_s = F.l1_loss(rec_s, s_s)
        loss_cyc_t = F.l1_loss(rec_t, x_t) + 10.0 * F.mse_loss(rec_t, x_t)

        cur_lq = self._current_lambda_q(step)
        if cur_lq > 0.0:
            q_orig = self.q_net(s_s)
            q_rec = self.q_net(rec_s)
            loss_q = F.mse_loss(q_rec, q_orig) / self.q_var
        else:
            loss_q = s_s.new_tensor(0.0)

        cur_lm = self.cfg.eff_lambda_m
        if cur_lm > 0.0:
            z_next_from_t = self.G_T(xn_t)
            z_next_pred = self.wm(z_from_t, a_t)
            loss_m = F.mse_loss(z_next_pred, z_next_from_t) / self.delta_var
        else:
            loss_m = s_s.new_tensor(0.0)

        loss_g = (
            loss_gan
            + self.cfg.lambda_coral * loss_coral
            + (self.cfg.lambda_cyc_s * cyc_w) * loss_cyc_s
            + self.cfg.lambda_cyc_t * loss_cyc_t
            + cur_lq * loss_q
            + cur_lm * loss_m
        )
        self.opt_G.zero_grad(set_to_none=True)
        loss_g.backward()
        if self.cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(list(self.G_T.parameters()) + list(self.G_S.parameters()), self.cfg.grad_clip)
        self.opt_G.step()
        self._update_ema()
        self.sched_G.step()
        self.sched_D.step()

        return {
            "loss_g": float(loss_g.item()),
            "loss_d": float(loss_d.item()),
            "loss_cyc_s": float(loss_cyc_s.item()),
            "loss_cyc_t": float(loss_cyc_t.item()),
            "loss_q": float(loss_q.item()),
            "loss_m": float(loss_m.item()),
        }

    @torch.no_grad()
    def evaluate_unsupervised(self) -> dict[str, float]:
        self.G_T_ema.eval()
        self.G_S.eval()
        s_v = self._sample_s(128, "val")
        x_np, a_np, xn_np = self.target_ds.sample(128, "val", self.rng)
        x_v = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).div_(255.0)
        a_v = torch.as_tensor(a_np, dtype=torch.long, device=self.device)
        xn_v = torch.as_tensor(xn_np, dtype=torch.float32, device=self.device).div_(255.0)

        z_t = self.G_T_ema(x_v)
        zn_t = self.G_T_ema(xn_v)
        rec_s = self.G_T_ema(self.G_S(s_v))
        rec_t = self.G_S(z_t)

        cyc_s = float(F.l1_loss(rec_s, s_v).item())
        cyc_t = float((F.l1_loss(rec_t, x_v) + 10.0 * F.mse_loss(rec_t, x_v)).item())
        val_q = float((F.mse_loss(self.q_net(rec_s), self.q_net(s_v)) / self.q_var).item())
        val_m = float((F.mse_loss(self.wm(z_t, a_v), zn_t) / self.delta_var).item())
        score = (
            cyc_s
            + 2.0 * cyc_t
            + (1.0 * val_q if self.cfg.eff_lambda_q > 0 else 0.0)
            + (2.0 * val_m if self.cfg.eff_lambda_m > 0 else 0.0)
        )
        return {"cyc_s": cyc_s, "cyc_t": cyc_t, "val_q": val_q, "val_m": val_m, "val_score": score}

    def save_checkpoint(self, path: Path, step: int) -> None:
        torch.save(
            {
                "step": step,
                "cfg": asdict(self.cfg),
                "best_val_score": self.best_val_score,
                "G_T_ema": self.G_T_ema.state_dict(),
                "G_S": self.G_S.state_dict(),
            },
            path,
        )

    def run(self) -> dict[str, Any]:
        burn_in = min(
            self.cfg.total_steps,
            max(
                self.cfg.total_steps // 3,
                self.cfg.cyc_warmup_start + self.cfg.cyc_warmup_steps,
                self.cfg.q_warmup_start + self.cfg.q_warmup_steps if self.cfg.eff_lambda_q > 0 else 0,
            ),
        )
        t0 = time.time()
        for step in range(1, self.cfg.total_steps + 1):
            stats = self.train_step(step)
            if step == 1 or step % self.cfg.log_every == 0 or step == self.cfg.total_steps:
                print(
                    f"[{self.spec.name}/{self.cfg.method}/s{self.cfg.seed}] "
                    f"step {step:5d}/{self.cfg.total_steps} | "
                    f"G={stats['loss_g']:.3f} D={stats['loss_d']:.3f} "
                    f"cs={stats['loss_cyc_s']:.3f} ct={stats['loss_cyc_t']:.3f} "
                    f"q={stats['loss_q']:.3f} m={stats['loss_m']:.3f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
            if step % self.cfg.eval_every == 0 or step == self.cfg.total_steps:
                vs = self.evaluate_unsupervised()
                if step >= burn_in and vs["val_score"] < self.best_val_score:
                    self.best_val_score = vs["val_score"]
                    self.best_val_step = step
                    self.save_checkpoint(self.out_dir / "best_unsup.pt", step)

        if not (self.out_dir / "best_unsup.pt").exists():
            self.save_checkpoint(self.out_dir / "best_unsup.pt", self.cfg.total_steps)
            self.best_val_step = self.cfg.total_steps
        return {"best_val_score": self.best_val_score, "best_val_step": self.best_val_step, "elapsed_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Held-out zero-shot evaluation + hidden-state R^2 + diagnostic scatter PNG
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_cross_modal(
    spec: CrossModalTaskSpec,
    ckpt_path: str | Path,
    source_bundle: dict[str, Any],
    target_npz: str | Path,
    device: torch.device | str = "cpu",
    seed: int = 0,
    save_plot: Path | None = None,
) -> dict[str, Any]:
    dev = torch.device(device)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    G_T = PixelToVectorEncoder(spec.stack_size, spec.state_dim).to(dev)
    G_T.load_state_dict(ck["G_T_ema"])
    G_T.eval()
    G_S = VectorToPixelDecoder(spec.state_dim, spec.stack_size).to(dev)
    G_S.load_state_dict(ck["G_S"])
    G_S.eval()

    q_net = VectorQNetwork(spec.state_dim, spec.num_actions).to(dev)
    q_net.load_state_dict(source_bundle["q_state"])
    q_net.eval()

    s_mean = np.asarray(source_bundle["s_mean"], dtype=np.float32)
    s_std = np.asarray(source_bundle["s_std"], dtype=np.float32)

    # 1. Hidden physical state recovery R^2 on held-out eval probe
    data = np.load(target_npz)
    probe_pix = data["probe_pix"]
    probe_vec = data["probe_vec"]
    probe_true_norm = (probe_vec - s_mean) / s_std

    preds = []
    recs = []
    for start in range(0, len(probe_pix), 64):
        x = torch.as_tensor(probe_pix[start : start + 64], dtype=torch.float32, device=dev).div_(255.0)
        z = G_T(x)
        preds.append(z.cpu().numpy())
        if start == 0 and save_plot is not None:
            recs.append(G_S(z[:4]).cpu().numpy())
    pred_norm = np.concatenate(preds, axis=0)
    r2_per_dim = _r2_score(probe_true_norm, pred_norm)
    mean_r2 = float(np.mean(r2_per_dim))

    corrs = []
    for d in range(spec.state_dim):
        p_d, t_d = pred_norm[:, d], probe_true_norm[:, d]
        if np.std(p_d) < 1e-6 or np.std(t_d) < 1e-6:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(p_d, t_d)[0, 1]))
    orient_acc = float(np.mean([1.0 if corrs[d] > 0.25 else 0.0 for d in spec.antisym_dims]))

    # 2. Zero-shot control return: a* = argmax_a Q_S(G_T(pix_obs), a)
    env = CrossModalEnv(spec, seed=seed + 90_000, scene_seed=seed)
    returns = []
    for ep in range(spec.eval_episodes):
        _, pix = env.reset(seed=seed + 90_000 + ep)
        done = False
        ep_r = 0.0
        while not done:
            x = torch.as_tensor(pix, dtype=torch.float32, device=dev).div_(255.0).unsqueeze(0)
            z = G_T(x)
            a = int(q_net(z).argmax(dim=1).item())
            _, pix, r, term, trunc = env.step(a)
            ep_r += r
            done = bool(term or trunc)
        returns.append(ep_r)
    env.close()

    if save_plot is not None and recs:
        ensure_dir(save_plot.parent)
        n_cols = spec.state_dim + 2
        fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.2))
        axes[0].imshow(probe_pix[0, -1], cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("Target Camera s_T" if spec.bg_mode == "photo" else "Target s_T (rot90)")
        axes[0].axis("off")
        axes[1].imshow(np.clip(recs[0][0, -1], 0.0, 1.0), cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Cycle G_S(G_T(s_T))")
        axes[1].axis("off")
        for d in range(spec.state_dim):
            ax = axes[2 + d]
            ax.scatter(probe_true_norm[:, d], pred_norm[:, d], s=8, alpha=0.45)
            lo = float(min(probe_true_norm[:, d].min(), pred_norm[:, d].min()))
            hi = float(max(probe_true_norm[:, d].max(), pred_norm[:, d].max()))
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
            ax.set_title(f"{spec.dim_names[d]} (R²={r2_per_dim[d]:.2f})")
            ax.set_xlabel("True (norm)")
            if d == 0:
                ax.set_ylabel("G_T(s_T)")
        fig.suptitle(
            f"{spec.name} | {ck['cfg']['method']} (s{seed}) | ret={np.mean(returns):.1f} | R²={mean_r2:.3f}"
        )
        fig.tight_layout()
        fig.savefig(save_plot, dpi=140)
        plt.close(fig)

    res = {
        "task_name": spec.name,
        "method": ck["cfg"]["method"],
        "seed": seed,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": [float(r) for r in returns],
        "mean_r2": mean_r2,
        "r2_per_dim": {spec.dim_names[d]: float(r2_per_dim[d]) for d in range(spec.state_dim)},
        "corr_per_dim": {spec.dim_names[d]: float(corrs[d]) for d in range(spec.state_dim)},
        "orientation_accuracy": orient_acc,
        "best_val_step": int(ck.get("step", -1)),
        "oracle_return": float(source_bundle["oracle_return"]),
        "wm_r2": float(source_bundle["wm_r2"]),
    }
    return res


def aggregate_cross_modal_reports(root_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Aggregate all finished cross-modal eval.json files into IQM [95% CI] report."""
    root = Path(root_dir)
    out = ensure_dir(out_dir)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in sorted(root.glob("*/*/*/eval.json")):
        parts = p.parts
        task, method = parts[-4], parts[-3]
        d = json.loads(p.read_text(encoding="utf-8"))
        grouped.setdefault((task, method), []).append(d)

    summary: dict[str, Any] = {}
    lines = ["# Cross-Modality Transfer Report (Raw 90°-Rotated Pixels → Physics Vector)", ""]
    tasks = sorted({t for t, _ in grouped.keys()})
    for task in tasks:
        lines.append(f"## {task}")
        lines.append("")
        oracle = None
        wm_r2 = None
        for m in ("cyclegan", "q_only", "m_only", "full"):
            if (task, m) in grouped and grouped[(task, m)]:
                oracle = grouped[(task, m)][0].get("oracle_return")
                wm_r2 = grouped[(task, m)][0].get("wm_r2")
                break
        if oracle is not None:
            lines.append(f"- Source oracle return: **{oracle:.2f}** | Source `F_S` held-out $R^2$: **{wm_r2:.4f}**")
            lines.append("")
        lines.append("| Method | n | Zero-Shot Return IQM [95% CI] | Mean Return | State $R^2$ | Orient Acc |")
        lines.append("|---|---:|---|---:|---:|---:|")
        summary[task] = {}
        for m in ("cyclegan", "q_only", "m_only", "full"):
            rows = grouped.get((task, m), [])
            if not rows:
                continue
            rets = [r["mean_return"] for r in rows]
            r2s = [r["mean_r2"] for r in rows]
            orients = [r["orientation_accuracy"] for r in rows]
            ci = bootstrap_ci(rets, stat_fn="iqm", seed=0)
            summary[task][m] = {
                "n": len(rows),
                "return_iqm": ci,
                "return_mean": float(np.mean(rets)),
                "r2_mean": float(np.mean(r2s)),
                "orient_mean": float(np.mean(orients)),
                "per_seed": [{"seed": r["seed"], "ret": r["mean_return"], "r2": r["mean_r2"], "orient": r["orientation_accuracy"]} for r in rows],
            }
            lines.append(
                f"| `{m}` | {len(rows)} | {ci['estimate']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}] "
                f"| {np.mean(rets):.2f} | {np.mean(r2s):.3f} | {100.0 * np.mean(orients):.0f}% |"
            )
        lines.append("")

    (out / "cross_modal_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "cross_modal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
