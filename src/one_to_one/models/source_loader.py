"""Self-contained loader for ~/N-to-1 checkpoints (Q_S, F_S, M_S) and replay sampling.

Kept self-contained so 1-to-1 has zero runtime import dependency on ~/N-to-1.
All source checkpoints are treated strictly as read-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Nature CNN Q-Network & Replay Buffer (exact parity with ~/N-to-1)
# ---------------------------------------------------------------------------


class NatureQNetwork(nn.Module):
    """Mnih et al. (2015) CNN Q-network with optional Dueling head."""

    def __init__(self, in_channels: int = 4, num_actions: int = 18, dueling: bool = False) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_actions = num_actions
        self.dueling = dueling

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        if dueling:
            self.val_head = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(inplace=True), nn.Linear(512, 1))
            self.adv_head = nn.Sequential(
                nn.Linear(3136, 512), nn.ReLU(inplace=True), nn.Linear(512, num_actions)
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3136, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, num_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        feats = self.conv(x).flatten(1)
        if self.dueling:
            v = self.val_head(feats)
            a = self.adv_head(feats)
            return v + (a - a.mean(dim=1, keepdim=True))
        return self.fc(feats)

    @torch.no_grad()
    def act(self, state: np.ndarray, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> int:
        if epsilon > 0.0:
            r = rng.random() if rng is not None else np.random.random()
            if r < epsilon:
                if rng is not None:
                    return int(rng.integers(self.num_actions))
                return int(np.random.randint(self.num_actions))
        device = next(self.parameters()).device
        t = torch.as_tensor(state, device=device).unsqueeze(0)
        q = self.forward(t)
        return int(q.argmax(dim=1).item())


class AtariReplayBuffer:
    """Memory-efficient uint8 frame buffer compatible with ~/N-to-1 replay*.npz archives."""

    def __init__(
        self,
        capacity: int = 250_000,
        frame_shape: tuple[int, int] = (84, 84),
        stack_size: int = 4,
    ) -> None:
        self.capacity = int(capacity)
        self.frame_shape = frame_shape
        self.stack_size = stack_size

        self.frames = np.zeros((self.capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.raw_rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=bool)
        self.ep_starts = np.zeros(self.capacity, dtype=bool)
        self.terminal_next_frames: dict[int, np.ndarray] = {}

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        raw_reward: float | None = None,
        ep_start: bool = False,
    ) -> None:
        idx = self.ptr
        self.frames[idx] = obs[-1]
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.raw_rewards[idx] = float(reward if raw_reward is None else raw_reward)
        self.dones[idx] = bool(done)
        self.ep_starts[idx] = bool(ep_start)

        if done:
            self.terminal_next_frames[idx] = next_obs[-1].copy()
        else:
            self.terminal_next_frames.pop(idx, None)

        next_idx = (idx + 1) % self.capacity
        if self.size == self.capacity:
            self.ep_starts[next_idx] = True

        self.ptr = next_idx
        self.size = min(self.size + 1, self.capacity)

    def _get_stack(self, idx: int) -> np.ndarray:
        stack = np.empty((self.stack_size, *self.frame_shape), dtype=np.uint8)
        cur = idx
        hit_start = False
        for k in range(self.stack_size - 1, -1, -1):
            stack[k] = self.frames[cur]
            if hit_start or self.ep_starts[cur] or (cur == 0 and self.size < self.capacity):
                hit_start = True
                for m in range(k - 1, -1, -1):
                    stack[m] = self.frames[cur]
                break
            prev = (cur - 1) % self.capacity
            if self.dones[prev]:
                hit_start = True
                for m in range(k - 1, -1, -1):
                    stack[m] = self.frames[cur]
                break
            cur = prev
        return stack

    def _get_next_frame(self, idx: int, curr_stack: np.ndarray) -> np.ndarray:
        if self.dones[idx]:
            return self.terminal_next_frames.get(idx, curr_stack[-1])
        return self.frames[(idx + 1) % self.capacity]

    def _get_next_stack(self, idx: int, curr_stack: np.ndarray) -> np.ndarray:
        nf = self._get_next_frame(idx, curr_stack)
        out = np.empty_like(curr_stack)
        out[:-1] = curr_stack[1:]
        out[-1] = nf
        return out

    def sample_indices(
        self,
        idxs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (s [B,4,H,W], a [B], r [B], next_frame [B,1,H,W], done [B])."""
        s_list = []
        nf_list = []
        for i in idxs:
            idx = int(i)
            s_i = self._get_stack(idx)
            s_list.append(s_i)
            nf_list.append(self._get_next_frame(idx, s_i))
        return (
            np.stack(s_list, axis=0),
            self.actions[idxs].copy(),
            self.rewards[idxs].copy(),
            np.stack(nf_list, axis=0)[:, None, :, :],
            self.dones[idxs].copy(),
        )

    def sample(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.size < 2:
            raise ValueError("Replay buffer needs at least 2 transitions to sample")
        r_gen = rng if rng is not None else np.random.default_rng()
        valid_hi = self.size - 1 if self.size < self.capacity else self.capacity
        idxs = r_gen.integers(0, valid_hi, size=batch_size)
        if self.size == self.capacity:
            bad = idxs == ((self.ptr - 1) % self.capacity)
            while np.any(bad):
                idxs[bad] = r_gen.integers(0, valid_hi, size=int(np.sum(bad)))
                bad = (idxs == ((self.ptr - 1) % self.capacity)) & (~self.dones[idxs])

        s = np.stack([self._get_stack(int(i)) for i in idxs], axis=0)
        s_next = np.stack([self._get_next_stack(int(i), s[k]) for k, i in enumerate(idxs)], axis=0)
        return (
            s,
            self.actions[idxs].copy(),
            self.rewards[idxs].copy(),
            s_next,
            self.dones[idxs].copy(),
        )

    def sample_n_step(
        self,
        batch_size: int,
        n_step: int = 3,
        gamma: float = 0.99,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if n_step <= 1:
            s, a, r, sn, d = self.sample(batch_size, rng=rng)
            return s, a, r, sn, d, np.full(batch_size, gamma, dtype=np.float32)

        if self.size < n_step + 1:
            raise ValueError(f"Replay buffer size {self.size} too small for n_step={n_step}")
        r_gen = rng if rng is not None else np.random.default_rng()

        if self.size < self.capacity:
            valid_hi = self.size - n_step
            idxs = r_gen.integers(0, valid_hi, size=batch_size)
        else:
            cap = self.capacity
            idxs = r_gen.integers(0, cap, size=batch_size)
            bad = ((idxs - self.ptr) % cap < self.stack_size) | (((self.ptr - 1 - idxs) % cap) < n_step)
            while np.any(bad):
                idxs[bad] = r_gen.integers(0, cap, size=int(np.sum(bad)))
                bad = ((idxs - self.ptr) % cap < self.stack_size) | (((self.ptr - 1 - idxs) % cap) < n_step)

        s_list, sn_list = [], []
        act_out = np.empty(batch_size, dtype=np.int64)
        rew_out = np.empty(batch_size, dtype=np.float32)
        done_out = np.empty(batch_size, dtype=bool)
        gamma_out = np.empty(batch_size, dtype=np.float32)

        cap = self.capacity
        for b, start_idx in enumerate(idxs):
            i0 = int(start_idx)
            s_i = self._get_stack(i0)
            s_list.append(s_i)
            act_out[b] = self.actions[i0]

            r_acc = 0.0
            disc = 1.0
            done_n = False
            last_idx = i0
            for k in range(n_step):
                cur = (i0 + k) % cap
                r_acc += disc * float(self.rewards[cur])
                disc *= gamma
                last_idx = cur
                if self.dones[cur]:
                    done_n = True
                    break

            s_last = s_i if last_idx == i0 else self._get_stack(last_idx)
            sn_list.append(self._get_next_stack(last_idx, s_last))
            rew_out[b] = r_acc
            done_out[b] = done_n
            gamma_out[b] = disc

        return (
            np.stack(s_list, axis=0),
            act_out,
            rew_out,
            np.stack(sn_list, axis=0),
            done_out,
            gamma_out,
        )

    def save(self, path: str | Path, max_transitions: int | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.size < self.capacity:
            order = np.arange(self.size, dtype=np.int64)
        else:
            order = (np.arange(self.capacity, dtype=np.int64) + self.ptr) % self.capacity

        if max_transitions is not None and len(order) > max_transitions:
            order = order[-int(max_transitions) :]

        n = len(order)
        ep_starts_out = self.ep_starts[order].copy()
        if n > 0:
            ep_starts_out[0] = True

        dones_out = self.dones[order].copy()
        term_keys_list, term_vals_list = [], []
        for new_i, old_i in enumerate(order):
            if dones_out[new_i] and int(old_i) in self.terminal_next_frames:
                term_keys_list.append(new_i)
                term_vals_list.append(self.terminal_next_frames[int(old_i)])

        term_keys = np.array(term_keys_list, dtype=np.int64)
        term_vals = (
            np.stack(term_vals_list, axis=0)
            if len(term_vals_list) > 0
            else np.zeros((0, *self.frame_shape), dtype=np.uint8)
        )
        np.savez_compressed(
            p,
            frames=self.frames[order],
            actions=self.actions[order],
            rewards=self.rewards[order],
            raw_rewards=self.raw_rewards[order],
            dones=dones_out,
            ep_starts=ep_starts_out,
            term_keys=term_keys,
            term_vals=term_vals,
            ptr=np.array([0], dtype=np.int64),
            size=np.array([n], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None) -> "AtariReplayBuffer":
        data = np.load(path)
        n = int(data["size"][0])
        cap = max(n, capacity or n)
        buf = cls(capacity=cap, frame_shape=tuple(data["frames"].shape[1:]))
        buf.frames[:n] = data["frames"]
        buf.actions[:n] = data["actions"]
        buf.rewards[:n] = data["rewards"]
        buf.raw_rewards[:n] = data["raw_rewards"]
        buf.dones[:n] = data["dones"]
        buf.ep_starts[:n] = data["ep_starts"]
        for k, v in zip(data["term_keys"], data["term_vals"]):
            buf.terminal_next_frames[int(k)] = v
        buf.size = n
        buf.ptr = int(data["ptr"][0]) % cap
        return buf


class DoubleDQNAgent:
    """Double DQN trainer matching ~/N-to-1 hyperparameters."""

    def __init__(
        self,
        num_actions: int = 18,
        gamma: float = 0.99,
        lr: float = 1e-4,
        batch_size: int = 32,
        target_update_freq: int = 250,
        double_dqn: bool = True,
        dueling: bool = False,
        n_step: int = 3,
        loss_type: str = "mse",
        adam_eps: float = 1e-8,
        grad_clip: float = 10.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        self.n_step = n_step
        self.loss_type = loss_type
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.online_net = NatureQNetwork(4, num_actions, dueling=dueling).to(self.device)
        self.target_net = NatureQNetwork(4, num_actions, dueling=dueling).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr, eps=adam_eps)
        self.updates = 0
        self.last_mean_q = 0.0

    def load_online_from_q(self, q_path: str | Path) -> None:
        q_net = load_frozen_q_network(q_path, device=self.device)
        self.online_net.load_state_dict(q_net.state_dict())
        self.target_net.load_state_dict(q_net.state_dict())
        for p in self.online_net.parameters():
            p.requires_grad_(True)
        self.online_net.train()
        self.target_net.eval()

    def update_step(self, buffer: AtariReplayBuffer, rng: np.random.Generator | None = None) -> float:
        if self.n_step > 1:
            s, a, r, s_next, done, gamma_n = buffer.sample_n_step(
                self.batch_size, n_step=self.n_step, gamma=self.gamma, rng=rng
            )
            g_t = torch.as_tensor(gamma_n, dtype=torch.float32, device=self.device)
        else:
            s, a, r, s_next, done = buffer.sample(self.batch_size, rng=rng)
            g_t = torch.full((self.batch_size,), self.gamma, dtype=torch.float32, device=self.device)

        s_t = torch.as_tensor(s, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.long, device=self.device)
        r_t = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        sn_t = torch.as_tensor(s_next, device=self.device)
        d_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        self.online_net.train()
        q_sa = self.online_net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                best_next_a = self.online_net(sn_t).argmax(dim=1, keepdim=True)
                q_next = self.target_net(sn_t).gather(1, best_next_a).squeeze(1)
            else:
                q_next = self.target_net(sn_t).max(dim=1).values
            target = r_t + g_t * (1.0 - d_t) * q_next

        loss = F.mse_loss(q_sa, target) if self.loss_type == "mse" else F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.updates += 1
        self.last_mean_q = float(q_sa.detach().mean().item())
        if self.updates % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "num_actions": self.num_actions,
                "dueling": self.online_net.dueling,
                "updates": self.updates,
                "extra": extra or {},
            },
            p,
        )


# ---------------------------------------------------------------------------
# Residual U-Net Atari World Model (exact parity with ~/N-to-1)
# ---------------------------------------------------------------------------


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class FiLMResBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int | None = None, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * channels) if cond_dim is not None else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=1)
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return x + h


class BottleneckSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.num_heads = num_heads if (channels % num_heads == 0) else 1
        self.head_dim = channels // self.num_heads
        self.norm = nn.GroupNorm(g, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, n).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class AtariWorldModel(nn.Module):
    """Exact copy of ~/N-to-1 FiLM Residual U-Net Atari World Model."""

    def __init__(
        self,
        num_actions: int = 18,
        base_channels: int = 32,
        cond_dim: int = 128,
        reward_mode: Literal["categorical_3", "symlog_twohot"] = "categorical_3",
        num_symlog_bins: int = 41,
        symlog_range: float = 10.0,
        name: str = "H",
        use_coord_conv: bool = False,
        use_bottleneck_attn: bool = False,
        multiscale_reward_head: bool = False,
        reward_logit_offset: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.base_channels = base_channels
        self.cond_dim = cond_dim
        self.reward_mode = reward_mode
        self.name = name
        self.use_coord_conv = bool(use_coord_conv)
        self.use_bottleneck_attn = bool(use_bottleneck_attn)
        self.multiscale_reward_head = bool(multiscale_reward_head)
        self.reward_logit_offset: tuple[float, ...] | None = (
            tuple(float(v) for v in reward_logit_offset) if reward_logit_offset is not None else None
        )

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6
        self.act_embed = nn.Sequential(
            nn.Embedding(num_actions, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        in_ch = 6 if self.use_coord_conv else 4
        self.enc_in = nn.Conv2d(in_ch, c1, kernel_size=3, padding=1)
        if self.use_coord_conv:
            ys = torch.linspace(-1.0, 1.0, 84)
            xs = torch.linspace(-1.0, 1.0, 84)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([yy, xx], dim=0).unsqueeze(0))
        self.enc1 = FiLMResBlock(c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc2 = FiLMResBlock(c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc3 = FiLMResBlock(c3, cond_dim)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)

        self.mid1 = FiLMResBlock(c4, cond_dim)
        self.mid_attn = BottleneckSelfAttention(c4, num_heads=4) if self.use_bottleneck_attn else None
        self.mid2 = FiLMResBlock(c4, cond_dim)

        self.dec3_proj = nn.Conv2d(c4 + c3, c3, kernel_size=3, padding=1)
        self.dec3 = FiLMResBlock(c3, cond_dim)
        self.dec2_proj = nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1)
        self.dec2 = FiLMResBlock(c2, cond_dim)
        self.dec1_proj = nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1)
        self.dec1 = FiLMResBlock(c1, cond_dim)

        self.frame_head = nn.Conv2d(c1, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.frame_head.weight)
        nn.init.zeros_(self.frame_head.bias)

        if self.multiscale_reward_head:
            head_in = 2 * (c4 + c2 + c1) + 3 + cond_dim
            rew_hidden, done_hidden = 192, 96
        else:
            head_in = c4 * 2 + cond_dim
            rew_hidden, done_hidden = 128, 64

        if reward_mode == "categorical_3":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, rew_hidden), nn.SiLU(), nn.Linear(rew_hidden, 3)
            )
            self.register_buffer("symlog_bins", torch.empty(0))
        elif reward_mode == "symlog_twohot":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, rew_hidden), nn.SiLU(), nn.Linear(rew_hidden, num_symlog_bins)
            )
            self.register_buffer("symlog_bins", torch.linspace(-symlog_range, symlog_range, num_symlog_bins))
        else:
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")

        self.done_head = nn.Sequential(
            nn.Linear(head_in, done_hidden), nn.SiLU(), nn.Linear(done_hidden, 1)
        )

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        if state.dtype == torch.uint8:
            return state.float().div_(255.0)
        return state.float()

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, clamp_output: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self._normalize_state(state)
        cond = self.act_embed(action.long())

        enc_x = s
        if self.use_coord_conv:
            grid = self.coord_grid.to(device=s.device, dtype=s.dtype)
            if s.shape[2:] != grid.shape[2:]:
                grid = F.interpolate(grid, size=s.shape[2:], mode="bilinear", align_corners=True)
            enc_x = torch.cat([s, grid.expand(s.shape[0], -1, -1, -1)], dim=1)

        h1 = self.enc1(self.enc_in(enc_x), cond)
        h2 = self.enc2(self.down1(h1), cond)
        h3 = self.enc3(self.down2(h2), cond)
        z = self.down3(h3)
        z = self.mid1(z, cond)
        if self.mid_attn is not None:
            z = self.mid_attn(z)
        z = self.mid2(z, cond)

        u3 = F.interpolate(z, size=h3.shape[2:], mode="nearest")
        u3 = self.dec3(self.dec3_proj(torch.cat([u3, h3], dim=1)), cond)
        u2 = F.interpolate(u3, size=h2.shape[2:], mode="nearest")
        u2 = self.dec2(self.dec2_proj(torch.cat([u2, h2], dim=1)), cond)
        u1 = F.interpolate(u2, size=h1.shape[2:], mode="nearest")
        u1 = self.dec1(self.dec1_proj(torch.cat([u1, h1], dim=1)), cond)

        delta_f = self.frame_head(u1)
        next_frame = s[:, -1:] + delta_f

        z_avg, z_max = z.mean(dim=(2, 3)), z.amax(dim=(2, 3))
        if self.multiscale_reward_head:
            delta_abs = delta_f.abs()
            delta_stats = torch.cat(
                [delta_abs.mean(dim=(2, 3)), delta_abs.amax(dim=(2, 3)), delta_f.mean(dim=(2, 3))],
                dim=1,
            )
            feat = torch.cat(
                [
                    z_avg,
                    z_max,
                    u2.mean(dim=(2, 3)),
                    u2.amax(dim=(2, 3)),
                    u1.mean(dim=(2, 3)),
                    u1.amax(dim=(2, 3)),
                    delta_stats,
                    cond,
                ],
                dim=1,
            )
        else:
            feat = torch.cat([z_avg, z_max, cond], dim=1)

        reward_logits = self.reward_head(feat)
        done_logit = self.done_head(feat).squeeze(1)

        if clamp_output:
            next_frame = torch.clamp(next_frame, 0.0, 1.0)
        return next_frame, reward_logits, done_logit


# ---------------------------------------------------------------------------
# Frozen loaders with strict verification
# ---------------------------------------------------------------------------


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def load_frozen_q_network(path: str | Path, device: str | torch.device = "cpu") -> NatureQNetwork:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = NatureQNetwork(
        in_channels=4,
        num_actions=int(ckpt.get("num_actions", 18)),
        dueling=bool(ckpt.get("dueling", False)),
    ).to(device)
    net.load_state_dict(ckpt["online_state_dict"])
    return freeze_module(net)  # type: ignore[return-value]


def load_frozen_world_model(path: str | Path, device: str | torch.device = "cpu") -> AtariWorldModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = AtariWorldModel(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return freeze_module(model)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Chronological train/val replay sampler with optional explore mixing (Ablation B)
# ---------------------------------------------------------------------------


class MixedReplaySampler:
    """Samples non-overlapping chronological train/val transitions from replay buffer(s).

    Only non-terminal transitions are indexed for dynamics-loss consistency.
    Supports optional exploratory buffer mixing (Ablation B: Novotný Q3).
    """

    def __init__(
        self,
        primary: AtariReplayBuffer,
        explore: AtariReplayBuffer | None = None,
        explore_prob: float = 0.0,
        val_fraction: float = 0.10,
        non_terminal_only: bool = True,
    ) -> None:
        self.primary = primary
        self.explore = explore
        self.explore_prob = float(explore_prob) if explore is not None else 0.0
        self.val_fraction = float(val_fraction)
        self.non_terminal_only = non_terminal_only

        self.primary_train_idx, self.primary_val_idx = self._split_indices(primary)
        if explore is not None:
            self.explore_train_idx, self.explore_val_idx = self._split_indices(explore)
        else:
            self.explore_train_idx = np.empty(0, dtype=np.int64)
            self.explore_val_idx = np.empty(0, dtype=np.int64)

    def _split_indices(self, buf: AtariReplayBuffer) -> tuple[np.ndarray, np.ndarray]:
        valid_hi = buf.size - 1 if buf.size < buf.capacity else buf.capacity - 1
        all_idx = np.arange(0, max(valid_hi, 0), dtype=np.int64)
        if self.non_terminal_only and len(all_idx) > 0:
            all_idx = all_idx[~buf.dones[all_idx]]
        n = len(all_idx)
        n_val = max(1, int(round(n * self.val_fraction))) if n >= 10 else 0
        split = n - n_val
        # Leave a 4-frame buffer gap between train and val to prevent stack overlap
        train_end = max(1, split - 4) if n_val > 0 else split
        return all_idx[:train_end], all_idx[split:]

    def sample(
        self,
        batch_size: int,
        split: Literal["train", "val"] = "train",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_gen = rng if rng is not None else np.random.default_rng()
        p_idx = self.primary_train_idx if split == "train" else self.primary_val_idx
        e_idx = self.explore_train_idx if split == "train" else self.explore_val_idx

        if self.explore is None or self.explore_prob <= 0.0 or len(e_idx) == 0:
            chosen = r_gen.choice(p_idx, size=batch_size, replace=len(p_idx) < batch_size)
            return self.primary.sample_indices(chosen)

        n_exp = int(r_gen.binomial(batch_size, self.explore_prob))
        n_pri = batch_size - n_exp
        parts = []
        if n_pri > 0:
            c_p = r_gen.choice(p_idx, size=n_pri, replace=len(p_idx) < n_pri)
            parts.append(self.primary.sample_indices(c_p))
        if n_exp > 0:
            c_e = r_gen.choice(e_idx, size=n_exp, replace=len(e_idx) < n_exp)
            parts.append(self.explore.sample_indices(c_e))
        if len(parts) == 1:
            return parts[0]
        return tuple(np.concatenate([p[k] for p in parts], axis=0) for k in range(5))  # type: ignore[return-value]
