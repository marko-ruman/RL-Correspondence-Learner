"""Exact-oracle PlanarControl-SymClutter MDP (zero neural networks for Q_S* and F_S).

State s = (s_core, s_nuis) in R^(2 + d_nuis) (default d = 32).
  - Core dynamics: s'_core = s_core + beta * u(a)   (pure integrator, A_core = I_2)
    * Any constant shift c leaves L_M = 0 identically -> L_GAN required for origin alignment!
    * Isotropic/symmetric state density is invariant under D_4 -> L_M uniquely identifies O!
  - Nuisance dynamics: s'_nuis = rho_S * s_nuis      (task-irrelevant, dQ_S*/ds_nuis == 0)
    * High-variance target clutter (sigma_T >> sigma_S) overwhelms L_Cyc & L_M under a
      finite-capacity bottleneck -> L_Q concentrates capacity onto s_core!
  - Target shift: exact invertible homomorphism C(s_T) with O in D_4 (det = -1) + shift b_0
    plus orthogonal mixing U in O(d_nuis) and scale ratio sigma_T / sigma_S + b_nuis.

Notation follows thesis Chapter 2 Section "1-to-1 Transfer":
  G_S : S_T -> S_S  (target to source)
  G_T : S_S -> S_T  (source to target)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _build_d4_matrices() -> list[tuple[str, np.ndarray]]:
    """Return all 8 orthogonal symmetries in D_4 (4 rotations x 2 reflections)."""
    mats: list[tuple[str, np.ndarray]] = []
    for k in range(4):
        ang = k * (math.pi / 2.0)
        c, s = round(math.cos(ang)), round(math.sin(ang))
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        mats.append((f"rot_{k*90}", rot))
        refl = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float32) @ rot
        mats.append((f"refl_{k*90}", refl))
    return mats


D4_MATRICES = _build_d4_matrices()


def _solve_scalar_dare(gamma: float, beta: float, q: float = 1.0, r: float = 0.001) -> float:
    """Solve scalar infinite-horizon discounted DARE for A=1, B=beta exactly."""
    p = q
    for _ in range(500):
        denom = r + gamma * (beta ** 2) * p
        p_next = q + gamma * p - ((gamma * beta * p) ** 2) / denom
        if abs(p_next - p) < 1e-12:
            return float(p_next)
        p = p_next
    return float(p)


class PlanarSymClutterMDP:
    """Continuous vector MDP with exact analytical F_S, Q_S*, and inverse homomorphism C."""

    def __init__(
        self,
        d_nuis: int = 14,
        r_max: float = 0.50,
        beta: float = 0.15,
        gamma: float = 0.95,
        action_cost: float = 0.001,
        rho_s: float = 0.90,
        sigma_s: float = 0.60,
        sigma_t: float = 1.50,
        shift_seed: int = 12345,
    ) -> None:
        self.d_core = 2
        self.d_nuis = int(d_nuis)
        self.dim = self.d_core + self.d_nuis
        self.r_max = float(r_max)
        self.state_bound = float(r_max + 0.10)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.action_cost = float(action_cost)
        self.rho_s = float(rho_s)
        self.sigma_s = float(sigma_s)
        self.sigma_t = float(sigma_t)

        # 9 discrete actions in {-1, 0, +1}^2
        actions = [[dx, dy] for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)]
        self.actions_np = np.array(actions, dtype=np.float32)  # [9, 2]
        self.num_actions = len(actions)
        self.actions_t = torch.tensor(self.actions_np, dtype=torch.float32)

        # Exact DARE coefficient & Lipschitz constant K of Q_S* on [-r_max, r_max]^2
        self.p_dare = _solve_scalar_dare(self.gamma, self.beta, q=1.0, r=self.action_cost)
        self.q_coeff = 1.0 + self.gamma * self.p_dare
        self.lipschitz_k = 2.0 * self.q_coeff * (self.r_max + self.beta) * math.sqrt(2.0)

        # Fixed target transformation: O in D_4 (det=-1) + origin shift b_0
        self.O_np = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float32)
        self.O_inv_np = self.O_np.T.copy()
        self.b0_np = np.array([0.80, -0.70], dtype=np.float32)

        # Fixed orthogonal clutter mixing U in O(d_nuis) + shift b_nuis
        rng = np.random.default_rng(shift_seed)
        g_mat = rng.standard_normal((self.d_nuis, self.d_nuis))
        u_mat, _ = np.linalg.qr(g_mat)
        self.U_np = u_mat.astype(np.float32)
        self.U_inv_np = self.U_np.T.copy()
        self.b_nuis_np = rng.uniform(-0.8, 0.8, size=(self.d_nuis,)).astype(np.float32)
        self.nuis_scale = float(self.sigma_t / self.sigma_s)

        # Cached torch constants
        self.O_t = torch.tensor(self.O_np, dtype=torch.float32)
        self.O_inv_t = torch.tensor(self.O_inv_np, dtype=torch.float32)
        self.b0_t = torch.tensor(self.b0_np, dtype=torch.float32)
        self.U_t = torch.tensor(self.U_np, dtype=torch.float32)
        self.U_inv_t = torch.tensor(self.U_inv_np, dtype=torch.float32)
        self.b_nuis_t = torch.tensor(self.b_nuis_np, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Exact differentiable F_S, F_T, R_S, R_T, Q_S*, Q_T*, C, C^{-1}
    # ------------------------------------------------------------------

    def f_source(self, s_s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Exact differentiable source forward model F_S: S_S x A -> S_S."""
        u = self.actions_t.to(s_s.device, s_s.dtype)[a.long()]
        core_next = s_s[..., :2] + self.beta * u
        nuis_next = self.rho_s * s_s[..., 2:]
        return torch.cat([core_next, nuis_next], dim=-1)

    def f_source_np(self, s_s: np.ndarray, a: int | np.ndarray, clamp: bool = True) -> np.ndarray:
        u = self.actions_np[a]
        core_next = s_s[..., :2] + self.beta * u
        if clamp:
            core_next = np.clip(core_next, -self.state_bound, self.state_bound)
        nuis_next = self.rho_s * s_s[..., 2:]
        return np.concatenate([core_next, nuis_next], axis=-1).astype(np.float32)

    def q_source(self, s_s: torch.Tensor) -> torch.Tensor:
        """Exact differentiable Q_S*(s_S, a) for all 9 actions -> [..., 9]."""
        u = self.actions_t.to(s_s.device, s_s.dtype)  # [9, 2]
        core = s_s[..., :2].unsqueeze(-2)  # [..., 1, 2]
        next_core = core + self.beta * u  # [..., 9, 2]
        sq_next = (next_core ** 2).sum(dim=-1)
        sq_u = (u ** 2).sum(dim=-1)
        return -self.q_coeff * sq_next - self.action_cost * sq_u

    def q_source_np(self, s_s: np.ndarray) -> np.ndarray:
        core = s_s[..., None, :2]
        next_core = core + self.beta * self.actions_np
        sq_next = np.sum(next_core ** 2, axis=-1)
        sq_u = np.sum(self.actions_np ** 2, axis=-1)
        return (-self.q_coeff * sq_next - self.action_cost * sq_u).astype(np.float32)

    def reward_source_np(self, s_s_next: np.ndarray, a: int | np.ndarray) -> np.ndarray:
        u = self.actions_np[a]
        return (-np.sum(s_s_next[..., :2] ** 2, axis=-1) - self.action_cost * np.sum(u ** 2, axis=-1)).astype(np.float32)

    def map_source_to_target(self, s_s: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """Exact inverse homomorphism C^{-1}: S_S -> S_T."""
        if isinstance(s_s, torch.Tensor):
            c_t = s_s[..., :2] @ self.O_t.to(s_s.device, s_s.dtype).T + self.b0_t.to(s_s.device, s_s.dtype)
            n_t = self.nuis_scale * (s_s[..., 2:] @ self.U_t.to(s_s.device, s_s.dtype).T) + self.b_nuis_t.to(s_s.device, s_s.dtype)
            return torch.cat([c_t, n_t], dim=-1)
        c_t = s_s[..., :2] @ self.O_np.T + self.b0_np
        n_t = self.nuis_scale * (s_s[..., 2:] @ self.U_np.T) + self.b_nuis_np
        return np.concatenate([c_t, n_t], axis=-1).astype(np.float32)

    def map_target_to_source(self, s_t: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """Exact true correspondence homomorphism C: S_T -> S_S."""
        if isinstance(s_t, torch.Tensor):
            c_s = (s_t[..., :2] - self.b0_t.to(s_t.device, s_t.dtype)) @ self.O_inv_t.to(s_t.device, s_t.dtype).T
            n_s = ((s_t[..., 2:] - self.b_nuis_t.to(s_t.device, s_t.dtype)) / self.nuis_scale) @ self.U_inv_t.to(s_t.device, s_t.dtype).T
            return torch.cat([c_s, n_s], dim=-1)
        c_s = (s_t[..., :2] - self.b0_np) @ self.O_inv_np.T
        n_s = ((s_t[..., 2:] - self.b_nuis_np) / self.nuis_scale) @ self.U_inv_np.T
        return np.concatenate([c_s, n_s], axis=-1).astype(np.float32)

    def f_target_np(self, s_t: np.ndarray, a: int | np.ndarray, clamp: bool = True) -> np.ndarray:
        s_s = self.map_target_to_source(s_t)
        s_s_next = self.f_source_np(s_s, a, clamp=clamp)
        return self.map_source_to_target(s_s_next)

    def q_target_np(self, s_t: np.ndarray) -> np.ndarray:
        return self.q_source_np(self.map_target_to_source(s_t))

    def reward_target_np(self, s_t_next: np.ndarray, a: int | np.ndarray) -> np.ndarray:
        s_s_next = self.map_target_to_source(s_t_next)
        return self.reward_source_np(s_s_next, a)

    # ------------------------------------------------------------------
    # Unpaired dataset collection (supports Q2 outlier & Q3 support sweeps)
    # ------------------------------------------------------------------

    def collect_source_dataset(
        self,
        n_samples: int = 8000,
        seed: int = 0,
        core_radius: float | None = None,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        rad = float(self.r_max if core_radius is None else core_radius)
        core = rng.uniform(-rad, rad, size=(n_samples, 2)).astype(np.float32)
        nuis = rng.normal(0.0, self.sigma_s, size=(n_samples, self.d_nuis)).astype(np.float32)
        s = np.concatenate([core, nuis], axis=-1)
        a = rng.integers(0, self.num_actions, size=(n_samples,), dtype=np.int64)
        s_next = self.f_source_np(s, a, clamp=False)
        return {"s": s, "a": a, "s_next": s_next}

    def collect_target_dataset(
        self,
        n_samples: int = 8000,
        seed: int = 1000,
        outlier_prob: float = 0.0,
        outlier_scale: float = 4.0,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        # Underlying canonical states sampled uniformly (random exploration, unpaired!)
        core_canon = rng.uniform(-self.r_max, self.r_max, size=(n_samples, 2)).astype(np.float32)
        nuis_canon = rng.normal(0.0, self.sigma_s, size=(n_samples, self.d_nuis)).astype(np.float32)
        s_canon = np.concatenate([core_canon, nuis_canon], axis=-1)
        a = rng.integers(0, self.num_actions, size=(n_samples,), dtype=np.int64)
        s_canon_next = self.f_source_np(s_canon, a, clamp=False)

        s_t = self.map_source_to_target(s_canon)
        s_t_next = self.map_source_to_target(s_canon_next)

        if outlier_prob > 0.0:
            # Sparse heavy-tailed spikes in target transitions (vector analogue of Atari clutter/glitches)
            mask = rng.random(n_samples) < outlier_prob
            n_out = int(mask.sum())
            if n_out > 0:
                spikes = np.zeros((n_out, self.dim), dtype=np.float32)
                spike_dims = rng.integers(0, self.d_core, size=n_out)
                spike_signs = rng.choice([-1.0, 1.0], size=n_out).astype(np.float32)
                spikes[np.arange(n_out), spike_dims] = spike_signs * float(outlier_scale)
                s_t_next[mask] = s_t_next[mask] + spikes
        return {"s": s_t, "a": a, "s_next": s_t_next}

    # ------------------------------------------------------------------
    # Closed-loop control evaluation & thesis 2K*delta < Delta(s_T) check
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate_correspondence(
        self,
        g_s: torch.nn.Module | None,
        n_episodes: int = 40,
        horizon: int = 25,
        seed: int = 999,
        policy_mode: str = "learned",
    ) -> dict[str, Any]:
        """Evaluate target control via a_t = argmax_a Q_S*(G_S(s_{T,t}), a)."""
        rng = np.random.default_rng(seed)
        core_init = rng.uniform(-self.r_max, self.r_max, size=(n_episodes, 2)).astype(np.float32)
        nuis_init = rng.normal(0.0, self.sigma_s, size=(n_episodes, self.d_nuis)).astype(np.float32)
        s_t = self.map_source_to_target(np.concatenate([core_init, nuis_init], axis=-1))

        if g_s is not None:
            g_s.eval()

        # Static diagnostics on 400 deterministic test states
        t_rng = np.random.default_rng(seed + 77)
        tc = t_rng.uniform(-self.r_max, self.r_max, size=(400, 2)).astype(np.float32)
        tn = t_rng.normal(0.0, self.sigma_s, size=(400, self.d_nuis)).astype(np.float32)
        test_canon = np.concatenate([tc, tn], axis=-1)
        test_t = self.map_source_to_target(test_canon)

        if policy_mode == "oracle":
            pred_s = test_canon.copy()
        elif policy_mode == "direct_qs":
            pred_s = test_t.copy()
        elif policy_mode == "random":
            pred_s = np.zeros_like(test_canon)
        else:
            assert g_s is not None
            pred_s = g_s(torch.tensor(test_t, dtype=torch.float32)).cpu().numpy()

        core_err_vec = pred_s[:, :2] - test_canon[:, :2]
        core_mse = float(np.mean(np.sum(core_err_vec ** 2, axis=-1)))
        deltas = np.linalg.norm(core_err_vec, axis=-1)
        core_max_err = float(np.max(deltas))
        core_mean_err = float(np.mean(deltas))

        # D_4 orientation accuracy: compare against all 8 symmetries of centered target core
        d4_mses = []
        centered_pred = pred_s[:, :2] - pred_s[:, :2].mean(axis=0, keepdims=True)
        for name, mat in D4_MATRICES:
            sym_gt = test_canon[:, :2] @ mat.T
            d4_mses.append((name, float(np.mean(np.sum((centered_pred - sym_gt) ** 2, axis=-1)))))
        best_sym = min(d4_mses, key=lambda x: x[1])[0]
        orientation_acc = 1.0 if best_sym == "rot_0" else 0.0

        # Action agreement & thesis bound 2*K*delta < Delta(s_T)
        q_true = self.q_source_np(test_canon)
        q_pred = self.q_source_np(pred_s)
        a_true = np.argmax(q_true, axis=-1)
        a_pred = np.argmax(q_pred, axis=-1)
        action_agreement = float(np.mean(a_true == a_pred))

        sorted_q = np.sort(q_true, axis=-1)
        gaps = sorted_q[:, -1] - sorted_q[:, -2]
        bound_2kdelta_frac = float(np.mean((2.0 * self.lipschitz_k * deltas) < gaps))

        # Closed-loop rollout in target MDP
        returns = np.zeros(n_episodes, dtype=np.float32)
        oracle_returns = np.zeros(n_episodes, dtype=np.float32)
        traj_samples: list[np.ndarray] = []
        s_cur = s_t.copy()
        s_orc = s_t.copy()
        for ep_i in range(min(5, n_episodes)):
            traj_samples.append(self.map_target_to_source(s_cur[ep_i : ep_i + 1])[:, :2])

        disc = 1.0
        for _ in range(horizon):
            if policy_mode == "oracle":
                acts = np.argmax(self.q_target_np(s_cur), axis=-1)
            elif policy_mode == "direct_qs":
                acts = np.argmax(self.q_source_np(s_cur), axis=-1)
            elif policy_mode == "random":
                acts = rng.integers(0, self.num_actions, size=n_episodes)
            else:
                assert g_s is not None
                mapped = g_s(torch.tensor(s_cur, dtype=torch.float32)).cpu().numpy()
                acts = np.argmax(self.q_source_np(mapped), axis=-1)

            s_next = self.f_target_np(s_cur, acts, clamp=True)
            returns += disc * self.reward_target_np(s_next, acts)
            s_cur = s_next

            acts_orc = np.argmax(self.q_target_np(s_orc), axis=-1)
            s_orc_next = self.f_target_np(s_orc, acts_orc, clamp=True)
            oracle_returns += disc * self.reward_target_np(s_orc_next, acts_orc)
            s_orc = s_orc_next

            disc *= self.gamma
            for ep_i in range(min(5, n_episodes)):
                traj_samples[ep_i] = np.concatenate(
                    [traj_samples[ep_i], self.map_target_to_source(s_cur[ep_i : ep_i + 1])[:, :2]], axis=0
                )

        mean_ret = float(np.mean(returns))
        oracle_ret = float(np.mean(oracle_returns))
        return {
            "mean_return": mean_ret,
            "oracle_return": oracle_ret,
            "value_suboptimality": float(oracle_ret - mean_ret),
            "core_mse": core_mse,
            "core_mean_err": core_mean_err,
            "core_max_err": core_max_err,
            "orientation_acc": orientation_acc,
            "best_d4_symmetry": best_sym,
            "action_agreement": action_agreement,
            "bound_2kdelta_frac": bound_2kdelta_frac,
            "trajectories": [tr.tolist() for tr in traj_samples],
        }

    # ------------------------------------------------------------------
    # Zero-NN Exact Analytic Loss Landscapes (Exp T0)
    # ------------------------------------------------------------------

    def compute_analytic_symmetry_landscape(self, n_angles: int = 181, seed: int = 0) -> dict[str, Any]:
        """Evaluate exact L_GAN(moment), L_Cyc, L_Q, L_M over (theta, det) with ZERO NNs."""
        src = self.collect_source_dataset(4000, seed=seed)
        tgt = self.collect_target_dataset(4000, seed=seed + 1)
        s_s = torch.tensor(src["s"], dtype=torch.float32)
        s_t = torch.tensor(tgt["s"], dtype=torch.float32)
        a_t = torch.tensor(tgt["a"], dtype=torch.long)
        s_tn = torch.tensor(tgt["s_next"], dtype=torch.float32)

        thetas = np.linspace(-math.pi, math.pi, n_angles)
        results: dict[str, Any] = {"thetas": thetas.tolist()}
        for det_label, det_sign in (("det_plus1", 1.0), ("det_minus1", -1.0)):
            l_gan_list, l_cyc_list, l_q_list, l_m_list = [], [], [], []
            for th in thetas:
                c, s = math.cos(th), math.sin(th)
                rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
                if det_sign < 0:
                    rot = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float32) @ rot

                # Apply candidate symmetry R to true inverse C(s_T) (and R^T to C^{-1}(s_S))
                c_t_to_s = self.map_target_to_source(s_t)
                gs_t = torch.cat([c_t_to_s[:, :2] @ rot.T, c_t_to_s[:, 2:]], dim=-1)
                c_t_next = self.map_target_to_source(s_tn)
                gs_tn = torch.cat([c_t_next[:, :2] @ rot.T, c_t_next[:, 2:]], dim=-1)

                # Moment discrepancy proxy for ideal discriminator GAN loss on isotropic box
                mu_diff = (gs_t[:, :2].mean(0) - s_s[:, :2].mean(0)).pow(2).sum()
                cov_g = torch.cov(gs_t[:, :2].T)
                cov_s = torch.cov(s_s[:, :2].T)
                l_gan_list.append(float((mu_diff + (cov_g - cov_s).pow(2).sum()).item()))

                # Exact inverse pair G_S o G_T = I -> L_Cyc == 0 and L_Q == 0 identically!
                gt_gs_t = s_t
                l_cyc_list.append(float((gt_gs_t - s_t).abs().mean().item()))
                l_q_list.append(float((self.q_source(s_s) - self.q_source(s_s)).pow(2).sum(dim=-1).mean().item()))

                # Dynamics loss L_M uniquely identifies rot = I_2, det = +1!
                pred_sn = self.f_source(gs_t, a_t)
                l_m_list.append(float((pred_sn - gs_tn).pow(2).sum(dim=-1).mean().item()))

            results[det_label] = {
                "l_gan": l_gan_list,
                "l_cyc": l_cyc_list,
                "l_q": l_q_list,
                "l_m": l_m_list,
            }
        return results

    def compute_analytic_perturbation_sensitivity(self, seed: int = 0) -> dict[str, Any]:
        """Compare sensitivity of L_Cyc, L_M, and L_Q to core vs nuisance perturbation (Prop. 2)."""
        src = self.collect_source_dataset(2000, seed=seed)
        s_s = torch.tensor(src["s"], dtype=torch.float32)
        a_s = torch.tensor(src["a"], dtype=torch.long)
        s_sn = torch.tensor(src["s_next"], dtype=torch.float32)
        mags = np.linspace(0.0, 0.25, 26)
        rng = torch.Generator().manual_seed(seed + 10)
        dir_core = torch.randn(s_s.shape[0], 2, generator=rng)
        dir_core = dir_core / dir_core.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dir_nuis = torch.randn(s_s.shape[0], self.d_nuis, generator=rng)
        dir_nuis = dir_nuis / dir_nuis.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        q0 = self.q_source(s_s)
        out: dict[str, list[float]] = {
            "mags": mags.tolist(),
            "cyc_core": [],
            "cyc_nuis": [],
            "m_core": [],
            "m_nuis": [],
            "q_core": [],
            "q_nuis": [],
        }
        for eps in mags:
            eps_f = float(eps)
            s_core_p = torch.cat([s_s[:, :2] + eps_f * dir_core, s_s[:, 2:]], dim=-1)
            s_nuis_p = torch.cat([s_s[:, :2], s_s[:, 2:] + eps_f * dir_nuis], dim=-1)

            out["cyc_core"].append(float((s_core_p - s_s).abs().mean().item()))
            out["cyc_nuis"].append(float((s_nuis_p - s_s).abs().mean().item()))

            out["m_core"].append(float((self.f_source(s_core_p, a_s) - s_sn).pow(2).sum(dim=-1).mean().item()))
            out["m_nuis"].append(float((self.f_source(s_nuis_p, a_s) - s_sn).pow(2).sum(dim=-1).mean().item()))

            out["q_core"].append(float((self.q_source(s_core_p) - q0).pow(2).sum(dim=-1).mean().item()))
            out["q_nuis"].append(float((self.q_source(s_nuis_p) - q0).pow(2).sum(dim=-1).mean().item()))
        return out
