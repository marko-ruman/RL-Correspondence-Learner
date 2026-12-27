"""rliable IQM, bootstrap CIs, transfer metrics (JI/LSI/AUC), and visual diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats

from ..envs.shifted_wrappers import flip_pong_playfield


def jumpstart_improvement(p_target_0: float, p_base_0: float, p_base_max: float) -> float:
    denom = float(p_base_max) - float(p_base_0)
    if abs(denom) < 1e-12:
        return 0.0
    return (float(p_target_0) - float(p_base_0)) / denom


def learning_speed_improvement(c_base: float, c_target: float) -> float:
    if abs(float(c_base)) < 1e-12:
        return 0.0
    return (float(c_base) - float(c_target)) / float(c_base)


def time_to_threshold(steps: Sequence[float], values: Sequence[float], threshold: float) -> float | None:
    """Return first step (including |M_T| offset!) where values >= threshold."""
    for s, v in zip(steps, values):
        if v >= threshold:
            return float(s)
    return None


def curve_auc(
    steps: Sequence[float],
    values: Sequence[float],
    budget: float,
    baseline_return_during_offset: float | None = None,
) -> float:
    """Normalized area under learning curve over [0, budget] with honest |M_T| offset.

    If steps[0] > 0 (e.g. |M_T| random target collection steps before transfer starts),
    prepends (0, baseline_return_during_offset) so GAN methods pay fairly for |M_T|.
    """
    xs = np.asarray(steps, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    mask = xs <= float(budget)
    xs, ys = xs[mask], ys[mask]
    if xs.size == 0:
        return 0.0
    if xs[0] > 0.0:
        fill = float(ys[0] if baseline_return_during_offset is None else baseline_return_during_offset)
        xs = np.concatenate([[0.0, xs[0] - 1e-6], xs])
        ys = np.concatenate([[fill, fill], ys])
    if xs[-1] < float(budget):
        xs = np.concatenate([xs, [float(budget)]])
        ys = np.concatenate([ys, [ys[-1]]])
    return float(np.trapezoid(ys, xs) / max(float(budget), 1e-12)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs) / max(float(budget), 1e-12))


def interquartile_mean(values: Sequence[float]) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(np.mean(arr))
    return float(np.mean(arr[lo:hi]))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: str = "iqm",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0}
    fn = interquartile_mean if stat_fn == "iqm" else np.mean
    est = float(fn(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"estimate": est, "ci_low": est, "ci_high": est, "std": 0.0}
    rng = np.random.default_rng(seed)
    boot = np.array([float(fn(arr[rng.integers(0, len(arr), size=len(arr))])) for _ in range(n_resamples)])
    return {
        "estimate": est,
        "ci_low": float(np.quantile(boot, alpha / 2.0)),
        "ci_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "std": std,
    }


def bootstrap_curve_ci(
    curves: np.ndarray,
    stat_fn: str = "iqm",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(curves, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [n_seeds, T], got {arr.shape}")
    n_seeds, t_len = arr.shape
    fn = interquartile_mean if stat_fn == "iqm" else np.mean
    est = np.array([fn(arr[:, t]) for t in range(t_len)], dtype=np.float64)
    if n_seeds <= 1:
        return est, est.copy(), est.copy()
    rng = np.random.default_rng(seed)
    boot = np.empty((n_resamples, t_len), dtype=np.float64)
    for b in range(n_resamples):
        sub = arr[rng.integers(0, n_seeds, size=n_seeds)]
        if stat_fn == "mean":
            boot[b] = np.mean(sub, axis=0)
        else:
            boot[b] = np.array([interquartile_mean(sub[:, t]) for t in range(t_len)], dtype=np.float64)
    return est, np.quantile(boot, alpha / 2.0, axis=0), np.quantile(boot, 1.0 - alpha / 2.0, axis=0)


def paired_significance_test(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) < 2 or len(arr_b) < 2 or np.allclose(arr_a, arr_b):
        return {"mann_whitney_p": 1.0, "welch_t_p": 1.0}
    u_res = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    t_res = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    return {"mann_whitney_p": float(u_res.pvalue), "welch_t_p": float(t_res.pvalue)}


def compute_translation_diagnostics(
    translated_stack: np.ndarray,
    clean_stack: np.ndarray,
    shift_type: str,
) -> dict[str, float]:
    """Compare translated frame stack G_T(s_T) against true clean source s_S (eval ONLY!).

    Accepts uint8 [0..255] or float [0..1] arrays of shape [4, 84, 84].
    """
    tr = np.asarray(translated_stack, dtype=np.float32)
    cl = np.asarray(clean_stack, dtype=np.float32)
    if tr.max() > 1.5:
        tr = tr / 255.0
    if cl.max() > 1.5:
        cl = cl / 255.0

    mse_all = float(np.mean((tr - cl) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse_all, 1e-8)))

    # Orientation accuracy (strictly for diagnostic evaluation, with anti-collapse std guard)
    orientation_correct = 1.0
    if shift_type in ("pong_flip_contrast", "pong_flip_clutter"):
        cl_flip = flip_pong_playfield(cl)
        # Interior playfield rows 15:76 exclude static white border shading at row 77
        a = tr[:, 15:76].reshape(-1)
        b_ok = cl[:, 15:76].reshape(-1)
        b_fl = cl_flip[:, 15:76].reshape(-1)
        std_a = float(np.std(a))
        std_ok = float(np.std(b_ok))
        a_c = a - a.mean()
        ok_c = b_ok - b_ok.mean()
        fl_c = b_fl - b_fl.mean()
        denom_a = float(np.linalg.norm(a_c)) + 1e-8
        corr_ok = float(np.dot(a_c, ok_c) / (denom_a * (float(np.linalg.norm(ok_c)) + 1e-8)))
        corr_fl = float(np.dot(a_c, fl_c) / (denom_a * (float(np.linalg.norm(fl_c)) + 1e-8)))
        orientation_correct = 1.0 if (corr_ok > corr_fl and corr_ok > 0.25 and std_a > 0.25 * std_ok) else 0.0
    elif shift_type == "pong_rot90":
        a = tr.reshape(-1)
        std_a = float(np.std(a))
        std_cl = float(np.std(cl))
        a_c = a - a.mean()
        denom_a = float(np.linalg.norm(a_c)) + 1e-8
        corrs = []
        for k in range(4):
            bk = np.rot90(cl, k=k, axes=(-2, -1)).reshape(-1)
            bk_c = bk - bk.mean()
            corrs.append(float(np.dot(a_c, bk_c) / (denom_a * (float(np.linalg.norm(bk_c)) + 1e-8))))
        orientation_correct = 1.0 if (int(np.argmax(corrs)) == 0 and corrs[0] > 0.25 and std_a > 0.25 * std_cl) else 0.0

    # Foreground & ball-pixel MSE
    f_tr, f_cl = tr[-1], cl[-1]
    f_prev = cl[-2]
    if "pong" in shift_type:
        court = np.zeros_like(f_cl, dtype=bool)
        court[14:78, 12:72] = True
        fg_mask = court & (np.abs(f_cl - (87.0 / 255.0)) > 0.06)
        # Moving ball mask inside interior court away from paddles
        inner = np.zeros_like(f_cl, dtype=bool)
        inner[14:78, 14:70] = True
        ball_mask = inner & (np.abs(f_cl - f_prev) > 0.08) & (np.abs(f_cl - (87.0 / 255.0)) > 0.08)
    else:  # breakout
        playfield = np.zeros_like(f_cl, dtype=bool)
        playfield[14:84, 4:80] = True
        fg_mask = playfield & (f_cl > 0.06)
        ball_zone = np.zeros_like(f_cl, dtype=bool)
        ball_zone[34:73, 4:80] = True
        ball_mask = ball_zone & (np.abs(f_cl - f_prev) > 0.08) & (f_cl > 0.08)

    fg_mse = float(np.mean((f_tr[fg_mask] - f_cl[fg_mask]) ** 2)) if np.any(fg_mask) else float("nan")
    ball_mse = float(np.mean((f_tr[ball_mask] - f_cl[ball_mask]) ** 2)) if np.any(ball_mask) else float("nan")
    ball_recall = float(np.mean(np.abs(f_tr[ball_mask] - f_cl[ball_mask]) < 0.15)) if np.any(ball_mask) else float("nan")

    return {
        "mse_clean": mse_all,
        "psnr_clean": psnr,
        "orientation_correct": orientation_correct,
        "fg_mse": fg_mse,
        "ball_mse": ball_mse,
        "ball_recall": ball_recall,
    }
