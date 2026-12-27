"""CPU-only exact-oracle verification suite (Exp T0 analytic + T1 7-way ablation + T2 Q2/Q3/Q4).

Parallelized across CPU workers with torch.set_num_threads(1) for ~1-2 min total runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.cpu_benchmark import (
    MLPRLCycleGANTrainer,
    MLPTrainConfig,
    PlanarSymClutterMDP,
)
from one_to_one.evaluation.metrics import bootstrap_ci
from one_to_one.utils import ensure_dir


ABL_ORDER = ["gan_only", "cyclegan", "q_only", "m_only", "no_gan", "no_cyc", "full"]
ABL_LABELS = {
    "gan_only": "GAN only",
    "cyclegan": "CycleGAN\n(GAN+Cyc)",
    "q_only": "Q-only\n(GAN+Cyc+Q)",
    "m_only": "M-only\n(GAN+Cyc+M)",
    "no_gan": "No GAN\n(Cyc+Q+M)",
    "no_cyc": "No Cyc\n(GAN+Q+M)",
    "full": "Full RL-CycleGAN\n(All 4)",
}
ABL_COLORS = {
    "gan_only": "#95a5a6",
    "cyclegan": "#7f8c8d",
    "q_only": "#e67e22",
    "m_only": "#2980b9",
    "no_gan": "#c0392b",
    "no_cyc": "#8e44ad",
    "full": "#27ae60",
}


def _fmt_ci(ci: dict[str, float], fmt: str = ".3f") -> str:
    return f"{ci['estimate']:{fmt}} [{ci['ci_low']:{fmt}}, {ci['ci_high']:{fmt}}]"


def _run_one_job(job: dict) -> dict:
    """Top-level spawn-safe CPU worker for one (ablation/sweep, seed) job."""
    torch.set_num_threads(1)
    mdp = PlanarSymClutterMDP(
        d_nuis=14, r_max=0.50, beta=0.15, gamma=0.95, sigma_s=0.60, sigma_t=1.50
    )
    src = mdp.collect_source_dataset(
        8000, seed=int(job["src_seed"]), core_radius=job.get("core_radius", None)
    )
    tgt = mdp.collect_target_dataset(
        8000,
        seed=int(job["tgt_seed"]),
        outlier_prob=float(job.get("outlier_prob", 0.0)),
        outlier_scale=float(job.get("outlier_scale", 4.0)),
    )
    cfg = MLPTrainConfig(
        ablation=str(job["ablation"]),
        seed=int(job["seed"]),
        steps=int(job["steps"]),
        batch_size=128,
        lr_g=3e-3,
        lr_d=3e-3,
        hidden=int(job["hidden"]),
        bottleneck=int(job["bottleneck"]),
        lambda_cyc=float(job["lambda_cyc"]),
        lambda_q=float(job["lambda_q"]),
        lambda_m=float(job["lambda_m"]),
        q_norm="l2",
        m_norm=str(job.get("m_norm", "l2")),
    )
    g_s, vm = MLPRLCycleGANTrainer(mdp, src, tgt, cfg).train()
    ev = mdp.evaluate_correspondence(g_s, n_episodes=40, horizon=25, seed=999 + int(job["seed"]))
    keep_traj = bool(job.get("keep_traj", False))
    out = {k: v for k, v in ev.items() if (keep_traj or k != "trajectories")}
    out.update(vm)
    out["seed"] = int(job["seed"])
    out["key"] = str(job["key"])
    out["ablation"] = str(job["ablation"])
    return out


def plot_fig1_analytic_landscapes(land: dict, sens: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    ax = axes[0]
    deg = np.degrees(np.array(land["thetas"]))
    ax.plot(deg, np.array(land["det_plus1"]["l_cyc"]), label=r"$\mathcal{L}_{\mathrm{Cyc}}$ ($\det=\pm 1$)", color="#7f8c8d", linewidth=2.0, linestyle="--")
    ax.plot(deg, np.array(land["det_plus1"]["l_q"]), label=r"$\mathcal{L}_{Q}$ ($\det=\pm 1$)", color="#e67e22", linewidth=2.0, linestyle=":")
    ax.plot(deg, np.array(land["det_plus1"]["l_gan"]), label=r"$\mathcal{L}_{\mathrm{GAN}}$ (moment, $\det=+1$)", color="#9b59b6", linewidth=1.8, alpha=0.85)
    ax.plot(deg, np.array(land["det_plus1"]["l_m"]), label=r"$\mathcal{L}_{M}$ ($\det=+1$, true rot.)", color="#27ae60", linewidth=2.4)
    ax.plot(deg, np.array(land["det_minus1"]["l_m"]), label=r"$\mathcal{L}_{M}$ ($\det=-1$, reflected)", color="#c0392b", linewidth=2.0, linestyle="-.")
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xlabel(r"Candidate Rotation Angle $\theta$ (degrees)", fontsize=10)
    ax.set_ylabel("Exact Loss Value", fontsize=10)
    ax.set_title(r"A. Symmetry Identifiability (Prop. 1: $\mathcal{L}_M$ Unique Minimum)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right", frameon=True)

    ax2 = axes[1]
    mags = np.array(sens["mags"])
    eps_safe = 1e-12
    cyc_c = np.array(sens["cyc_core"]) / max(max(sens["cyc_core"] + sens["cyc_nuis"]), eps_safe)
    cyc_n = np.array(sens["cyc_nuis"]) / max(max(sens["cyc_core"] + sens["cyc_nuis"]), eps_safe)
    m_c = np.array(sens["m_core"]) / max(max(sens["m_core"] + sens["m_nuis"]), eps_safe)
    m_n = np.array(sens["m_nuis"]) / max(max(sens["m_core"] + sens["m_nuis"]), eps_safe)
    q_c = np.array(sens["q_core"]) / max(max(sens["q_core"] + sens["q_nuis"]), eps_safe)
    q_n = np.array(sens["q_nuis"]) / max(max(sens["q_core"] + sens["q_nuis"]), eps_safe)

    ax2.plot(mags, q_c, color="#27ae60", linewidth=2.4, label=r"$\mathcal{L}_Q$ on $s_{\mathrm{core}}$")
    ax2.plot(mags, q_n, color="#27ae60", linewidth=2.0, linestyle="--", label=r"$\mathcal{L}_Q$ on $s_{\mathrm{nuis}}$ ($\equiv 0$)")
    ax2.plot(mags, m_c, color="#2980b9", linewidth=2.0, label=r"$\mathcal{L}_M$ on $s_{\mathrm{core}}$")
    ax2.plot(mags, m_n, color="#2980b9", linewidth=1.8, linestyle="--", label=r"$\mathcal{L}_M$ on $s_{\mathrm{nuis}}$")
    ax2.plot(mags, cyc_c, color="#7f8c8d", linewidth=1.8, label=r"$\mathcal{L}_{\mathrm{Cyc}}$ on $s_{\mathrm{core}}$")
    ax2.plot(mags, cyc_n, color="#7f8c8d", linewidth=1.8, linestyle="--", label=r"$\mathcal{L}_{\mathrm{Cyc}}$ on $s_{\mathrm{nuis}}$")
    ax2.set_xlabel(r"Perturbation Norm $\|\epsilon\|$ (core vs. 14-D nuisance)", fontsize=10)
    ax2.set_ylabel("Normalized Loss Sensitivity", fontsize=10)
    ax2.set_title(r"B. Subspace Sensitivity (Prop. 2: $\mathcal{L}_Q$ Projects to Core)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_ablation_bars(summary: dict, oracle_ret: float, direct_ret: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(ABL_ORDER))
    labels = [ABL_LABELS[k] for k in ABL_ORDER]
    colors = [ABL_COLORS[k] for k in ABL_ORDER]

    ax = axes[0]
    ests = [summary[k]["mean_return"]["estimate"] for k in ABL_ORDER]
    lo = [max(0.0, summary[k]["mean_return"]["estimate"] - summary[k]["mean_return"]["ci_low"]) for k in ABL_ORDER]
    hi = [max(0.0, summary[k]["mean_return"]["ci_high"] - summary[k]["mean_return"]["estimate"]) for k in ABL_ORDER]
    ax.bar(x, ests, yerr=[lo, hi], capsize=3, color=colors, edgecolor="white")
    ax.axhline(oracle_ret, color="black", linestyle="--", linewidth=1.3, label=f"Oracle ({oracle_ret:.2f})")
    ax.axhline(direct_ret, color="#c0392b", linestyle=":", linewidth=1.3, label=f"Direct $Q_S$ ({direct_ret:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Closed-Loop Target Return (IQM, 95% CI)", fontsize=9.5)
    ax.set_title("A. Zero-Shot Target Return", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    o_ests = [100.0 * summary[k]["orientation_acc"]["estimate"] for k in ABL_ORDER]
    ax2.bar(x, o_ests, color=colors, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax2.set_ylabel(r"$D_4$ Orientation Accuracy (%)", fontsize=9.5)
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Symmetry Resolution Accuracy", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax3 = axes[2]
    m_ests = [max(summary[k]["core_mse"]["estimate"], 1e-6) for k in ABL_ORDER]
    m_lo = [max(0.0, summary[k]["core_mse"]["estimate"] - max(summary[k]["core_mse"]["ci_low"], 1e-6)) for k in ABL_ORDER]
    m_hi = [max(0.0, summary[k]["core_mse"]["ci_high"] - summary[k]["core_mse"]["estimate"]) for k in ABL_ORDER]
    ax3.bar(x, m_ests, yerr=[m_lo, m_hi], capsize=3, color=colors, edgecolor="white")
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax3.set_ylabel(r"Core Alignment MSE $\|G_S(s_T)_{\mathrm{core}} - C(s_T)_{\mathrm{core}}\|_2^2$", fontsize=9)
    ax3.set_title("C. Control-Core Alignment Error (log)", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_trajectories(traj_map: dict[str, list], out_path: Path) -> None:
    show = ["oracle", "full", "m_only", "q_only", "no_gan", "cyclegan"]
    titles = {
        "oracle": "Oracle Homomorphism C",
        "full": "Full RL-CycleGAN (All 4)",
        "m_only": "M-only (No L_Q)",
        "q_only": "Q-only (No L_M)",
        "no_gan": "No GAN (No L_GAN)",
        "cyclegan": "Plain CycleGAN",
    }
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8))
    for ax, key in zip(axes.flat, show):
        trajs = traj_map[key]
        for tr in trajs:
            arr = np.array(tr)
            ax.plot(arr[:, 0], arr[:, 1], linewidth=1.6, alpha=0.85, color=ABL_COLORS.get(key, "#111111"))
            ax.scatter(arr[0, 0], arr[0, 1], color="#2c3e50", s=24, zorder=5)
            ax.scatter(arr[-1, 0], arr[-1, 1], color="#e74c3c", marker="x", s=34, zorder=6)
        ax.scatter([0.0], [0.0], color="#f1c40f", edgecolor="black", s=90, marker="*", zorder=7, label="Goal (0,0)")
        ax.set_xlim(-0.62, 0.62)
        ax.set_ylim(-0.62, 0.62)
        ax.set_aspect("equal")
        ax.set_title(titles[key], fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    plt.suptitle("Canonical Core-Space Closed-Loop Trajectories (start=dot, end=x, goal=star)", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_reviewer_sweeps(q2: dict, q3: dict, q4_pts: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    ax = axes[0]
    regimes = ["clean", "sparse_outlier"]
    r_labels = ["Clean Target", "10% Sparse Outliers"]
    x = np.arange(len(regimes))
    w = 0.34
    for i, norm in enumerate(("l1", "l2")):
        ests = [q2[f"{r}_{norm}"]["core_mse"]["estimate"] for r in regimes]
        lo = [max(0.0, q2[f"{r}_{norm}"]["core_mse"]["estimate"] - q2[f"{r}_{norm}"]["core_mse"]["ci_low"]) for r in regimes]
        hi = [max(0.0, q2[f"{r}_{norm}"]["core_mse"]["ci_high"] - q2[f"{r}_{norm}"]["core_mse"]["estimate"]) for r in regimes]
        col = "#27ae60" if norm == "l1" else "#2980b9"
        ax.bar(x + (i - 0.5) * w, ests, width=w, yerr=[lo, hi], capsize=3, label=f"L_M = {norm.upper()}", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels, fontsize=9.5)
    ax.set_ylabel("Core Alignment MSE (lower is better)", fontsize=9.5)
    ax.set_title("A. Novotný Q2: L1 vs L2 on L_M", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    radii = sorted(float(k) for k in q3.keys())
    rets = [q3[f"{r:.2f}"]["mean_return"]["estimate"] for r in radii]
    rlo = [q3[f"{r:.2f}"]["mean_return"]["ci_low"] for r in radii]
    rhi = [q3[f"{r:.2f}"]["mean_return"]["ci_high"] for r in radii]
    oaccs = [100.0 * q3[f"{r:.2f}"]["orientation_acc"]["estimate"] for r in radii]
    ax2.plot(radii, rets, marker="o", color="#27ae60", linewidth=2.2, label="Target Return (IQM)")
    ax2.fill_between(radii, rlo, rhi, color="#27ae60", alpha=0.18)
    ax2.set_xlabel(r"Source Support Radius $r_S$ ($r_T = 0.50$ fixed)", fontsize=9.5)
    ax2.set_ylabel("Zero-Shot Target Return", fontsize=9.5, color="#27ae60")
    ax2.set_title("B. Novotný Q3: Expert vs Random Support", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2_r = ax2.twinx()
    ax2_r.plot(radii, oaccs, marker="s", color="#2980b9", linestyle="--", linewidth=1.6, label="Orient Acc (%)")
    ax2_r.set_ylabel("Orientation Acc (%)", fontsize=9, color="#2980b9")
    ax2_r.set_ylim(0, 110)

    ax3 = axes[2]
    for abl in ABL_ORDER:
        pts = [p for p in q4_pts if p["ablation"] == abl]
        if not pts:
            continue
        xs = [max(p["val_m"] + p["val_q"], 1e-6) for p in pts]
        ys = [max(p["value_suboptimality"], 1e-4) for p in pts]
        ax3.scatter(xs, ys, s=36, alpha=0.82, color=ABL_COLORS[abl], label=abl)
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel(r"Unsupervised Discrepancy ($\mathcal{L}_M + \mathcal{L}_Q$)", fontsize=9.5)
    ax3.set_ylabel(r"True Suboptimality $V^* - V^{\pi}$", fontsize=9.5)
    ax3.set_title("C. Novotný Q4: Discrepancy vs Suboptimality", fontsize=10.5, fontweight="bold")
    ax3.grid(True, which="both", linestyle="--", alpha=0.3)
    ax3.legend(fontsize=7, ncol=2, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CPU-only PlanarControl-SymClutter suite")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--sweep-seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--bottleneck", type=int, default=4)
    parser.add_argument("--lambda-cyc", type=float, default=2.0)
    parser.add_argument("--lambda-q", type=float, default=2.0)
    parser.add_argument("--lambda-m", type=float, default=25.0)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "reports/cpu_suite"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    t0 = time.time()
    out_dir = ensure_dir(args.out_dir)
    mdp = PlanarSymClutterMDP(d_nuis=14, r_max=0.50, beta=0.15, gamma=0.95, sigma_s=0.60, sigma_t=1.50)

    print("=== Exp T0: Zero-NN Analytic Loss Landscapes ===")
    land = mdp.compute_analytic_symmetry_landscape(n_angles=181, seed=0)
    sens = mdp.compute_analytic_perturbation_sensitivity(seed=0)
    plot_fig1_analytic_landscapes(land, sens, out_dir / "fig1_analytic_landscapes.png")

    oracle_ev = mdp.evaluate_correspondence(None, n_episodes=40, horizon=25, policy_mode="oracle")
    direct_ev = mdp.evaluate_correspondence(None, n_episodes=40, horizon=25, policy_mode="direct_qs")
    rand_ev = mdp.evaluate_correspondence(None, n_episodes=40, horizon=25, policy_mode="random")
    print(
        f"Baselines | oracle={oracle_ev['mean_return']:.3f}, "
        f"direct_qs={direct_ev['mean_return']:.3f}, random={rand_ev['mean_return']:.3f}, "
        f"K_lip={mdp.lipschitz_k:.3f}"
    )

    jobs: list[dict] = []
    for abl in ABL_ORDER:
        for seed in range(args.seeds):
            jobs.append(
                {
                    "key": f"abl::{abl}",
                    "ablation": abl,
                    "seed": seed,
                    "src_seed": 100 * seed,
                    "tgt_seed": 100 * seed + 50,
                    "steps": args.steps,
                    "hidden": args.hidden,
                    "bottleneck": args.bottleneck,
                    "lambda_cyc": args.lambda_cyc,
                    "lambda_q": args.lambda_q,
                    "lambda_m": args.lambda_m,
                    "keep_traj": (seed == 0 and abl in ("full", "m_only", "q_only", "no_gan", "cyclegan")),
                }
            )

    if not args.skip_sweeps:
        for regime, op in (("clean", 0.0), ("sparse_outlier", 0.10)):
            for norm in ("l1", "l2"):
                for seed in range(args.sweep_seeds):
                    jobs.append(
                        {
                            "key": f"q2::{regime}_{norm}",
                            "ablation": "full",
                            "seed": seed,
                            "src_seed": 1000 + 100 * seed,
                            "tgt_seed": 1000 + 100 * seed + 50,
                            "outlier_prob": op,
                            "outlier_scale": 4.0,
                            "m_norm": norm,
                            "steps": args.steps,
                            "hidden": args.hidden,
                            "bottleneck": args.bottleneck,
                            "lambda_cyc": args.lambda_cyc,
                            "lambda_q": args.lambda_q,
                            "lambda_m": args.lambda_m,
                        }
                    )
        for rad in (0.10, 0.20, 0.30, 0.40, 0.50):
            for seed in range(args.sweep_seeds):
                jobs.append(
                    {
                        "key": f"q3::{rad:.2f}",
                        "ablation": "full",
                        "seed": seed,
                        "src_seed": 2000 + 100 * seed,
                        "tgt_seed": 2000 + 100 * seed + 50,
                        "core_radius": rad,
                        "steps": args.steps,
                        "hidden": args.hidden,
                        "bottleneck": args.bottleneck,
                        "lambda_cyc": args.lambda_cyc,
                        "lambda_q": args.lambda_q,
                        "lambda_m": args.lambda_m,
                    }
                )

    print(f"Running {len(jobs)} CPU jobs across {args.workers} workers (steps={args.steps}, bottleneck={args.bottleneck})...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results_all = list(pool.map(_run_one_job, jobs))

    raw_abl: dict[str, list[dict]] = {k: [] for k in ABL_ORDER}
    q4_points: list[dict] = []
    traj_map: dict[str, list] = {"oracle": oracle_ev["trajectories"]}
    q2_raw: dict[str, list[dict]] = {}
    q3_raw: dict[str, list[dict]] = {}

    for r in results_all:
        key = r["key"]
        trajs = r.pop("trajectories", None)
        if key.startswith("abl::"):
            abl = key.split("::", 1)[1]
            raw_abl[abl].append(r)
            q4_points.append(r)
            if trajs is not None:
                traj_map[abl] = trajs
        elif key.startswith("q2::"):
            q2_raw.setdefault(key.split("::", 1)[1], []).append(r)
        elif key.startswith("q3::"):
            q3_raw.setdefault(key.split("::", 1)[1], []).append(r)

    print(f"=== Exp T1: 7-Way Loss Ablation ({args.seeds} seeds) ===")
    summary_abl = {}
    for abl in ABL_ORDER:
        summary_abl[abl] = {
            m: bootstrap_ci([r[m] for r in raw_abl[abl]], stat_fn="mean" if m == "orientation_acc" else "iqm")
            for m in ("mean_return", "value_suboptimality", "orientation_acc", "core_mse", "action_agreement", "bound_2kdelta_frac")
        }
        s = summary_abl[abl]
        print(
            f"  {abl:9s} | ret={s['mean_return']['estimate']:+.3f} "
            f"| orient={100*s['orientation_acc']['estimate']:5.1f}% "
            f"| core_mse={s['core_mse']['estimate']:.5f} "
            f"| act_agr={100*s['action_agreement']['estimate']:5.1f}% "
            f"| 2Kd<D={100*s['bound_2kdelta_frac']['estimate']:4.1f}%"
        )

    plot_fig2_ablation_bars(summary_abl, oracle_ev["mean_return"], direct_ev["mean_return"], out_dir / "fig2_ablation_bars.png")
    plot_fig3_trajectories(traj_map, out_dir / "fig3_trajectories_2d.png")

    q2_summary = {}
    q3_summary = {}
    if not args.skip_sweeps:
        print(f"=== Exp T2-Q2: L1 vs L2 on L_M ({args.sweep_seeds} seeds) ===")
        for k in ("clean_l1", "clean_l2", "sparse_outlier_l1", "sparse_outlier_l2"):
            rows = q2_raw[k]
            q2_summary[k] = {
                m: bootstrap_ci([r[m] for r in rows], stat_fn="mean" if m == "orientation_acc" else "iqm")
                for m in ("mean_return", "core_mse", "orientation_acc")
            }
            print(
                f"  {k:18s} | ret={q2_summary[k]['mean_return']['estimate']:+.3f} "
                f"| core_mse={q2_summary[k]['core_mse']['estimate']:.5f} "
                f"| orient={100*q2_summary[k]['orientation_acc']['estimate']:5.1f}%"
            )

        print(f"=== Exp T2-Q3: Source Support Radius Sweep ({args.sweep_seeds} seeds) ===")
        for rad in (0.10, 0.20, 0.30, 0.40, 0.50):
            rk = f"{rad:.2f}"
            rows = q3_raw[rk]
            q3_summary[rk] = {
                m: bootstrap_ci([r[m] for r in rows], stat_fn="mean" if m == "orientation_acc" else "iqm")
                for m in ("mean_return", "core_mse", "orientation_acc")
            }
            print(
                f"  r_S={rk} (r_T=0.50) | ret={q3_summary[rk]['mean_return']['estimate']:+.3f} "
                f"| orient={100*q3_summary[rk]['orientation_acc']['estimate']:5.1f}% "
                f"| core_mse={q3_summary[rk]['core_mse']['estimate']:.5f}"
            )

        plot_fig4_reviewer_sweeps(q2_summary, q3_summary, q4_points, out_dir / "fig4_reviewer_sweeps_q2_q3_q4.png")

    elapsed = round(time.time() - t0, 1)
    payload = {
        "config": vars(args),
        "elapsed_s": elapsed,
        "lipschitz_k": mdp.lipschitz_k,
        "baselines": {
            "oracle_return": oracle_ev["mean_return"],
            "direct_qs_return": direct_ev["mean_return"],
            "random_return": rand_ev["mean_return"],
        },
        "ablation_summary": summary_abl,
        "ablation_raw": raw_abl,
        "q2_l1_vs_l2": q2_summary,
        "q3_support_sweep": q3_summary,
    }
    (out_dir / "cpu_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# CPU Exact-Oracle Verification Report (`PlanarControl-SymClutter`, d = 2 + 14 = 16)",
        "",
        f"Runtime: **{elapsed:.1f}s** on CPU across {args.workers} workers (zero neural networks for $Q_S^*$ and $F_S$; unconstrained bottleneck MLP `bottleneck={args.bottleneck}` for $G_S, G_T$).",
        f"Weights (identical across all ablations): `λ_Cyc={args.lambda_cyc}`, `λ_Q={args.lambda_q}`, `λ_M={args.lambda_m}`, `steps={args.steps}`, `seeds={args.seeds}`.",
        "",
        f"Reference returns: **Oracle = `{oracle_ev['mean_return']:.3f}`**, **Direct $Q_S$ = `{direct_ev['mean_return']:.3f}`**, **Random = `{rand_ev['mean_return']:.3f}`**, exact Lipschitz constant **$K = {mdp.lipschitz_k:.3f}`**.",
        "",
        "## 1. 7-Way Loss Ablation (IQM, 95% Bootstrap CI)",
        "",
        "| Ablation | Return | $D_4$ Orient Acc | Core MSE | Action Agreement | $2K\\delta < \\Delta(s_T)$ |",
        "|---|---|---|---|---|---|",
    ]
    for abl in ABL_ORDER:
        s = summary_abl[abl]
        md.append(
            f"| `{abl}` | {_fmt_ci(s['mean_return'])} | {100*s['orientation_acc']['estimate']:.1f}% | "
            f"{_fmt_ci(s['core_mse'], '.5f')} | {100*s['action_agreement']['estimate']:.1f}% | "
            f"{100*s['bound_2kdelta_frac']['estimate']:.1f}% |"
        )
    if q2_summary:
        md.extend([
            "",
            "## 2. Novotný Q2 — `L1` vs `L2` on `L_M`",
            "",
            "| Regime & Norm | Return | Core MSE | Orient Acc |",
            "|---|---|---|---|",
        ])
        for k, v in q2_summary.items():
            md.append(
                f"| `{k}` | {_fmt_ci(v['mean_return'])} | {_fmt_ci(v['core_mse'], '.5f')} | {100*v['orientation_acc']['estimate']:.1f}% |"
            )
    if q3_summary:
        md.extend([
            "",
            "## 3. Novotný Q3 — Expert vs Random Support Radius (`r_T = 0.50`)",
            "",
            "| `r_S` | Return | Core MSE | Orient Acc |",
            "|---|---|---|---|",
        ])
        for k, v in q3_summary.items():
            md.append(
                f"| `{k}` | {_fmt_ci(v['mean_return'])} | {_fmt_ci(v['core_mse'], '.5f')} | {100*v['orientation_acc']['estimate']:.1f}% |"
            )

    (out_dir / "cpu_defense_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done in {elapsed:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
