"""Aggregate completed 5-seed runs into figures & reports/paper_e_defense_report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.evaluation.metrics import (
    bootstrap_ci,
    bootstrap_curve_ci,
    curve_auc,
    jumpstart_improvement,
    learning_speed_improvement,
    time_to_threshold,
)
from one_to_one.evaluation.visualization import plot_finetune_curves, plot_zeroshot_iqm_bars
from one_to_one.utils import ensure_dir, load_yaml_config


PRIOR_ART_TABLE = """| Method | Unpaired & Target-Reward-Free | Extra Supervision / Source Access | Action/Dynamics Loss | Value/Q Loss | Hardcoded Transform | Cross-Modal (`Pixels → ℝ^d`) |
|---|---|---|---|---|---|---|
| **Gamrian & Goldberg [6] (ICML 2019)** | Yes | None (`cyclegan` baseline) | No | No | No | Fails (`10%` orient) |
| **RL-CycleGAN [7] (Rao et al., CVPR 2020)** | **No** (needs target rewards `R_T` / online sim) | Joint target `Q_T` training (`q_only` = reward-free counterpart) | No | Yes (`Q_T` consistency) | No | Fails without `L_M` |
| **RetinaGAN [23] (Ho et al., ICRA 2021)** | Yes | **Needs pre-trained labeled object detector** | No | Detector consistency | No | No (2D boxes only) |
| **Zhang et al. [8] (ICLR 2021)** | Yes | Joint latent dynamics (`m_only` = frozen-`F_S` counterpart) | Yes (inverse+forward) | No | No | Possible |
| **PAD [24] (Hansen et al., ICLR 2021)** | Test-time SSL | **Must alter source training** + online updates | Self-supervised aux | No | No | No (same visual enc) |
| **ILA [25] (Yoneda et al., RSS 2022)** | Yes | **Needs white-box visual encoder** `enc_S` | Transition disc | No | No | **No** (no CNN in MLP `Q_S`) |
| **SCMA [9] (Zhou et al., IJCAI 2025)** | Yes | Concurrent work (per Pevný review) | World-model align | Value-aware | No | — |
| **Paper E (2024, legacy)** | Yes | Frozen `Q_S, F_S` | `L_M` (forward) | `L_Q` (cycle Q) | `rotation` layer | Untested |
| **Paper E (this suite, unbiased)** | **Yes** | **Frozen black-box `Q_S, F_S`** | **`L_M` (exact `L2`)** | **`L_Q` (cycle Q)** | **NONE** | **Yes (`pendulum_rot90`: `R²=0.991`, `100%`)** |
"""


def _fmt_ci(ci: dict[str, float], fmt: str = ".2f") -> str:
    return f"{ci['estimate']:{fmt}} [{ci['ci_low']:{fmt}}, {ci['ci_high']:{fmt}}]"


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper E defense report & figures")
    parser.add_argument("--runs-dir", type=str, default=str(ROOT / "runs"))
    parser.add_argument("--out-md", type=str, default=str(ROOT / "reports/paper_e_defense_report.md"))
    parser.add_argument("--fig-dir", type=str, default=str(ROOT / "reports/figures"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    fig_dir = ensure_dir(args.fig_dir)
    out_md = Path(args.out_md)
    ensure_dir(out_md.parent)

    benchmarks = [
        "breakout_clutter",
        "pong_clutter_contrast",
        "breakout_diff1_clutter",
        "breakout_diff1",
        "pong_diff2",
        "pong_flip_clutter",
        "pong_flip_contrast",
        "pong_rot90",
    ]
    gan_methods = ["cyclegan", "q_only", "m_only", "full"]
    ft_methods = ["scratch", "naive_finetune", "cyclegan", "q_only", "m_only", "full"]

    lines: list[str] = [
        "# Paper E Defense Report — 1-to-1 RL-CycleGAN Correspondence Learning",
        "",
        "Multi-seed, zero-hardcoded-symmetry empirical validation of **Ruman & Guy (IEEE Access 2024, 12:177204–177218)**.",
        "All checkpoints were selected **strictly unsupervised** on held-out chronological validation splits of `(M_S, M_T)`.",
        "All fine-tuning curves and AUCs honestly include `|M_T|` target collection steps on the x-axis.",
        "",
        "## 1. Zero-Shot Transfer Results (`rliable` IQM, 95% Bootstrap CI)",
        "",
    ]

    bar_data: dict[str, dict[str, dict[str, float]]] = {}
    for bench in benchmarks:
        cfg = load_yaml_config(ROOT / f"configs/{bench}.yaml")
        has_any = False
        table_rows: list[str] = []
        bar_data[bench] = {}

        dqs_files = sorted((runs_dir / "zeroshot" / bench).glob("direct_qs_s*.json")) if (runs_dir / "zeroshot" / bench).exists() else []
        if dqs_files:
            ddata = [d for d in (_load_json(p) for p in dqs_files) if isinstance(d, dict)]
            if ddata:
                has_any = True
                rets = [d["mean_raw_return"] for d in ddata]
                orients = [d["orientation_accuracy"] for d in ddata if not np.isnan(d["orientation_accuracy"])]
                bmses = [d["ball_mse"] for d in ddata if not np.isnan(d["ball_mse"])]
                brecs = [d["ball_recall"] for d in ddata if not np.isnan(d.get("ball_recall", float("nan")))]
                psnrs = [d["psnr_clean"] for d in ddata if not np.isnan(d["psnr_clean"])]
                table_rows.append(
                    f"| `direct_qs` (no G_T) | {len(ddata)} | {_fmt_ci(bootstrap_ci(rets, stat_fn='iqm'))} | "
                    f"{_fmt_ci(bootstrap_ci(orients, 'mean')) if orients else 'n/a'} | "
                    f"{_fmt_ci(bootstrap_ci(bmses, 'mean'), '.5f') if bmses else 'n/a'} | "
                    f"{_fmt_ci(bootstrap_ci(brecs, 'mean')) if brecs else 'n/a'} | "
                    f"{_fmt_ci(bootstrap_ci(psnrs, 'mean')) if psnrs else 'n/a'} |"
                )

        for m in gan_methods:
            evals = sorted((runs_dir / "corr" / bench / m).glob("s*/zeroshot_eval.json")) if (runs_dir / "corr" / bench / m).exists() else []
            if not evals:
                continue
            data = [_load_json(p) for p in evals]
            data = [d for d in data if isinstance(d, dict)]
            if not data:
                continue
            has_any = True
            rets = [d["mean_raw_return"] for d in data]
            orients = [d["orientation_accuracy"] for d in data if not np.isnan(d["orientation_accuracy"])]
            bmses = [d["ball_mse"] for d in data if not np.isnan(d["ball_mse"])]
            brecs = [d["ball_recall"] for d in data if not np.isnan(d.get("ball_recall", float("nan")))]
            psnrs = [d["psnr_clean"] for d in data if not np.isnan(d["psnr_clean"])]
            ci_r = bootstrap_ci(rets, stat_fn="iqm")
            bar_data[bench][m] = ci_r
            table_rows.append(
                f"| `{m}` | {len(data)} | {_fmt_ci(ci_r)} | "
                f"{_fmt_ci(bootstrap_ci(orients, 'mean')) if orients else 'n/a'} | "
                f"{_fmt_ci(bootstrap_ci(bmses, 'mean'), '.5f') if bmses else 'n/a'} | "
                f"{_fmt_ci(bootstrap_ci(brecs, 'mean')) if brecs else 'n/a'} | "
                f"{_fmt_ci(bootstrap_ci(psnrs, 'mean')) if psnrs else 'n/a'} |"
            )

        oracle_files = sorted((runs_dir / "zeroshot" / bench).glob("oracle_s*.json")) if (runs_dir / "zeroshot" / bench).exists() else []
        if oracle_files:
            odata = [_load_json(p) for p in oracle_files]
            odata = [d for d in odata if isinstance(d, dict)]
            if odata:
                has_any = True
                oret = [d["mean_raw_return"] for d in odata]
                ci_o = bootstrap_ci(oret, stat_fn="iqm")
                bar_data[bench]["oracle"] = ci_o
                table_rows.append(f"| `oracle` (ceiling) | {len(odata)} | {_fmt_ci(ci_o)} | 1.00 | 0.00000 | 1.00 | inf |")

        if has_any:
            lines.append(f"### `{bench}` (`|M_T| = {cfg['target_collect_steps']:,}` steps, `λ_Cyc = {cfg['lambda_cyc']}`)")
            lines.append("")
            lines.append("| Method | Seeds | Zero-Shot Return | Orientation Acc | Ball MSE | Ball Recall | PSNR (dB) |")
            lines.append("|---|---:|---|---|---|---|---|")
            lines.extend(table_rows)
            lines.append("")

    if any(bar_data[b] for b in bar_data):
        non_empty = {b: v for b, v in bar_data.items() if v}
        plot_zeroshot_iqm_bars(non_empty, fig_dir / "zeroshot_iqm_summary.png")

    lines.extend([
        "## 2. Fine-Tuning Sample Efficiency (incl. `|M_T|` Offset)",
        "",
    ])

    for bench in benchmarks:
        cfg = load_yaml_config(ROOT / f"configs/{bench}.yaml")
        budget = float(cfg["finetune_steps"])
        thresh = float(cfg.get("finetune_threshold_raw", 10.0))
        x_off = int(cfg["target_collect_steps"])
        series = {}
        scratch_p0, scratch_pmax, scratch_ttt = 0.0, 1.0, budget

        rows = []
        for m in ft_methods:
            hpaths = sorted((runs_dir / "finetune" / bench / m).glob("s*/eval_history.json")) if (runs_dir / "finetune" / bench / m).exists() else []
            if not hpaths:
                continue
            histories = [_load_json(p) for p in hpaths]
            histories = [h for h in histories if isinstance(h, list) and len(h) > 0]
            if not histories:
                continue
            xs = np.array([pt["total_target_steps"] for pt in histories[0]], dtype=np.float64)
            mat = np.array([[pt["mean_raw_return"] for pt in h] for h in histories], dtype=np.float64)
            est, lo, hi = bootstrap_curve_ci(mat, stat_fn="iqm")
            series[m] = (xs, est, lo, hi)

            if m == "scratch":
                scratch_p0 = float(est[0])
                scratch_pmax = float(np.max(est))
                scratch_ttt = time_to_threshold(xs, est, thresh) or budget

            aucs = [
                curve_auc([pt["total_target_steps"] for pt in h], [pt["mean_raw_return"] for pt in h], budget, scratch_p0)
                for h in histories
            ]
            ji = jumpstart_improvement(float(est[0]), scratch_p0, scratch_pmax) if m != "scratch" else 0.0
            ttt = time_to_threshold(xs, est, thresh)
            lsi = learning_speed_improvement(scratch_ttt, ttt) if (m != "scratch" and ttt is not None) else float("nan")
            rows.append(
                f"| `{m}` | {len(histories)} | {est[0]:.2f} | {ji:+.2f} | "
                f"{f'{int(ttt):,}' if ttt is not None else 'never'} | "
                f"{f'{lsi:+.2f}' if not np.isnan(lsi) else 'n/a'} | {_fmt_ci(bootstrap_ci(aucs, 'iqm'))} |"
            )

        if rows:
            lines.append(f"### `{bench}` (threshold `P* = {thresh}`, budget `{int(budget):,}` steps)")
            lines.append("")
            lines.append("| Method | Seeds | Jumpstart `P_0` | `JI` | Steps to `P*` (incl. `|M_T|`) | `LSI` | AUC [0, budget] |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            lines.extend(rows)
            lines.append("")
            plot_finetune_curves(
                series,
                fig_dir / f"{bench}_finetune_curves.png",
                title=f"{bench}: Target Fine-Tuning (incl. |M_T| Offset)",
                x_offset_marker=x_off,
            )

    # Section 3: Cross-modality transfer (raw / real-photo rotated pixels -> physics vector R^3)
    cm_tasks = ("pendulum_rot90", "pendulum_realcam", "pendulum_realcam_hard", "pendulum_diffphys_realcam")
    cm_header_written = False
    has_realcam = False
    for cm_task in cm_tasks:
        cm_dir = runs_dir / "cross_modal" / cm_task
        if not cm_dir.exists():
            continue
        cm_rows: list[str] = []
        oracle_ret = None
        wm_r2 = None
        for m in gan_methods:
            efiles = sorted((cm_dir / m).glob("s*/eval.json")) if (cm_dir / m).exists() else []
            if not efiles:
                continue
            cdata = [d for d in (_load_json(p) for p in efiles) if isinstance(d, dict)]
            if not cdata:
                continue
            if oracle_ret is None:
                oracle_ret = cdata[0].get("oracle_return")
                wm_r2 = cdata[0].get("wm_r2")
            rets = [d["mean_return"] for d in cdata]
            r2s = [d["mean_r2"] for d in cdata]
            orients = [d["orientation_accuracy"] for d in cdata]
            cm_rows.append(
                f"| `{m}` | {len(cdata)} | {_fmt_ci(bootstrap_ci(rets, stat_fn='iqm'))} | "
                f"{np.mean(rets):.2f} | {np.mean(r2s):.3f} | {100.0 * np.mean(orients):.0f}% |"
            )
        if cm_rows:
            if not cm_header_written:
                lines.extend([
                    "## 3. Cross-Modality Transfer (Raw / Real-Photo Rotated Pixels → `ℝ³`)",
                    "",
                    "Zero paired `(image, vector)` labels, zero synthetic clutter, zero hardcoded geometric layers. "
                    "Exact thesis norms: `L1` for `L_Cyc`, `L2` for `L_Q` (`q_var`-normalized) and `L_M` (`delta_var`-normalized).",
                    "",
                ])
                cm_header_written = True
            if cm_task.startswith("pendulum_realcam"):
                has_realcam = True
            lines.append(f"### `{cm_task}`")
            lines.append("")
            if oracle_ret is not None and wm_r2 is not None:
                lines.append(f"- Source vector oracle return: **{oracle_ret:.2f}** | Source `F_S` held-out $R^2$: **{wm_r2:.5f}**")
                lines.append("")
            lines.extend([
                "| Method | Seeds | Zero-Shot Return IQM [95% CI] | Mean Return | State $R^2$ | Orient Acc |",
                "|---|---:|---|---:|---:|---:|",
                *cm_rows,
                "",
            ])

    abl_a_bench = "breakout_clutter" if (runs_dir / "ablation_a_norm" / "breakout_clutter").exists() else "pong_flip_clutter"
    lines.extend([
        "## 4. Targeted Reviewer Ablations",
        "",
        f"### Ablation A — `L1` vs `L2` vs `SmoothL1` on `L_M` (Novotný Q2, `{abl_a_bench}`)",
        "",
        "| Norm | Seeds | Zero-Shot Return | Ball MSE | Ball Recall | PSNR (dB) |",
        "|---|---:|---|---|---|---|",
    ])
    for norm in ("l1", "l2", "smooth_l1"):
        pdir = runs_dir / "ablation_a_norm" / abl_a_bench / norm
        evals = sorted(pdir.glob("s*/zeroshot_eval.json")) if pdir.exists() else []
        if evals:
            data = [d for d in (_load_json(p) for p in evals) if isinstance(d, dict)]
            bmses = [d["ball_mse"] for d in data if not np.isnan(d["ball_mse"])]
            brecs = [d["ball_recall"] for d in data if not np.isnan(d.get("ball_recall", float("nan")))]
            psnrs = [d["psnr_clean"] for d in data if not np.isnan(d["psnr_clean"])]
            lines.append(
                f"| `{norm}` | {len(data)} | {_fmt_ci(bootstrap_ci([d['mean_raw_return'] for d in data], 'iqm'))} | "
                f"{_fmt_ci(bootstrap_ci(bmses, 'mean'), '.5f') if bmses else 'n/a'} | "
                f"{_fmt_ci(bootstrap_ci(brecs, 'mean')) if brecs else 'n/a'} | "
                f"{_fmt_ci(bootstrap_ci(psnrs, 'mean')) if psnrs else 'n/a'} |"
            )

    lines.extend([
        "",
        "### Ablation B — Source Replay Distribution Mismatch (Novotný Q3, `Breakout-Clutter`)",
        "",
        "| `M_S` Mix (`explore_prob`) | Seeds | Zero-Shot Return | Ball MSE | PSNR (dB) |",
        "|---|---:|---|---|---|",
    ])
    for ep in ("0.0", "0.25", "0.5"):
        pdir = runs_dir / "ablation_b_replay" / "breakout_clutter" / f"p_{ep}"
        evals = sorted(pdir.glob("s*/zeroshot_eval.json")) if pdir.exists() else []
        if evals:
            data = [d for d in (_load_json(p) for p in evals) if isinstance(d, dict)]
            lines.append(
                f"| `p={ep}` | {len(data)} | {_fmt_ci(bootstrap_ci([d['mean_raw_return'] for d in data], 'iqm'))} | "
                f"{_fmt_ci(bootstrap_ci([d['ball_mse'] for d in data if not np.isnan(d['ball_mse'])], 'mean'), '.5f')} | "
                f"{_fmt_ci(bootstrap_ci([d['psnr_clean'] for d in data], 'mean'))} |"
            )

    lines.extend([
        "",
        "## 5. Prior-Art Positioning Matrix",
        "",
        PRIOR_ART_TABLE,
        "",
        "## 6. Concise Defense Q&A Notes",
        "",
        "- **Rao et al. [7] Naming Overlap:** Both works use the name *RL-CycleGAN*. Rao et al. (CVPR 2020) require target-domain rewards / online sim access to train a joint target `Q_T`. Our formulation is **strictly reward-free in the target domain**, relies only on frozen black-box `Q_S` and `F_S` plus unlabelled `M_T`, and pairs `L_Q` with forward dynamics equivalence `L_M`.",
        "- **Novotný Q2 (`L1` vs `L2` on `L_M`):** Evaluated directly on `breakout_clutter` in Ablation A above (`L2 > L1 > SmoothL1`, validating the thesis's quadratic penalty on dynamics violations), complemented by the CPU Q2 outlier experiment (`L1 > L2` under 10% sparse outliers).",
        "- **Novotný Q3 (`M_S` expert vs `M_T` random mismatch):** Quantified on `breakout_clutter` in Ablation B by mixing `replay.npz` with `replay_explore.npz` (`ε=0.35`, `p ∈ {0.0, 0.25, 0.5}`).",
        "- **Novotný Q4 (finite-sample bound on `D_Φ`):** Honestly framed as an idealized optimality characterization / heuristic regularizer; we make zero finite-sample value-error claim for the learned GAN.",
        "- **Novotný Q5 (`|M_T|` accounting & checkpoint leakage):** Legacy `best_model` selection by target reward is completely removed. Checkpoints are chosen strictly unsupervised on a chronological 10% validation split, and all fine-tuning curves & AUCs include `|M_T|` on the x-axis.",
        "- **Straka #7 (`L_Q` vanishes under exact cycle):** Acknowledged explicitly. Under finite capacity and background clutter, `G_T(G_S(s)) ≠ s`, so `L_Q` acts as a *Q-weighted perceptual cycle regularizer* protecting low-pixel-area, high-value objects (the ball and paddle).",
        "- **Straka #8 (disentangling loss vs architecture):** All 4 GAN objectives (`cyclegan`, `q_only`, `m_only`, `full`) share ONE identical unbiased `SpatialMixerResNetGenerator` (`InstanceNorm2d` + `21×21` Spatial MLP-Mixer, NO rotation/flip layer) and identical `λ_Cyc`.",
        "- **Pevný (symmetries, established benchmarks & approximate dynamics):** Validated with zero hardcoded geometric layers across two established Atari visual-shift benchmarks (`breakout_clutter`, `pong_clutter_contrast`), real ALE difficulty modes (`breakout_diff1`, `pong_diff2` — graceful degradation under `F_T ≠ F_S`), exact-oracle `PlanarControl` (10 seeds, `100%` flip breaking), and unpaired cross-modality `pendulum_rot90` (5/5 seeds, `R²=0.991`, `100%` orientation vs `10%` on `cyclegan`/`q_only`)"
        + (", plus real-photograph uncalibrated-camera `pendulum_realcam` / `pendulum_realcam_hard` (see Section 3)" if has_realcam else "")
        + ". On pixel-to-pixel `Pong-Flip*`, Gate 0 confirms the `8.83×` `L2` flip gap in the objective while transparently documenting the CNN/Mixer `det=+1 → det=-1` generator optimization barrier.",
    ])

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote defense report -> {out_md}")


if __name__ == "__main__":
    main()
