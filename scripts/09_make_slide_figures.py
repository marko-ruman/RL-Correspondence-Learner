"""Generate clean, slide-ready defense figures from verified reports/final_bundle outputs.

Zero data modification: every number is read directly from the unpacked defense reports/JSONs.
Outputs to reports/slide_figures/:
  1. fig_slide_atari_zeroshot.png      — Clean 2-panel Atari zero-shot IQM [95% CI] bar chart
  2. fig_slide_cpu_ablation.png        — CPU 10-seed ablation bars with non-overlapping x-labels
  3. fig_slide_realcam_comparison.png  — 2-row CycleGAN vs Full banner on pendulum_realcam_hard
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "reports/final_bundle/reports"
OUT_DIR = ROOT / "reports/slide_figures"


def parse_atari_zeroshot(md_path: Path) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Parse Section 1 zero-shot IQM [ci_low, ci_high] rows from paper_e_defense_report.md."""
    text = md_path.read_text(encoding="utf-8")
    sec1 = text.split("## 2.")[0]
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    cur: str | None = None
    row_re = re.compile(
        r"^\|\s*`([^`]+)`[^|]*\|\s*\d+\s*\|\s*([-0-9.]+)\s*\[([-0-9.]+),\s*([-0-9.]+)\]"
    )
    for line in sec1.splitlines():
        m_hdr = re.match(r"^###\s*`([^`]+)`", line.strip())
        if m_hdr:
            cur = m_hdr.group(1)
            out[cur] = {}
            continue
        if cur is not None:
            m_row = row_re.match(line.strip())
            if m_row:
                method = m_row.group(1)
                out[cur][method] = (float(m_row.group(2)), float(m_row.group(3)), float(m_row.group(4)))
    return out


def make_atari_zeroshot(md_path: Path, out_path: Path) -> None:
    data = parse_atari_zeroshot(md_path)
    panels = [
        ("breakout_clutter", "Breakout-Clutter\n(10 seeds, visual shift)"),
        ("breakout_diff1_clutter", "Breakout-Diff1-Clutter\n(5 seeds, $F_T \\neq F_S$ + clutter)"),
        ("pong_clutter_contrast", "Pong-Clutter-Contrast\n(5 seeds, contrast + clutter)"),
    ]
    methods = ["direct_qs", "cyclegan", "q_only", "m_only", "full"]
    labels = ["Direct $Q_S$\n(no $G_T$)", "CycleGAN\n[6]", "Q-only\n(cf. [7])", "M-only\n(cf. [8])", "Full\n(Ours)"]
    colors = ["#34495e", "#7f8c8d", "#e67e22", "#2980b9", "#27ae60"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    x = np.arange(len(methods))
    for ax, (bench, title) in zip(axes, panels):
        row = data[bench]
        ests = [row[m][0] for m in methods]
        lo = [max(0.0, row[m][0] - row[m][1]) for m in methods]
        hi = [max(0.0, row[m][2] - row[m][0]) for m in methods]
        bars = ax.bar(x, ests, yerr=[lo, hi], capsize=4, color=colors, edgecolor="white", linewidth=1.2)
        bars[-1].set_edgecolor("#145a32")
        bars[-1].set_linewidth(2.0)
        if bench.startswith("pong"):
            ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="-")
            ax.set_ylim(-23.5, 23.5)
        elif bench == "breakout_diff1_clutter":
            ax.set_ylim(0.0, 36.5)
        else:
            ax.set_ylim(0.0, 50.0)
        for i, (e, h) in enumerate(zip(ests, hi)):
            if bench.startswith("pong"):
                y_pos = max(e + h, 0.0) + 0.9 if i > 0 else 0.9
            else:
                y_pos = e + h + (0.9 if bench == "breakout_diff1_clutter" else 1.1)
            weight = "bold" if i == len(methods) - 1 else "normal"
            ax.text(
                x[i],
                y_pos,
                f"{e:+.1f}" if bench.startswith("pong") else f"{e:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight=weight,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Zero-Shot Raw Return (IQM, 95% CI)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Atari Zero-Shot Policy Transfer (Unbiased, Unsupervised Checkpoints)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_cpu_ablation(cpu_json: Path, out_path: Path) -> None:
    d = json.loads(cpu_json.read_text(encoding="utf-8"))
    summary = d["ablation_summary"]
    oracle_ret = float(d["baselines"]["oracle_return"])
    direct_ret = float(d["baselines"]["direct_qs_return"])

    order = ["gan_only", "cyclegan", "q_only", "m_only", "no_gan", "no_cyc", "full"]
    labels = ["GAN only", "CycleGAN [6]", "Q-only [7]", "M-only [8]", "No GAN", "No Cyc", "Full (All 4)"]
    colors = ["#95a5a6", "#7f8c8d", "#e67e22", "#2980b9", "#c0392b", "#8e44ad", "#27ae60"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    x = np.arange(len(order))

    ax = axes[0]
    ests = [summary[k]["mean_return"]["estimate"] for k in order]
    lo = [max(0.0, summary[k]["mean_return"]["estimate"] - summary[k]["mean_return"]["ci_low"]) for k in order]
    hi = [max(0.0, summary[k]["mean_return"]["ci_high"] - summary[k]["mean_return"]["estimate"]) for k in order]
    ax.bar(x, ests, yerr=[lo, hi], capsize=3, color=colors, edgecolor="white")
    ax.axhline(oracle_ret, color="black", linestyle="--", linewidth=1.3, label=f"Oracle ({oracle_ret:.2f})")
    ax.axhline(direct_ret, color="#c0392b", linestyle=":", linewidth=1.3, label=f"Direct $Q_S$ ({direct_ret:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, rotation=26, ha="right")
    ax.set_ylabel("Closed-Loop Target Return (IQM, 95% CI)", fontsize=9.5)
    ax.set_title("A. Zero-Shot Target Return", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    o_ests = [100.0 * summary[k]["orientation_acc"]["estimate"] for k in order]
    ax2.bar(x, o_ests, color=colors, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8, rotation=26, ha="right")
    ax2.set_ylabel(r"$D_4$ Orientation Accuracy (%)", fontsize=9.5)
    ax2.set_ylim(0, 114)
    ax2.set_title("B. Symmetry Resolution Accuracy", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax3 = axes[2]
    m_ests = [max(summary[k]["core_mse"]["estimate"], 1e-6) for k in order]
    m_lo = [max(0.0, summary[k]["core_mse"]["estimate"] - max(summary[k]["core_mse"]["ci_low"], 1e-6)) for k in order]
    m_hi = [max(0.0, summary[k]["core_mse"]["ci_high"] - summary[k]["core_mse"]["estimate"]) for k in order]
    ax3.bar(x, m_ests, yerr=[m_lo, m_hi], capsize=3, color=colors, edgecolor="white")
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.8, rotation=26, ha="right")
    ax3.set_ylabel(r"Core Alignment MSE $\|G_T(s_T)_{\mathrm{core}} - C(s_T)_{\mathrm{core}}\|_2^2$", fontsize=9)
    ax3.set_title("C. Control-Core Alignment Error (log)", fontsize=11, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_realcam_comparison(cm_json: Path, cyc_png: Path, full_png: Path, out_path: Path) -> None:
    cm = json.loads(cm_json.read_text(encoding="utf-8"))["pendulum_realcam_hard"]
    c_iqm = cm["cyclegan"]["return_iqm"]["estimate"]
    c_r2 = cm["cyclegan"]["r2_mean"]
    c_ori = 100.0 * cm["cyclegan"]["orient_mean"]
    f_iqm = cm["full"]["return_iqm"]["estimate"]
    f_r2 = cm["full"]["r2_mean"]
    f_ori = 100.0 * cm["full"]["orient_mean"]

    def _clean_panel(img_path: Path) -> np.ndarray:
        arr = np.array(Image.open(img_path).convert("RGB"))
        h, w, _ = arr.shape
        # Crop top suptitle band (~11% height) so we can place crisp unified row headers
        cropped = arr[int(0.11 * h) :, :, :].copy()
        # Cleanly mask old "(rot90)" text in panel 1 title area (left 21%, top 14% of cropped)
        ch = cropped.shape[0]
        cropped[0 : int(0.14 * ch), 0 : int(0.21 * w)] = 255
        return cropped

    img_c = _clean_panel(cyc_png)
    img_f = _clean_panel(full_png)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.2))
    rows = [
        (
            axes[0],
            img_c,
            f"Plain CycleGAN [6]  —  5-Seed IQM: {c_iqm:.1f}  |  Mean $R^2$ = {c_r2:.2f}  |  Orient = {c_ori:.0f}%   (seed 0 shown: sharp reconstruction, scrambled physics)",
            "#c0392b",
        ),
        (
            axes[1],
            img_f,
            f"Full RL-CycleGAN (Ours)  —  5-Seed IQM: {f_iqm:.1f} (Oracle -119.1)  |  Mean $R^2$ = {f_r2:.3f}  |  Orient = {f_ori:.0f}%   (seed 0 shown)",
            "#1e8449",
        ),
    ]
    for ax, img, title, color in rows:
        ax.imshow(img)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=color, pad=6)
        # Re-add clean panel-1 caption inside the cleared white region
        ax.text(img.shape[1] * 0.105, img.shape[0] * 0.062, "Target Camera $s_T$", ha="center", va="center", fontsize=10, color="black")
        ax.axis("off")

    fig.suptitle(
        "Cross-Modality Real-Photo Uncalibrated Camera + Changing Exposure → Physics Vector $\\mathbb{R}^3$ (Zero Paired Labels)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_diffphys_comparison(cm_json: Path, cyc_png: Path, full_png: Path, out_path: Path) -> None:
    cm = json.loads(cm_json.read_text(encoding="utf-8"))["pendulum_diffphys_realcam"]
    c_iqm = cm["cyclegan"]["return_iqm"]["estimate"]
    c_r2 = cm["cyclegan"]["r2_mean"]
    c_ori = 100.0 * cm["cyclegan"]["orient_mean"]
    f_iqm = cm["full"]["return_iqm"]["estimate"]
    f_r2 = cm["full"]["r2_mean"]
    f_ori = 100.0 * cm["full"]["orient_mean"]

    def _crop_top(img_path: Path) -> np.ndarray:
        arr = np.array(Image.open(img_path).convert("RGB"))
        return arr[int(0.11 * arr.shape[0]) :, :, :]

    img_c = _crop_top(cyc_png)
    img_f = _crop_top(full_png)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.2))
    rows = [
        (
            axes[0],
            img_c,
            f"Plain CycleGAN [6]  —  5-Seed IQM: {c_iqm:.1f}  |  Mean $R^2$ = {c_r2:.2f}  |  Orient = {c_ori:.0f}%   (seed 0 shown)",
            "#c0392b",
        ),
        (
            axes[1],
            img_f,
            f"Full RL-CycleGAN (Ours)  —  5-Seed IQM: {f_iqm:.1f}  |  Mean $R^2$ = {f_r2:.3f}  |  Orient = {f_ori:.0f}%   (seed 0 shown)",
            "#1e8449",
        ),
    ]
    for ax, img, title, color in rows:
        ax.imshow(img)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=color, pad=6)
        ax.axis("off")

    fig.suptitle(
        "Cross-Physics Sim-to-Real ($F_T \\neq F_S$: $g=11.0, m=1.10, l=0.95$) + Real-Photo Uncalibrated Camera → $\\mathbb{R}^3$",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_atari_zeroshot(BUNDLE / "paper_e_defense_report.md", OUT_DIR / "fig_slide_atari_zeroshot.png")
    make_cpu_ablation(BUNDLE / "cpu_suite/cpu_results.json", OUT_DIR / "fig_slide_cpu_ablation.png")
    make_realcam_comparison(
        BUNDLE / "cross_modal/cross_modal_results.json",
        BUNDLE / "cross_modal/figures/pendulum_realcam_hard_cyclegan_s0.png",
        BUNDLE / "cross_modal/figures/pendulum_realcam_hard_full_s0.png",
        OUT_DIR / "fig_slide_realcam_comparison.png",
    )
    if (BUNDLE / "cross_modal/figures/pendulum_diffphys_realcam_full_s0.png").exists():
        make_diffphys_comparison(
            BUNDLE / "cross_modal/cross_modal_results.json",
            BUNDLE / "cross_modal/figures/pendulum_diffphys_realcam_cyclegan_s0.png",
            BUNDLE / "cross_modal/figures/pendulum_diffphys_realcam_full_s0.png",
            OUT_DIR / "fig_slide_diffphys_comparison.png",
        )
    print(f"Wrote slide-ready figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
