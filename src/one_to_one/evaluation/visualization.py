"""Publication-quality visual grids, IQM bar plots, and fine-tuning learning curves."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@torch.no_grad()
def save_train_preview_grid(
    g_t: torch.nn.Module,
    g_s: torch.nn.Module,
    s_t_batch: torch.Tensor,
    s_s_batch: torch.Tensor,
    out_path: str | Path,
) -> None:
    """Save 6-column preview: Target | G_T(T) | G_S(G_T(T)) | Source | G_S(S) | G_T(G_S(S))."""
    was_t = g_t.training
    was_s = g_s.training
    g_t.eval()
    g_s.eval()

    fake_s = g_t.translate_stack(s_t_batch)
    recon_t = g_s.translate_stack(fake_s)
    fake_t = g_s.translate_stack(s_s_batch)
    recon_s = g_t.translate_stack(fake_t)

    n = min(4, s_t_batch.shape[0])
    cols = [
        ("Target", s_t_batch[:n, -1]),
        ("G_T(T)", fake_s[:n, -1]),
        ("G_S(G_T(T))", recon_t[:n, -1]),
        ("Source", s_s_batch[:n, -1]),
        ("G_S(S)", fake_t[:n, -1]),
        ("G_T(G_S(S))", recon_s[:n, -1]),
    ]
    fig, axes = plt.subplots(n, 6, figsize=(12, 2.1 * n))
    if n == 1:
        axes = axes[None, :]
    for r in range(n):
        for c, (title, tensor) in enumerate(cols):
            img = tensor[r].detach().float().clamp(0.0, 1.0).cpu().numpy()
            axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(title, fontsize=10, fontweight="bold")
    plt.tight_layout(pad=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if was_t:
        g_t.train()
    if was_s:
        g_s.train()


def save_shift_sanity_strip(
    strips: Sequence[tuple[str, np.ndarray, np.ndarray]],
    out_path: str | Path,
) -> None:
    """Save clean vs shifted visual sanity strip for Gate 0 inspection."""
    n = len(strips)
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.7 * n))
    if n == 1:
        axes = axes[None, :]
    for r, (name, clean, shifted) in enumerate(strips):
        diff = np.abs(shifted.astype(np.float32) - clean.astype(np.float32))
        axes[r, 0].imshow(clean, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title(f"{name}: Clean Source", fontsize=9)
        axes[r, 1].imshow(shifted, cmap="gray", vmin=0, vmax=255)
        axes[r, 1].set_title(f"{name}: Shifted Target", fontsize=9)
        axes[r, 2].imshow(diff, cmap="magma", vmin=0, vmax=255)
        axes[r, 2].set_title("|Diff|", fontsize=9)
        for c in range(3):
            axes[r, c].axis("off")
    plt.tight_layout(pad=0.4)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_comparison_grid(
    columns: Sequence[tuple[str, Sequence[np.ndarray]]],
    out_path: str | Path,
    title: str | None = None,
) -> None:
    """Save side-by-side grid: Target | CycleGAN | Q-only | M-only | Full | True Source."""
    n_cols = len(columns)
    n_rows = len(columns[0][1])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.0 * n_cols, 2.1 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]
    for c, (label, imgs) in enumerate(columns):
        for r in range(n_rows):
            img = np.asarray(imgs[r], dtype=np.float32)
            vmax = 255.0 if img.max() > 1.5 else 1.0
            axes[r, c].imshow(img, cmap="gray", vmin=0.0, vmax=vmax)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(label, fontsize=10, fontweight="bold")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_zeroshot_iqm_bars(
    data: Mapping[str, Mapping[str, dict[str, float]]],
    out_path: str | Path,
    ylabel: str = "Zero-shot Raw Return (IQM, 95% CI)",
    title: str = "Zero-Shot Transfer Performance",
) -> None:
    """Grouped bar chart of IQM + 95% CI across benchmarks (outer keys) and methods (inner)."""
    benchmarks = list(data.keys())
    methods = list(next(iter(data.values())).keys())
    x = np.arange(len(benchmarks))
    width = 0.8 / max(len(methods), 1)
    palette = ["#7f8c8d", "#3498db", "#e67e22", "#9b59b6", "#2ecc71", "#1a1a1a"]

    fig, ax = plt.subplots(figsize=(max(7.5, 3.0 * len(benchmarks)), 4.6))
    for i, m in enumerate(methods):
        ests = [data[b][m]["estimate"] if m in data[b] else 0.0 for b in benchmarks]
        lo_err = [max(0.0, data[b][m]["estimate"] - data[b][m]["ci_low"]) if m in data[b] else 0.0 for b in benchmarks]
        hi_err = [max(0.0, data[b][m]["ci_high"] - data[b][m]["estimate"]) if m in data[b] else 0.0 for b in benchmarks]
        offset = (i - 0.5 * (len(methods) - 1)) * width
        ax.bar(
            x + offset,
            ests,
            width=width * 0.92,
            yerr=[lo_err, hi_err],
            capsize=3,
            label=m,
            color=palette[i % len(palette)],
            edgecolor="white",
            linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    ax.legend(frameon=True, fontsize=9, ncol=min(3, len(methods)))
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_finetune_curves(
    series: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: str | Path,
    title: str,
    x_offset_marker: int | None = None,
    ylabel: str = "Raw Return (IQM, 95% CI)",
) -> None:
    """Plot multi-seed IQM + 95% CI learning curves with explicit |M_T| x-axis offset."""
    colors = {
        "scratch": "#34495e",
        "naive_finetune": "#e74c3c",
        "cyclegan": "#7f8c8d",
        "q_only": "#e67e22",
        "m_only": "#2980b9",
        "full": "#27ae60",
    }
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for name, (xs, est, lo, hi) in series.items():
        col = colors.get(name, None)
        ax.plot(xs / 1000.0, est, label=name, linewidth=2.0, color=col)
        ax.fill_between(xs / 1000.0, lo, hi, alpha=0.18, color=col)
    if x_offset_marker is not None and x_offset_marker > 0:
        ax.axvline(
            x_offset_marker / 1000.0,
            color="#555555",
            linestyle=":",
            linewidth=1.4,
            label=f"|M_T| = {x_offset_marker // 1000}k steps",
        )
    ax.set_xlabel("Total Target Environment Steps (×1,000, incl. |M_T|)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
