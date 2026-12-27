import numpy as np

from one_to_one.envs.shifted_wrappers import flip_pong_playfield
from one_to_one.evaluation.metrics import (
    bootstrap_ci,
    compute_translation_diagnostics,
    curve_auc,
    interquartile_mean,
    jumpstart_improvement,
    learning_speed_improvement,
)


def test_rliable_iqm_and_bootstrap_ci():
    vals = [1.0, 2.0, 3.0, 4.0, 100.0]
    iqm = interquartile_mean(vals)
    assert 2.0 <= iqm <= 4.0  # robust against outlier 100.0
    ci = bootstrap_ci(vals, stat_fn="iqm", n_resamples=500, seed=0)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_transfer_metrics_and_offset_auc():
    assert abs(jumpstart_improvement(10.0, -20.0, 20.0) - 0.75) < 1e-9
    assert abs(learning_speed_improvement(100.0, 40.0) - 0.6) < 1e-9

    # Honest offset: starting at 20k with 20.0 vs 0k with 20.0 must be lower!
    auc_free = curve_auc([0, 100_000], [20.0, 20.0], budget=100_000, baseline_return_during_offset=-20.0)
    auc_paid = curve_auc([20_000, 100_000], [20.0, 20.0], budget=100_000, baseline_return_during_offset=-20.0)
    assert abs(auc_free - 20.0) < 1e-3
    assert auc_paid < 13.0


def test_orientation_diagnostic_detects_vertical_flip():
    clean = np.full((4, 84, 84), 87, dtype=np.uint8)
    clean[:, 20:26, 70:74] = 147  # asymmetric paddle near top
    d_ok = compute_translation_diagnostics(clean, clean, "pong_flip_contrast")
    d_bad = compute_translation_diagnostics(flip_pong_playfield(clean), clean, "pong_flip_contrast")
    inverted_flipped = np.clip(245.0 - 0.90 * flip_pong_playfield(clean).astype(np.float32), 0, 255).astype(np.uint8)
    d_inv = compute_translation_diagnostics(inverted_flipped, clean, "pong_flip_contrast")
    assert d_ok["orientation_correct"] == 1.0
    assert d_bad["orientation_correct"] == 0.0
    assert d_inv["orientation_correct"] == 0.0

    # Constant collapsed template must score 0.0 on both flip and rot90
    blank = np.full((4, 84, 84), 87, dtype=np.uint8)
    assert compute_translation_diagnostics(blank, clean, "pong_flip_contrast")["orientation_correct"] == 0.0
    assert compute_translation_diagnostics(blank, clean, "pong_rot90")["orientation_correct"] == 0.0

    # Upside-down paddles with identical static anti-aliased bottom wall at row 77 must score 0.0
    clean_wall = clean.copy()
    clean_wall[:, 77, :] = 147  # static bottom wall shading
    flipped_same_wall = flip_pong_playfield(clean).copy()
    flipped_same_wall[:, 77, :] = 147
    assert compute_translation_diagnostics(flipped_same_wall, clean_wall, "pong_flip_contrast")["orientation_correct"] == 0.0
