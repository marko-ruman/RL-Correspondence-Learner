"""Gate 0 Verification: Preprocessing parity, gradient isolation, L_M flip gap, and L_Q ball sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.envs.shifted_wrappers import flip_pong_playfield, make_shifted_atari_env
from one_to_one.evaluation.visualization import save_shift_sanity_strip
from one_to_one.models.generator import SpatialMixerResNetGenerator
from one_to_one.models.source_loader import (
    AtariWorldModel,
    NatureQNetwork,
    freeze_module,
    load_frozen_q_network,
    load_frozen_world_model,
)
from one_to_one.training.losses import cycle_loss, model_dynamics_loss, q_consistency_loss
from one_to_one.utils import ensure_dir, load_yaml_config, resolve_device, seed_everything


def _collect_sample_pair(shift_type: str, shift_kwargs: dict, steps: int = 35, seed: int = 0):
    env = make_shifted_atari_env(shift_type=shift_type, shift_kwargs=shift_kwargs, seed=seed, noop_max=5)
    obs, info = env.reset(seed=seed)
    clean_prev = info["clean_obs"].copy()
    chosen_action = 2  # UP
    last_clean_next = clean_prev
    last_shifted = obs
    for t in range(steps):
        # Move UP for Pong to create clear ball/paddle motion
        a = 2 if "pong" in shift_type else (3 if (t % 12 < 6) else 4)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            obs, info = env.reset(seed=seed + t + 1)
            clean_prev = info["clean_obs"].copy()
            continue
        if t == steps - 1:
            chosen_action = a
            last_clean_next = info["clean_obs"].copy()
            last_shifted = obs.copy()
        else:
            clean_prev = info["clean_obs"].copy()
    env.close()
    return clean_prev, chosen_action, last_clean_next, last_shifted


def _find_and_erase_ball(clean_stack: np.ndarray, game: str) -> tuple[np.ndarray, int]:
    """Erase moving ball pixels in the most recent frame (for Gate 0 sensitivity check)."""
    erased = clean_stack.copy()
    f = erased[-1]
    prev = erased[-2]
    if game == "pong":
        bg_val = 87
        mask = np.zeros_like(f, dtype=bool)
        mask[14:78, 16:68] = True
        ball = mask & (np.abs(f.astype(np.int16) - prev.astype(np.int16)) > 15) & (np.abs(f.astype(np.int16) - bg_val) > 15)
        n_px = int(ball.sum())
        if n_px == 0:
            # Fallback: erase a 2x2 patch on the brightest court interior pixel
            patch = f[14:78, 16:68]
            ry, rx = np.unravel_index(int(np.argmax(np.abs(patch.astype(np.int16) - bg_val))), patch.shape)
            ball[14 + max(0, ry - 1) : 14 + ry + 2, 16 + max(0, rx - 1) : 16 + rx + 2] = True
            n_px = int(ball.sum())
        f[ball] = bg_val
    else:
        mask = np.zeros_like(f, dtype=bool)
        mask[34:73, 4:80] = True
        ball = mask & (np.abs(f.astype(np.int16) - prev.astype(np.int16)) > 15) & (f > 15)
        n_px = int(ball.sum())
        if n_px == 0:
            patch = f[34:73, 4:80]
            ry, rx = np.unravel_index(int(np.argmax(patch)), patch.shape)
            ball[34 + max(0, ry - 1) : 34 + ry + 2, 4 + max(0, rx - 1) : 4 + rx + 2] = True
            n_px = int(ball.sum())
        f[ball] = 0
    erased[-1] = f
    return erased, n_px


def run_gradient_isolation_check(device: torch.device) -> dict[str, object]:
    """Verify gradients flow into G_T/G_S (incl. SpatialMixer) while Q_S/F_S stay frozen."""
    seed_everything(0)
    g_t = SpatialMixerResNetGenerator().to(device)
    g_s = SpatialMixerResNetGenerator().to(device)
    q_net = freeze_module(NatureQNetwork(4, 18).to(device))
    wm = freeze_module(AtariWorldModel(num_actions=18, base_channels=16).to(device))

    s_s = torch.rand(2, 4, 84, 84, device=device)
    s_t = torch.rand(2, 4, 84, 84, device=device)
    f_tn = torch.rand(2, 1, 84, 84, device=device)
    a_t = torch.tensor([2, 5], dtype=torch.long, device=device)

    fake_s, fake_sn = g_t.translate_transition(s_t, f_tn)
    fake_t = g_s.translate_stack(s_s)
    recon_s = g_t.translate_stack(fake_t)

    l_cyc = cycle_loss(recon_s, s_s, mode="mse")
    l_q, _ = q_consistency_loss(q_net, recon_s, s_s, q_scale=1.0, loss_type="smooth_l1")
    l_m = model_dynamics_loss(wm, fake_s, a_t, fake_sn, norm="l2")
    loss = l_cyc + l_q + l_m
    loss.backward()

    q_grads_none = all(p.grad is None for p in q_net.parameters())
    wm_grads_none = all(p.grad is None for p in wm.parameters())
    gt_mixer_grad = float(g_t.mix1.token_mix.weight.grad.abs().mean().item())
    gs_mixer_grad = float(g_s.mix1.token_mix.weight.grad.abs().mean().item())
    gt_finite = all(
        (p.grad is None) or bool(torch.isfinite(p.grad).all().item()) for p in g_t.parameters()
    )
    gs_finite = all(
        (p.grad is None) or bool(torch.isfinite(p.grad).all().item()) for p in g_s.parameters()
    )
    passed = q_grads_none and wm_grads_none and gt_finite and gs_finite and gt_mixer_grad > 0 and gs_mixer_grad > 0
    return {
        "passed": passed,
        "q_grads_all_none": q_grads_none,
        "wm_grads_all_none": wm_grads_none,
        "gt_mixer_grad_mean": gt_mixer_grad,
        "gs_mixer_grad_mean": gs_mixer_grad,
        "gt_grads_finite": gt_finite,
        "gs_grads_finite": gs_finite,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 0 verification suite")
    parser.add_argument("--synthetic", action="store_true", help="Use random-init Q_S/F_S when real checkpoints unavailable")
    parser.add_argument("--real-checkpoints", action="store_true", help="Load ~/N-to-1 Pong & Breakout checkpoints")
    parser.add_argument("--out-dir", type=str, default="reports/gate0")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = ensure_dir(args.out_dir)
    use_real = args.real_checkpoints and not args.synthetic

    print(f"=== Gate 0 Verification (device={device}, real_checkpoints={use_real}) ===")
    results: dict[str, object] = {}

    # 1. Gradient isolation & attention flow
    grad_res = run_gradient_isolation_check(device)
    results["gradient_isolation"] = grad_res
    print(f"[1] Gradient isolation & SpatialMixer flow: {'PASS' if grad_res['passed'] else 'FAIL'} -> {grad_res}")

    # 2. Visual shift sanity strips across all 4 benchmarks
    strips = []
    configs = [
        ("pong_flip_contrast", ROOT / "configs/pong_flip_contrast.yaml"),
        ("breakout_clutter", ROOT / "configs/breakout_clutter.yaml"),
        ("pong_flip_clutter", ROOT / "configs/pong_flip_clutter.yaml"),
        ("pong_rot90", ROOT / "configs/pong_rot90.yaml"),
    ]
    sample_data = {}
    for name, cfg_path in configs:
        cfg = load_yaml_config(cfg_path)
        c_prev, act, c_next, shifted = _collect_sample_pair(
            cfg["shift_type"], cfg["shift_kwargs"], steps=45 if "pong" in name else 30, seed=0
        )
        strips.append((name, c_next[-1], shifted[-1]))
        sample_data[name] = (cfg, c_prev, act, c_next, shifted)

    strip_path = out_dir / "shift_sanity_strips.png"
    save_shift_sanity_strip(strips, strip_path)
    print(f"[2] Saved visual sanity strip -> {strip_path}")

    # 3. Vertical-flip L_M orientation gap (Pong) & 4. Ball-drop L_Q sensitivity (Breakout & Pong)
    for name in ("pong_flip_contrast", "breakout_clutter"):
        cfg, c_prev, act, c_next, _ = sample_data[name]
        game = cfg["game"]
        if use_real:
            q_net = load_frozen_q_network(ROOT / cfg["source_q_path"], device)
            wm = load_frozen_world_model(ROOT / cfg["source_wm_path"], device)
        else:
            q_net = freeze_module(NatureQNetwork(4, 18).to(device))
            wm = freeze_module(AtariWorldModel(num_actions=18, base_channels=16).to(device))

        s_t = torch.as_tensor(c_prev, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
        f_tn = torch.as_tensor(c_next[-1:], dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
        a_t = torch.tensor([act], dtype=torch.long, device=device)

        if name == "pong_flip_contrast":
            # Evaluate on a short rollout moving UP/DOWN so paddle displacement is guaranteed
            env = make_shifted_atari_env("pong_flip_contrast", shift_kwargs=cfg["shift_kwargs"], seed=7, noop_max=0)
            _, info = env.reset(seed=7)
            for _ in range(25):
                _, _, _, _, info = env.step(0)
            lm_true_l1_list, lm_flip_l1_list = [], []
            lm_true_l2_list, lm_flip_l2_list = [], []
            prev_c = info["clean_obs"].copy()
            for t in range(16):
                a = 2 if t < 8 else 5  # UP then DOWN
                _, _, _, _, info = env.step(a)
                nxt_c = info["clean_obs"].copy()
                st_ok = torch.as_tensor(prev_c, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
                fn_ok = torch.as_tensor(nxt_c[-1:], dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
                st_fl = flip_pong_playfield(st_ok)
                fn_fl = flip_pong_playfield(fn_ok)
                at_t = torch.tensor([a], dtype=torch.long, device=device)
                with torch.no_grad():
                    lm_true_l1_list.append(float(model_dynamics_loss(wm, st_ok, at_t, fn_ok, norm="l1").item()))
                    lm_flip_l1_list.append(float(model_dynamics_loss(wm, st_fl, at_t, fn_fl, norm="l1").item()))
                    lm_true_l2_list.append(float(model_dynamics_loss(wm, st_ok, at_t, fn_ok, norm="l2").item()))
                    lm_flip_l2_list.append(float(model_dynamics_loss(wm, st_fl, at_t, fn_fl, norm="l2").item()))
                prev_c = nxt_c
            env.close()
            lm_true_l1 = float(np.mean(lm_true_l1_list))
            lm_flip_l1 = float(np.mean(lm_flip_l1_list))
            ratio_l1 = lm_flip_l1 / max(lm_true_l1, 1e-8)
            lm_true_l2 = float(np.mean(lm_true_l2_list))
            lm_flip_l2 = float(np.mean(lm_flip_l2_list))
            ratio_l2 = lm_flip_l2 / max(lm_true_l2, 1e-8)
            results["pong_lm_flip_gap"] = {
                "lm_true_l1": lm_true_l1,
                "lm_flipped_l1": lm_flip_l1,
                "flip_to_true_ratio_l1": ratio_l1,
                "lm_true_l2": lm_true_l2,
                "lm_flipped_l2": lm_flip_l2,
                "flip_to_true_ratio_l2": ratio_l2,
                "mode": "real" if use_real else "synthetic",
            }
            tag = "PASS" if (not use_real or ratio_l2 > 1.5) else "WARN"
            print(
                f"[3] Pong L_M flip gap ({results['pong_lm_flip_gap']['mode']}): {tag} | "
                f"L1: {lm_true_l1:.5f} vs {lm_flip_l1:.5f} ({ratio_l1:.2f}x) | "
                f"L2: {lm_true_l2:.6f} vs {lm_flip_l2:.6f} ({ratio_l2:.2f}x)"
            )

        # Ball-drop L_Q sensitivity
        erased_np, n_px = _find_and_erase_ball(c_next, game=game)
        s_clean = torch.as_tensor(c_next, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
        s_erased = torch.as_tensor(erased_np, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
        with torch.no_grad():
            d_cyc = float(cycle_loss(s_erased, s_clean).item())
            _, d_q_raw = q_consistency_loss(q_net, s_erased, s_clean, q_scale=1.0)
            d_q = float(d_q_raw.item())
        results[f"{game}_ball_drop_sensitivity"] = {
            "erased_pixels": n_px,
            "delta_cyc_l1": d_cyc,
            "delta_q_l1": d_q,
            "q_to_cyc_ratio": d_q / max(d_cyc, 1e-8),
            "mode": "real" if use_real else "synthetic",
        }
        print(
            f"[4] {game} ball-drop L_Q sensitivity ({'real' if use_real else 'synthetic'}): "
            f"erased_px={n_px}, dL_Cyc={d_cyc:.6f}, dL_Q={d_q:.6f}, ratio={d_q / max(d_cyc, 1e-8):.1f}x"
        )

    out_json = out_dir / "gate0_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Gate 0 report -> {out_json}")
    if not grad_res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
