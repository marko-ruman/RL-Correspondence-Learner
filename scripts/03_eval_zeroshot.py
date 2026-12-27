"""Evaluate zero-shot transfer Q_S(G_T(s_T)) + translation diagnostics + visual comparison grids."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.envs.shifted_wrappers import make_shifted_atari_env, oracle_inverse_transform
from one_to_one.evaluation.metrics import compute_translation_diagnostics
from one_to_one.evaluation.visualization import save_comparison_grid
from one_to_one.models.source_loader import load_frozen_q_network
from one_to_one.training.dqn_finetune import load_generator_ema
from one_to_one.utils import ensure_dir, load_yaml_config, resolve_device


@torch.no_grad()
def _eval_agent(
    shift_type: str,
    env_id: str,
    shift_kwargs: dict,
    q_net: torch.nn.Module,
    device: torch.device,
    generator: torch.nn.Module | None = None,
    use_oracle: bool = False,
    episodes: int = 20,
    seed: int = 90_000,
    eval_eps: float = 0.01,
) -> dict[str, float]:
    env = make_shifted_atari_env(
        shift_type=shift_type,
        env_id=env_id,
        shift_kwargs=shift_kwargs,
        seed=seed,
        clip_rewards=True,
        episodic_life=False,
        return_clean_info=True,
    )
    rng = np.random.default_rng(seed)
    returns, diag_list = [], []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        step = 0
        while not done:
            if generator is not None:
                x = torch.as_tensor(obs, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
                y = generator.translate_stack(x)
                inp = y.squeeze(0).clamp(0.0, 1.0).mul_(255.0).round_().byte().cpu().numpy()
            elif use_oracle:
                inp = oracle_inverse_transform(obs, shift_type, shift_kwargs)
            else:
                inp = obs

            if step % 15 == 0 and ep < 5:
                diag_list.append(compute_translation_diagnostics(inp, info["clean_obs"], shift_type))

            action = q_net.act(inp, epsilon=eval_eps, rng=rng)  # type: ignore[attr-defined]
            obs, _, term, trunc, info = env.step(action)
            ep_ret += float(info.get("raw_reward", 0.0))
            done = bool(term or trunc)
            step += 1
        returns.append(ep_ret)

    env.close()

    def _safe_mean(key: str) -> float:
        vals = [d[key] for d in diag_list if not np.isnan(d[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "mean_raw_return": float(np.mean(returns)),
        "std_raw_return": float(np.std(returns)),
        "median_raw_return": float(np.median(returns)),
        "returns": [float(r) for r in returns],
        "psnr_clean": _safe_mean("psnr_clean"),
        "orientation_accuracy": _safe_mean("orientation_correct"),
        "fg_mse": _safe_mean("fg_mse"),
        "ball_mse": _safe_mean("ball_mse"),
        "ball_recall": _safe_mean("ball_recall"),
    }


@torch.no_grad()
def _save_benchmark_comparison_grid(
    cfg: dict,
    ckpt_map: dict[str, Path],
    device: torch.device,
    out_path: Path,
    n_rows: int = 4,
) -> None:
    env = make_shifted_atari_env(
        shift_type=cfg["shift_type"],
        env_id=cfg["env_id"],
        shift_kwargs=cfg["shift_kwargs"],
        seed=4242,
        return_clean_info=True,
    )
    obs, info = env.reset(seed=4242)
    targets, cleans = [], []
    for t in range(n_rows * 18):
        a = 2 if (t % 10 < 5 and "pong" in cfg["shift_type"]) else int(env.action_space.sample())
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            obs, info = env.reset(seed=4242 + t)
        if t in (15, 33, 51, 69)[:n_rows]:
            targets.append(obs.copy())
            cleans.append(info["clean_obs"].copy())
    env.close()

    columns: list[tuple[str, list[np.ndarray]]] = [("Target", [t[-1] for t in targets])]
    for label, method_key in [("CycleGAN", "cyclegan"), ("Q-only", "q_only"), ("M-only", "m_only"), ("Full", "full")]:
        if method_key not in ckpt_map or not ckpt_map[method_key].exists():
            continue
        gen, _ = load_generator_ema(ckpt_map[method_key], device)
        imgs = []
        for t in targets:
            x = torch.as_tensor(t, dtype=torch.float32, device=device).div_(255.0).unsqueeze(0)
            y = gen.translate_stack(x).squeeze(0).clamp(0.0, 1.0).cpu().numpy()
            imgs.append(y[-1])
        columns.append((label, imgs))
    columns.append(("True Source", [c[-1] for c in cleans]))
    save_comparison_grid(columns, out_path, title=cfg["benchmark_name"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot transfer and comparison grids")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None, help="Single generator checkpoint to evaluate")
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--oracle", action="store_true", help="Evaluate analytic oracle ceiling")
    parser.add_argument("--direct-qs", action="store_true", help="Evaluate raw Q_S without generator")
    parser.add_argument("--build-grid", action="store_true", help="Build 6-col comparison grid for seed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bench = cfg["benchmark_name"]
    episodes = int(args.episodes or cfg.get("eval_episodes", 20))
    device = resolve_device(args.device)
    q_net = load_frozen_q_network(ROOT / cfg["source_q_path"], device)

    if args.build_grid:
        ckpt_map = {
            m: ROOT / f"runs/corr/{bench}/{m}/s{args.seed}/best_unsup.pt"
            for m in ("cyclegan", "q_only", "m_only", "full")
        }
        out_png = ROOT / f"reports/figures/{bench}_grid_s{args.seed}.png"
        _save_benchmark_comparison_grid(cfg, ckpt_map, device, out_png)
        print(f"Saved comparison grid -> {out_png}")
        return

    if args.oracle:
        res = _eval_agent(
            cfg["shift_type"], cfg["env_id"], cfg["shift_kwargs"], q_net, device,
            use_oracle=True, episodes=episodes, seed=90_000 + args.seed * 100,
        )
        out_p = Path(args.out_json) if args.out_json else ROOT / f"runs/zeroshot/{bench}/oracle_s{args.seed}.json"
    elif args.direct_qs:
        res = _eval_agent(
            cfg["shift_type"], cfg["env_id"], cfg["shift_kwargs"], q_net, device,
            episodes=episodes, seed=90_000 + args.seed * 100,
        )
        out_p = Path(args.out_json) if args.out_json else ROOT / f"runs/zeroshot/{bench}/direct_qs_s{args.seed}.json"
    else:
        if args.ckpt is None:
            raise ValueError("Provide --ckpt, --oracle, --direct-qs, or --build-grid")
        gen, gcfg = load_generator_ema(args.ckpt, device)
        res = _eval_agent(
            cfg["shift_type"], cfg["env_id"], cfg["shift_kwargs"], q_net, device,
            generator=gen, episodes=episodes, seed=90_000 + args.seed * 100,
        )
        res["ckpt"] = str(args.ckpt)
        res["method"] = gcfg.get("method", "unknown")
        out_p = Path(args.out_json) if args.out_json else Path(args.ckpt).parent / "zeroshot_eval.json"

    ensure_dir(out_p.parent)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"Zero-shot [{bench}] -> {out_p} | ret={res['mean_raw_return']:.2f} "
        f"orient={res['orientation_accuracy']:.2f} psnr={res['psnr_clean']:.2f} ball_mse={res['ball_mse']:.5f}"
    )


if __name__ == "__main__":
    main()
