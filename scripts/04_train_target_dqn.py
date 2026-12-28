"""Run target-task Double-DQN fine-tuning (scratch, naive_finetune, transfer_finetune)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.training.dqn_finetune import run_target_dqn
from one_to_one.utils import load_yaml_config, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Target-task Double-DQN training / fine-tuning")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["scratch", "naive_finetune", "transfer_finetune"])
    parser.add_argument("--method", type=str, default=None, help="Label for transfer_finetune (e.g. full, m_only)")
    parser.add_argument("--generator-ckpt", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-if-done", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bench = cfg["benchmark_name"]
    label = args.method or args.mode
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"runs/finetune/{bench}/{label}/s{args.seed}"
    if args.skip_if_done and (out_dir / "summary.json").exists():
        print(f"[skip] Already completed: {out_dir}")
        return

    gen_ckpt = args.generator_ckpt
    if args.mode == "transfer_finetune" and gen_ckpt is None:
        if args.method is None:
            raise ValueError("transfer_finetune requires --generator-ckpt or --method")
        gen_ckpt = str(ROOT / f"runs/corr/{bench}/{args.method}/s{args.seed}/best_unsup.pt")

    if args.mode == "scratch":
        eps_start = float(cfg["scratch_eps_start"])
    elif args.mode == "transfer_finetune":
        eps_start = float(cfg.get("transfer_eps_start", 0.08))
    else:
        eps_start = float(cfg["finetune_eps_start"])
    total_steps = int(args.steps or cfg["finetune_steps"])
    device = resolve_device(args.device)

    summary = run_target_dqn(
        mode=args.mode,
        shift_type=cfg["shift_type"],
        shift_kwargs=cfg["shift_kwargs"],
        env_id=cfg["env_id"],
        out_dir=out_dir,
        seed=args.seed,
        total_steps=total_steps,
        eval_every=int(cfg.get("finetune_eval_every", 20_000)),
        eval_episodes=int(cfg.get("finetune_eval_episodes", 10)),
        source_q_path=ROOT / cfg["source_q_path"],
        generator_ckpt=gen_ckpt,
        x_offset=int(cfg["target_collect_steps"]),
        eps_start=eps_start,
        eps_end=float(cfg.get("eps_end", 0.02)),
        eps_decay_steps=max(50_000, total_steps // 3),
        device=device,
    )
    print(f"Finished {bench}/{label}/s{args.seed}: {summary}")


if __name__ == "__main__":
    main()
