"""Train one (benchmark, method, seed) RL-CycleGAN correspondence function."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.models.source_loader import (
    AtariReplayBuffer,
    MixedReplaySampler,
    load_frozen_q_network,
    load_frozen_world_model,
)
from one_to_one.training.trainer import RLCycleGANTrainer, TrainConfig
from one_to_one.utils import load_yaml_config, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL-CycleGAN correspondence function")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--method", type=str, required=True, choices=["cyclegan", "q_only", "m_only", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-replay", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--cycle-loss-mode", type=str, default=None, choices=["l1", "mse", "hybrid"])
    parser.add_argument("--cycle-noise-std", type=float, default=None)
    parser.add_argument("--no-motion-disc", action="store_true")
    parser.add_argument("--q-loss-type", type=str, default=None, choices=["l1", "l2", "smooth_l1"])
    parser.add_argument("--q-warmup-start", type=int, default=None)
    parser.add_argument("--q-warmup-steps", type=int, default=None)
    parser.add_argument("--lambda-cyc", type=float, default=None)
    parser.add_argument("--lambda-q", type=float, default=None)
    parser.add_argument("--lambda-m", type=float, default=None)
    parser.add_argument("--model-loss-norm", type=str, default=None, choices=["l1", "l2", "smooth_l1"])
    parser.add_argument("--source-explore-replay", type=str, default=None)
    parser.add_argument("--source-explore-prob", type=float, default=0.0)
    parser.add_argument("--amp-dtype", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-if-done", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bench = cfg["benchmark_name"]
    norm_mode = args.model_loss_norm or cfg.get("model_loss_norm", "l2")
    cyc_mode = args.cycle_loss_mode or cfg.get("cycle_loss_mode", "mse")
    cyc_noise = float(args.cycle_noise_std if args.cycle_noise_std is not None else cfg.get("cycle_noise_std", 0.04))
    cyc_w_init = float(cfg.get("cyc_warmup_init_frac", 1.0))
    cyc_w_steps = int(cfg.get("cyc_warmup_steps", 0))
    use_motion_disc = False if args.no_motion_disc else bool(cfg.get("use_motion_disc", True))
    q_lt = args.q_loss_type or cfg.get("q_loss_type", "smooth_l1")
    q_ws = int(args.q_warmup_start if args.q_warmup_start is not None else cfg.get("q_warmup_start", 1500))
    q_wst = int(args.q_warmup_steps if args.q_warmup_steps is not None else cfg.get("q_warmup_steps", 2000))
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"runs/corr/{bench}/{args.method}/s{args.seed}"

    if args.skip_if_done and (out_dir / "summary.json").exists():
        print(f"[skip] Already completed: {out_dir}")
        return

    target_replay_path = (
        Path(args.target_replay) if args.target_replay else ROOT / f"runs/target_data/{bench}/m_t_s{args.seed}.npz"
    )
    if not target_replay_path.exists():
        raise FileNotFoundError(f"Missing target replay {target_replay_path}. Run scripts/01_collect_target_data.py first.")

    device = resolve_device(args.device)
    print(f"Loading source replay: {cfg['source_replay_path']}")
    m_s = AtariReplayBuffer.load(ROOT / cfg["source_replay_path"])
    m_s_exp = None
    if args.source_explore_prob > 0.0:
        exp_path = Path(args.source_explore_replay) if args.source_explore_replay else (
            ROOT / cfg["source_explore_replay_path"] if cfg.get("source_explore_replay_path") else None
        )
        if exp_path is None or not exp_path.exists():
            raise FileNotFoundError(f"Missing source explore replay: {exp_path}")
        print(f"Loading source explore replay: {exp_path} (p={args.source_explore_prob})")
        m_s_exp = AtariReplayBuffer.load(exp_path)

    print(f"Loading target replay: {target_replay_path}")
    m_t = AtariReplayBuffer.load(target_replay_path)

    src_sampler = MixedReplaySampler(
        m_s, explore=m_s_exp, explore_prob=args.source_explore_prob, val_fraction=float(cfg.get("val_fraction", 0.10))
    )
    tgt_sampler = MixedReplaySampler(m_t, val_fraction=float(cfg.get("val_fraction", 0.10)))

    q_net = load_frozen_q_network(ROOT / cfg["source_q_path"], device)
    wm = load_frozen_world_model(ROOT / cfg["source_wm_path"], device)

    tcfg = TrainConfig(
        benchmark_name=bench,
        method=args.method,
        seed=args.seed,
        total_steps=int(args.steps or cfg["gan_steps"]),
        batch_size=int(args.batch_size or cfg["batch_size"]),
        grad_accum_steps=int(args.grad_accum_steps or cfg.get("grad_accum_steps", 1)),
        use_grad_checkpointing=(False if args.no_grad_checkpointing else bool(cfg.get("use_grad_checkpointing", True))),
        lr_g=float(cfg["lr_g"]),
        lr_d=float(cfg["lr_d"]),
        ema_decay=float(cfg["ema_decay"]),
        cycle_loss_mode=cyc_mode,
        lambda_cyc=float(args.lambda_cyc if args.lambda_cyc is not None else cfg["lambda_cyc"]),
        cycle_noise_std=cyc_noise,
        cyc_warmup_init_frac=cyc_w_init,
        cyc_warmup_steps=cyc_w_steps,
        use_motion_disc=use_motion_disc,
        lambda_q=float(args.lambda_q if args.lambda_q is not None else cfg["lambda_q"]),
        q_loss_type=q_lt,
        q_warmup_start=q_ws,
        q_warmup_steps=q_wst,
        lambda_m=float(args.lambda_m if args.lambda_m is not None else cfg["lambda_m"]),
        normalize_q_loss=bool(cfg.get("normalize_q_loss", True)),
        model_loss_norm=norm_mode,
        grad_clip=float(cfg.get("grad_clip", 5.0)),
        pool_size=int(cfg.get("pool_size", 64)),
        eval_every=int(cfg.get("eval_every", 1000)),
        preview_every=int(cfg.get("preview_every", 2000)),
        amp_dtype=args.amp_dtype,
        explore_prob=args.source_explore_prob,
        out_dir=str(out_dir),
    )

    trainer = RLCycleGANTrainer(tcfg, src_sampler, tgt_sampler, q_net, wm, device)
    if args.resume and (out_dir / "latest.pt").exists():
        print(f"Resuming from {out_dir / 'latest.pt'}")
        trainer.load_resume(out_dir / "latest.pt")

    summary = trainer.run()
    print(f"Completed {bench}/{args.method}/s{args.seed} | best_val_step={summary['best_val_step']}")


if __name__ == "__main__":
    main()
