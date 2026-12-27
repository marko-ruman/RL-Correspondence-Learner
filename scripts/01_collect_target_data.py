"""Collect unpaired target-task experience memory M_T deterministically per (benchmark, seed)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.envs.shifted_wrappers import make_shifted_atari_env
from one_to_one.models.source_loader import AtariReplayBuffer
from one_to_one.utils import ensure_dir, load_yaml_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect target replay buffer M_T")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out-path", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    n_steps = int(args.steps or cfg["target_collect_steps"])
    bench = cfg["benchmark_name"]
    out_path = Path(args.out_path) if args.out_path else ROOT / f"runs/target_data/{bench}/m_t_s{args.seed}.npz"
    if out_path.exists():
        print(f"[skip] M_T already exists: {out_path}")
        return

    ensure_dir(out_path.parent)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed + 500)

    env = make_shifted_atari_env(
        shift_type=cfg["shift_type"],
        env_id=cfg["env_id"],
        shift_kwargs=cfg["shift_kwargs"],
        seed=args.seed,
        clip_rewards=True,
        episodic_life=False,
        return_clean_info=False,
    )
    buf = AtariReplayBuffer(capacity=n_steps + 16, frame_shape=(84, 84))

    obs, _ = env.reset(seed=args.seed)
    ep_start = True
    ep_rets = []
    cur_ret = 0.0
    t0 = time.time()

    for step in range(1, n_steps + 1):
        action = int(rng.integers(env.action_space.n))
        next_obs, rew, term, trunc, info = env.step(action)
        done = bool(term or trunc)
        raw_r = float(info.get("raw_reward", rew))
        cur_ret += raw_r
        buf.push(obs, action, rew, next_obs, done, raw_reward=raw_r, ep_start=ep_start)
        ep_start = done
        obs = next_obs
        if done:
            ep_rets.append(cur_ret)
            cur_ret = 0.0
            obs, _ = env.reset()

    env.close()
    buf.save(out_path, max_transitions=n_steps)
    meta = {
        "benchmark_name": bench,
        "seed": args.seed,
        "steps": n_steps,
        "episodes_completed": len(ep_rets),
        "random_mean_raw_return": float(np.mean(ep_rets)) if ep_rets else float("nan"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved M_T ({n_steps} transitions) -> {out_path} | meta={meta}")


if __name__ == "__main__":
    main()
