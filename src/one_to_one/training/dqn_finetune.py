"""Target-task Double-DQN fine-tuning (scratch, naive fine-tune, and G_T-translated transfer)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..envs.shifted_wrappers import TranslatedEnvWrapper, make_shifted_atari_env
from ..models.generator import SpatialMixerResNetGenerator
from ..models.source_loader import AtariReplayBuffer, DoubleDQNAgent
from ..utils import ensure_dir, seed_everything


def load_generator_ema(
    ckpt_path: str | Path, device: torch.device
) -> tuple[SpatialMixerResNetGenerator, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    gen = SpatialMixerResNetGenerator(
        in_channels=1,
        out_channels=1,
        base_channels=int(cfg.get("base_channels", 32)),
    ).to(device)
    gen.load_state_dict(ckpt["G_T_ema"])
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen, cfg


def evaluate_policy(
    env,
    q_net: torch.nn.Module,
    episodes: int = 10,
    seed: int = 10_000,
    eval_eps: float = 0.01,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    returns = []
    lengths = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        ep_len = 0
        while not done:
            action = q_net.act(obs, epsilon=eval_eps, rng=rng)  # type: ignore[attr-defined]
            obs, _, term, trunc, info = env.step(action)
            ep_ret += float(info.get("raw_reward", 0.0))
            ep_len += 1
            done = bool(term or trunc)
        returns.append(ep_ret)
        lengths.append(ep_len)
    return {
        "mean_raw_return": float(np.mean(returns)),
        "std_raw_return": float(np.std(returns)),
        "median_raw_return": float(np.median(returns)),
        "mean_ep_len": float(np.mean(lengths)),
    }


def run_target_dqn(
    mode: str,
    shift_type: str,
    shift_kwargs: dict[str, Any],
    env_id: str,
    out_dir: str | Path,
    seed: int = 0,
    total_steps: int = 400_000,
    eval_every: int = 20_000,
    eval_episodes: int = 10,
    source_q_path: str | Path | None = None,
    generator_ckpt: str | Path | None = None,
    x_offset: int = 0,
    learning_starts: int | None = None,
    buffer_capacity: int = 200_000,
    train_freq: int = 4,
    batch_size: int = 32,
    lr: float | None = None,
    gamma: float = 0.99,
    n_step: int = 3,
    target_update_freq: int | None = None,
    loss_type: str | None = None,
    freeze_conv_until: int | None = None,
    eps_start: float = 1.0,
    eps_end: float = 0.02,
    eps_decay_steps: int = 150_000,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run one target-task Double-DQN seed with exact |M_T| x-axis offset accounting."""
    if mode not in ("scratch", "naive_finetune", "transfer_finetune"):
        raise ValueError(f"Unknown mode={mode!r}")

    is_transfer = mode == "transfer_finetune"
    eff_learning_starts = int(
        learning_starts if learning_starts is not None else (20_000 if is_transfer else 10_000)
    )
    eff_lr = float(lr if lr is not None else (5e-5 if is_transfer else 1e-4))
    eff_target_update_freq = int(
        target_update_freq if target_update_freq is not None else (500 if is_transfer else 250)
    )
    eff_loss_type = str(loss_type if loss_type is not None else ("huber" if is_transfer else "mse"))
    eff_freeze_conv_until = int(
        freeze_conv_until if freeze_conv_until is not None else (40_000 if is_transfer else 0)
    )

    dev = torch.device(device)
    out = ensure_dir(out_dir)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    base_train_env = make_shifted_atari_env(
        shift_type=shift_type,
        env_id=env_id,
        shift_kwargs=shift_kwargs,
        seed=seed,
        clip_rewards=True,
        episodic_life=True,
        return_clean_info=False,
    )
    base_eval_env = make_shifted_atari_env(
        shift_type=shift_type,
        env_id=env_id,
        shift_kwargs=shift_kwargs,
        seed=seed + 50_000,
        clip_rewards=True,
        episodic_life=False,
        return_clean_info=False,
    )

    if mode == "transfer_finetune":
        if generator_ckpt is None:
            raise ValueError("transfer_finetune requires generator_ckpt")
        gen, _ = load_generator_ema(generator_ckpt, dev)
        train_env = TranslatedEnvWrapper(base_train_env, gen, device=dev)
        eval_env = TranslatedEnvWrapper(base_eval_env, gen, device=dev)
    else:
        train_env = base_train_env
        eval_env = base_eval_env

    agent = DoubleDQNAgent(
        num_actions=train_env.action_space.n,
        gamma=gamma,
        lr=eff_lr,
        batch_size=batch_size,
        target_update_freq=eff_target_update_freq,
        double_dqn=True,
        n_step=n_step,
        loss_type=eff_loss_type,
        device=dev,
    )
    if mode in ("naive_finetune", "transfer_finetune"):
        if source_q_path is None:
            raise ValueError(f"{mode} requires source_q_path")
        agent.load_online_from_q(source_q_path)
    if eff_freeze_conv_until > 0:
        for p in agent.online_net.conv.parameters():
            p.requires_grad_(False)

    effective_offset = int(x_offset) if mode == "transfer_finetune" else 0
    buf = AtariReplayBuffer(capacity=buffer_capacity, frame_shape=(84, 84))

    history: list[dict[str, Any]] = []
    obs, _ = train_env.reset(seed=seed)
    ep_start = True
    t0 = time.time()

    # Step-0 evaluation (exact jumpstart!)
    ev0 = evaluate_policy(eval_env, agent.online_net, episodes=eval_episodes, seed=seed * 100 + 90_000)
    history.append({"env_steps": 0, "total_target_steps": effective_offset, **ev0})
    best_ret = ev0["mean_raw_return"]
    print(
        f"[{mode}/{shift_type}/s{seed}] step 0 (total={effective_offset}) "
        f"eval={ev0['mean_raw_return']:.2f}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        if eff_freeze_conv_until > 0 and step == eff_freeze_conv_until:
            for p in agent.online_net.conv.parameters():
                p.requires_grad_(True)
        frac = min(1.0, step / max(1, eps_decay_steps))
        eps = eps_start + frac * (eps_end - eps_start)
        action = agent.online_net.act(obs, epsilon=eps, rng=rng)
        next_obs, rew, term, trunc, info = train_env.step(action)
        done = bool(term or trunc)
        buf.push(
            obs,
            action,
            rew,
            next_obs,
            done,
            raw_reward=float(info.get("raw_reward", rew)),
            ep_start=ep_start,
        )
        ep_start = done
        obs = next_obs
        if done:
            obs, _ = train_env.reset()

        if step >= eff_learning_starts and step % train_freq == 0 and len(buf) >= max(batch_size, n_step + 2):
            agent.update_step(buf, rng=rng)

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_policy(eval_env, agent.online_net, episodes=eval_episodes, seed=seed * 100 + 90_000)
            rec = {
                "env_steps": step,
                "total_target_steps": effective_offset + step,
                "epsilon": round(eps, 4),
                "elapsed_s": round(time.time() - t0, 1),
                **ev,
            }
            history.append(rec)
            print(
                f"[{mode}/{shift_type}/s{seed}] step {step:6d} (total={effective_offset + step}) "
                f"eval={ev['mean_raw_return']:.2f} eps={eps:.3f} ({rec['elapsed_s']}s)",
                flush=True,
            )
            if ev["mean_raw_return"] >= best_ret:
                best_ret = ev["mean_raw_return"]
                agent.save_checkpoint(out / "q_best.pt", extra={"step": step, **ev})

    train_env.close()
    eval_env.close()

    (out / "eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "mode": mode,
        "shift_type": shift_type,
        "seed": seed,
        "x_offset": effective_offset,
        "total_steps": total_steps,
        "jumpstart_return": history[0]["mean_raw_return"],
        "best_return": best_ret,
        "final_return": history[-1]["mean_raw_return"],
        "lr": eff_lr,
        "loss_type": eff_loss_type,
        "learning_starts": eff_learning_starts,
        "target_update_freq": eff_target_update_freq,
        "freeze_conv_until": eff_freeze_conv_until,
        "eps_start": eps_start,
        "episodic_life_train": True,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
