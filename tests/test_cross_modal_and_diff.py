"""Tests for cross-modality RL-CycleGAN (Pixels -> Vector) and ALE difficulty wrappers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from one_to_one.cross_modal import (
    CrossModalEnv,
    CrossModalTrainConfig,
    CrossModalTrainer,
    collect_target_pixel_data,
    ensure_source_bundle,
    get_task_spec,
)
from one_to_one.envs.shifted_wrappers import apply_shift_to_frame, make_shifted_atari_env


@pytest.mark.parametrize(
    "shift_type,env_id,diff",
    [
        ("breakout_identity", "BreakoutNoFrameskip-v4", 1),
        ("pong_identity", "PongNoFrameskip-v4", 2),
    ],
)
def test_ale_difficulty_identity_wrapper(shift_type: str, env_id: str, diff: int) -> None:
    dummy = np.full((84, 84), 123, dtype=np.uint8)
    assert np.array_equal(apply_shift_to_frame(dummy, shift_type), dummy)

    env = make_shifted_atari_env(
        shift_type=shift_type,
        env_id=env_id,
        shift_kwargs={"ale_mode": 0, "ale_difficulty": diff},
        seed=0,
        return_clean_info=True,
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 84, 84)
    assert np.array_equal(obs, info["clean_obs"])
    obs2, _, _, _, info2 = env.step(0)
    assert obs2.shape == (4, 84, 84)
    assert np.array_equal(obs2, info2["clean_obs"])
    env.close()


@pytest.mark.parametrize("task_name", ["cartpole_rot90", "pendulum_rot90"])
def test_cross_modal_env_shapes(task_name: str) -> None:
    spec = get_task_spec(task_name)
    env = CrossModalEnv(spec, seed=0)
    vec, pix = env.reset(seed=0)
    assert vec.shape == (spec.state_dim,)
    assert pix.shape == (spec.stack_size, spec.img_size, spec.img_size)
    assert pix.dtype == np.uint8
    vec2, pix2, r, _, _ = env.step(0)
    assert vec2.shape == (spec.state_dim,)
    assert pix2.shape == (spec.stack_size, spec.img_size, spec.img_size)
    assert isinstance(r, float)
    env.close()


def test_cross_modal_gradient_isolation_and_smoke(tmp_path) -> None:
    spec = get_task_spec("cartpole_rot90")
    bundle = ensure_source_bundle(
        spec,
        tmp_path / "source",
        device="cpu",
        seed=0,
        dqn_steps_override=200,
        buffer_steps_override=300,
    )
    target_npz = collect_target_pixel_data(
        spec,
        tmp_path / "m_t.npz",
        seed=0,
        steps_override=120,
        probe_steps=32,
    )
    cfg = CrossModalTrainConfig(
        task_name=spec.name,
        method="full",
        seed=0,
        total_steps=6,
        batch_size=8,
        q_warmup_start=0,
        q_warmup_steps=0,
        eval_every=3,
        log_every=3,
    )
    trainer = CrossModalTrainer(spec, cfg, bundle, target_npz, tmp_path / "run", device="cpu")
    res = trainer.run()
    assert (tmp_path / "run" / "best_unsup.pt").exists()
    assert np.isfinite(res["best_val_score"])

    # Verify frozen Q_S and F_S received ZERO gradients
    for p in trainer.q_net.parameters():
        assert p.grad is None and not p.requires_grad
    for p in trainer.wm.parameters():
        assert p.grad is None and not p.requires_grad
    # Verify G_T and G_S actively received gradients
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.G_T.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.G_S.parameters())
