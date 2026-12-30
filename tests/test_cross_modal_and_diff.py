"""Tests for cross-modality RL-CycleGAN (Pixels -> Vector) and ALE difficulty wrappers."""

from __future__ import annotations

import dataclasses

import cv2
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


def test_cross_modal_realcam_env(tmp_path) -> None:
    rng = np.random.default_rng(42)
    for i in range(2):
        img = rng.integers(0, 256, size=(96, 96), dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"bg_{i:02d}.png"), img)

    for task_name in ("pendulum_realcam", "pendulum_realcam_hard", "pendulum_diffphys_realcam"):
        spec = dataclasses.replace(get_task_spec(task_name), bg_dir=str(tmp_path))
        env_a = CrossModalEnv(spec, seed=0, scene_seed=0)
        env_b = CrossModalEnv(spec, seed=90_000, scene_seed=0)
        if task_name == "pendulum_diffphys_realcam":
            assert env_a.env.unwrapped.g == pytest.approx(11.0)
            assert env_a.env.unwrapped.m == pytest.approx(1.10)
            assert env_a.env.unwrapped.l == pytest.approx(0.95)
        # Same scene_seed reproduces the exact camera pose, blur, and background photo
        assert env_a.scene is not None and env_b.scene is not None
        assert env_a.scene.photo_path == env_b.scene.photo_path
        assert np.allclose(env_a.scene.M, env_b.scene.M)
        assert np.allclose(env_a.scene.bg_warped, env_b.scene.bg_warped)

        vec, pix = env_a.reset(seed=0)
        assert vec.shape == (spec.state_dim,)
        assert pix.shape == (spec.stack_size, spec.img_size, spec.img_size)
        assert pix.dtype == np.uint8
        gain0 = env_a._gain

        vec2, pix2, r, _, _ = env_a.step(0)
        assert vec2.shape == (spec.state_dim,)
        assert pix2.shape == (spec.stack_size, spec.img_size, spec.img_size)
        assert isinstance(r, float)

        if task_name == "pendulum_realcam_hard":
            gains = [gain0]
            for ep in range(1, 6):
                env_a.reset(seed=ep)
                gains.append(env_a._gain)
            assert len({round(g, 6) for g in gains}) > 1
        else:
            env_a.reset(seed=1)
            assert env_a._gain == 1.0

        env_a.close()
        env_b.close()


def test_breakout_diff1_clutter_config() -> None:
    from pathlib import Path
    from one_to_one.utils import load_yaml_config

    cfg = load_yaml_config(Path(__file__).resolve().parents[1] / "configs/breakout_diff1_clutter.yaml")
    assert cfg["benchmark_name"] == "breakout_diff1_clutter"
    assert cfg["shift_type"] == "breakout_clutter"
    assert cfg["shift_kwargs"]["ale_difficulty"] == 1
    env = make_shifted_atari_env(
        shift_type=cfg["shift_type"],
        env_id=cfg["env_id"],
        shift_kwargs=cfg["shift_kwargs"],
        seed=0,
        return_clean_info=True,
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 84, 84)
    assert not np.array_equal(obs, info["clean_obs"])
    env.close()
