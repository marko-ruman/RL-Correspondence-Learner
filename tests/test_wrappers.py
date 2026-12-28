import numpy as np
import pytest

from one_to_one.envs.shifted_wrappers import (
    apply_shift_to_frame,
    flip_pong_playfield,
    make_shifted_atari_env,
    oracle_inverse_transform,
)


@pytest.mark.parametrize(
    "shift_type",
    ["pong_flip_contrast", "breakout_clutter", "pong_clutter_contrast", "pong_flip_clutter", "pong_rot90"],
)
def test_shifted_env_contract_and_determinism(shift_type: str):
    env1 = make_shifted_atari_env(shift_type, seed=42, noop_max=0)
    env2 = make_shifted_atari_env(shift_type, seed=42, noop_max=0)
    obs1, info1 = env1.reset(seed=42)
    obs2, info2 = env2.reset(seed=42)
    assert obs1.shape == (4, 84, 84)
    assert obs1.dtype == np.uint8
    assert info1["clean_obs"].shape == (4, 84, 84)
    assert np.array_equal(obs1, obs2)
    assert np.array_equal(info1["clean_obs"], info2["clean_obs"])

    for _ in range(5):
        obs1, _, _, _, info1 = env1.step(2)
        obs2, _, _, _, info2 = env2.step(2)
        assert obs1.shape == (4, 84, 84)
        assert np.array_equal(obs1, obs2)
    env1.close()
    env2.close()


def test_pong_flip_contrast_oracle_roundtrip():
    env = make_shifted_atari_env("pong_flip_contrast", seed=0, noop_max=0)
    obs, info = env.reset(seed=0)
    clean = info["clean_obs"]
    rec = oracle_inverse_transform(obs, "pong_flip_contrast")
    # Rounding tolerance from uint8 quantization of 0.90 scale
    assert np.max(np.abs(rec.astype(np.float32) - clean.astype(np.float32))) <= 2.0
    env.close()


def test_pong_rot90_oracle_exact():
    env = make_shifted_atari_env("pong_rot90", seed=0, noop_max=0)
    obs, info = env.reset(seed=0)
    rec = oracle_inverse_transform(obs, "pong_rot90")
    assert np.array_equal(rec, info["clean_obs"])
    env.close()


def test_flip_pong_playfield_is_involution():
    arr = np.random.randint(0, 255, size=(4, 84, 84), dtype=np.uint8)
    once = flip_pong_playfield(arr)
    twice = flip_pong_playfield(once)
    assert np.array_equal(arr, twice)
    assert not np.array_equal(arr[0, 14:78], once[0, 14:78])
    assert np.array_equal(arr[0, :14], once[0, :14])
    assert np.array_equal(arr[0, 78:], once[0, 78:])


def test_clutter_shifts_background_and_separates_foreground():
    f_breakout = np.zeros((84, 84), dtype=np.uint8)
    f_breakout[60:62, 40:42] = 148  # bright ball
    s_b = apply_shift_to_frame(f_breakout, "breakout_clutter", px=1.0, py=2.0)
    bg_vals = s_b[40:50, 20:30]
    ball_vals = s_b[60:62, 40:42]
    assert bg_vals.std() > 5.0
    assert ball_vals.min() > bg_vals.max() + 40

    f_pong = np.full((84, 84), 87, dtype=np.uint8)
    f_pong[30:33, 40:42] = 236  # bright ball
    s_pcc = apply_shift_to_frame(f_pong, "pong_clutter_contrast", px=1.0, py=2.0)
    pcc_bg = s_pcc[20:30, 20:30]
    assert pcc_bg.std() > 5.0
    assert s_pcc[30:33, 40:42].max() < pcc_bg.min() - 80  # unflipped row!

    s_p = apply_shift_to_frame(f_pong, "pong_flip_clutter", px=1.0, py=2.0)
    # Ball flips from rows 30:33 to 78-(33-14)=59..62
    p_bg = s_p[20:30, 20:30]
    assert p_bg.std() > 5.0
    assert s_p[59:62, 40:42].max() < p_bg.min() - 80
