import numpy as np
import torch

from one_to_one.models.discriminator import GPUImagePool, SNPatchGANDiscriminator
from one_to_one.models.ema import ModelEMA
from one_to_one.models.generator import SpatialMixerResNetGenerator
from one_to_one.models.source_loader import AtariReplayBuffer, MixedReplaySampler


def test_generator_output_range_and_mixer_grads():
    gen = SpatialMixerResNetGenerator(base_channels=16)
    s_t = torch.rand(2, 4, 84, 84)
    f_n = torch.rand(2, 1, 84, 84)
    g_s, g_fn = gen.translate_transition(s_t, f_n)
    assert g_s.shape == (2, 4, 84, 84)
    assert g_fn.shape == (2, 1, 84, 84)
    assert torch.isfinite(g_s).all() and torch.isfinite(g_fn).all()
    assert g_s.min().item() >= 0.0 and g_s.max().item() <= 1.0

    # Overlapping translation exactness check
    g_direct = gen.translate_stack(s_t)
    assert torch.allclose(g_s, g_direct, atol=1e-5)

    loss = g_s.mean() + g_fn.mean()
    loss.backward()
    mix_grad = gen.mix1.token_mix.weight.grad
    assert mix_grad is not None and mix_grad.abs().sum().item() > 0.0


def test_discriminator_and_gpu_pool():
    disc = SNPatchGANDiscriminator(in_channels=1, ndf=32)
    x = torch.rand(4, 1, 84, 84)
    logits = disc(x)
    assert logits.shape[0] == 4 and logits.shape[1] == 1
    assert torch.isfinite(logits).all()

    disc_m = SNPatchGANDiscriminator(in_channels=4, ndf=32, use_motion_stack=True)
    x4 = torch.rand(4, 4, 84, 84)
    logits_m = disc_m(x4)
    assert logits_m.shape[0] == 4 and logits_m.shape[1] == 1
    assert torch.isfinite(logits_m).all()

    pool = GPUImagePool(pool_size=6)
    out1 = pool.query(x)
    out2 = pool.query(torch.rand(4, 1, 84, 84))
    assert out1.shape == x.shape and out2.shape == x.shape

    pool4 = GPUImagePool(pool_size=6)
    out4 = pool4.query(x4)
    assert out4.shape == x4.shape


def test_model_ema_updates():
    m = torch.nn.Linear(4, 2)
    ema = ModelEMA(m, decay=0.9)
    with torch.no_grad():
        m.weight.add_(5.0)
    ema.update(m)
    assert not torch.allclose(ema.module.weight, m.weight)
    assert all(not p.requires_grad for p in ema.module.parameters())


def test_replay_buffer_save_load_and_disjoint_split(tmp_path):
    buf = AtariReplayBuffer(capacity=100, frame_shape=(84, 84))
    for i in range(60):
        obs = np.full((4, 84, 84), i % 255, dtype=np.uint8)
        nxt = np.full((4, 84, 84), (i + 1) % 255, dtype=np.uint8)
        buf.push(obs, i % 18, float(i % 2), nxt, done=(i == 29), ep_start=(i in (0, 30)))

    p = tmp_path / "replay.npz"
    buf.save(p)
    loaded = AtariReplayBuffer.load(p)
    assert len(loaded) == 60

    sampler = MixedReplaySampler(loaded, val_fraction=0.15)
    assert len(set(sampler.primary_train_idx).intersection(set(sampler.primary_val_idx))) == 0
    s, a, r, fn, d = sampler.sample(8, split="train")
    assert s.shape == (8, 4, 84, 84) and fn.shape == (8, 1, 84, 84)
    assert np.all(~d)
