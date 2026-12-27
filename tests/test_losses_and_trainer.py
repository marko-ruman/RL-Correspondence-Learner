import numpy as np
import torch

from one_to_one.models.generator import SpatialMixerResNetGenerator
from one_to_one.models.source_loader import (
    AtariReplayBuffer,
    AtariWorldModel,
    MixedReplaySampler,
    NatureQNetwork,
    freeze_module,
)
from one_to_one.training.losses import cycle_loss, model_dynamics_loss, q_consistency_loss
from one_to_one.training.trainer import RLCycleGANTrainer, TrainConfig


def _make_tiny_buffer(n: int = 40, seed: int = 0) -> AtariReplayBuffer:
    rng = np.random.default_rng(seed)
    buf = AtariReplayBuffer(capacity=n + 10, frame_shape=(84, 84))
    for i in range(n):
        obs = rng.integers(0, 256, size=(4, 84, 84), dtype=np.uint8)
        nxt = rng.integers(0, 256, size=(4, 84, 84), dtype=np.uint8)
        buf.push(obs, int(i % 18), 0.0, nxt, done=False, ep_start=(i == 0))
    return buf


def test_gradient_isolation_and_lm_norms():
    g_t = SpatialMixerResNetGenerator(base_channels=16)
    g_s = SpatialMixerResNetGenerator(base_channels=16)
    q_net = freeze_module(NatureQNetwork(4, 18))
    wm = freeze_module(AtariWorldModel(num_actions=18, base_channels=8, cond_dim=16))

    s_s = torch.rand(2, 4, 84, 84)
    s_t = torch.rand(2, 4, 84, 84)
    f_tn = torch.rand(2, 1, 84, 84)
    a_t = torch.tensor([1, 2], dtype=torch.long)

    fake_s, fake_sn = g_t.translate_transition(s_t, f_tn)
    recon_s = g_t.translate_stack(g_s.translate_stack(s_s))

    lc_mse = cycle_loss(recon_s, s_s, mode="mse")
    lc_l1 = cycle_loss(recon_s, s_s, mode="l1")
    lc_hyb = cycle_loss(recon_s, s_s, mode="hybrid")
    assert all(torch.isfinite(x) for x in (lc_mse, lc_l1, lc_hyb))

    lq_l1, lq_raw = q_consistency_loss(q_net, recon_s, s_s, q_scale=2.0, loss_type="l1")
    assert torch.allclose(lq_l1, lq_raw / 2.0)
    lq_sl1, _ = q_consistency_loss(q_net, recon_s, s_s, q_scale=2.0, loss_type="smooth_l1")
    assert torch.isfinite(lq_sl1)

    lm_l1 = model_dynamics_loss(wm, fake_s, a_t, fake_sn, norm="l1")
    lm_l2 = model_dynamics_loss(wm, fake_s, a_t, fake_sn, norm="l2")
    lm_sl1 = model_dynamics_loss(wm, fake_s, a_t, fake_sn, norm="smooth_l1")
    assert all(torch.isfinite(x) for x in (lm_l1, lm_l2, lm_sl1))

    (lc_mse + lq_sl1 + lm_l1 + lm_l2 + lm_sl1).backward()
    assert all(p.grad is None for p in q_net.parameters())
    assert all(p.grad is None for p in wm.parameters())
    assert g_t.mix1.token_mix.weight.grad.abs().sum().item() > 0.0
    assert g_s.mix1.token_mix.weight.grad.abs().sum().item() > 0.0


def test_trainer_smoke_run_and_checkpoint(tmp_path):
    m_s = _make_tiny_buffer(40, seed=0)
    m_t = _make_tiny_buffer(40, seed=1)
    q_net = freeze_module(NatureQNetwork(4, 18))
    wm = freeze_module(AtariWorldModel(num_actions=18, base_channels=8, cond_dim=16))

    cfg = TrainConfig(
        benchmark_name="smoke",
        method="full",
        seed=0,
        total_steps=3,
        batch_size=4,
        grad_accum_steps=2,
        use_grad_checkpointing=True,
        use_motion_disc=True,
        cycle_noise_std=0.04,
        cyc_warmup_init_frac=0.15,
        cyc_warmup_steps=2,
        q_warmup_start=1,
        q_warmup_steps=1,
        eval_every=2,
        val_batches=2,
        log_every=1,
        preview_every=3,
        amp_dtype="fp32",
        base_channels=16,
        bottleneck_channels=32,
        num_attn_blocks=1,
        num_heads=4,
        ndf=16,
        out_dir=str(tmp_path / "run"),
    )
    trainer = RLCycleGANTrainer(
        cfg,
        MixedReplaySampler(m_s, val_fraction=0.2),
        MixedReplaySampler(m_t, val_fraction=0.2),
        q_net,
        wm,
        torch.device("cpu"),
    )
    summary = trainer.run()
    assert summary["best_val_step"] >= 1
    assert (tmp_path / "run" / "best_unsup.pt").exists()
    assert (tmp_path / "run" / "final_ema.pt").exists()
    assert (tmp_path / "run" / "preview_step_000003.png").exists()
