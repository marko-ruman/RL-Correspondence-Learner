import numpy as np
import torch

from one_to_one.cpu_benchmark import (
    MLPRLCycleGANTrainer,
    MLPTrainConfig,
    PlanarSymClutterMDP,
)


def test_exact_homomorphism_and_reward_equivalence():
    mdp = PlanarSymClutterMDP(d_nuis=16)
    tgt = mdp.collect_target_dataset(128, seed=0)
    s_t = tgt["s"]
    a = tgt["a"]
    s_tn = mdp.f_target_np(s_t, a, clamp=False)

    c_st = mdp.map_target_to_source(s_t)
    c_stn = mdp.map_target_to_source(s_tn)
    f_c_st = mdp.f_source_np(c_st, a, clamp=False)
    assert np.allclose(f_c_st, c_stn, atol=1e-5)

    r_s = mdp.reward_source_np(f_c_st, a)
    r_t = mdp.reward_target_np(s_tn, a)
    assert np.allclose(r_s, r_t, atol=1e-5)


def test_q_source_independent_of_nuisance_and_differentiable():
    mdp = PlanarSymClutterMDP(d_nuis=20)
    s = torch.randn(16, mdp.dim, requires_grad=True)
    q = mdp.q_source(s)
    assert q.shape == (16, mdp.num_actions)
    q.sum().backward()
    assert s.grad is not None
    assert float(s.grad[:, :2].abs().sum().item()) > 0.0
    assert float(s.grad[:, 2:].abs().max().item()) == 0.0


def test_analytic_landscapes_prove_props_1_and_2():
    mdp = PlanarSymClutterMDP(d_nuis=20)
    land = mdp.compute_analytic_symmetry_landscape(n_angles=37, seed=0)
    thetas = np.array(land["thetas"])
    zero_idx = int(np.argmin(np.abs(thetas)))
    assert all(abs(v) < 1e-6 for v in land["det_plus1"]["l_cyc"])
    assert all(abs(v) < 1e-6 for v in land["det_plus1"]["l_q"])
    assert int(np.argmin(land["det_plus1"]["l_m"])) == zero_idx
    assert min(land["det_minus1"]["l_m"]) > 1e-4

    sens = mdp.compute_analytic_perturbation_sensitivity(seed=0)
    assert sens["q_nuis"][-1] == 0.0
    assert sens["q_core"][-1] > 1e-3


def test_mlp_trainer_smoke_full_and_no_gan():
    mdp = PlanarSymClutterMDP(d_nuis=12)
    src = mdp.collect_source_dataset(200, seed=0)
    tgt = mdp.collect_target_dataset(200, seed=1)
    for abl in ("full", "no_gan"):
        cfg = MLPTrainConfig(ablation=abl, steps=5, batch_size=32, hidden=32, bottleneck=8, eval_every=5)
        g_s, vm = MLPRLCycleGANTrainer(mdp, src, tgt, cfg).train()
        ev = mdp.evaluate_correspondence(g_s, n_episodes=5, horizon=10)
        assert np.isfinite(ev["mean_return"]) and np.isfinite(vm["val_score"])
