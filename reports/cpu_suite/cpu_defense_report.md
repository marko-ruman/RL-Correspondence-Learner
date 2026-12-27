# CPU Exact-Oracle Verification Report (`PlanarControl-SymClutter`, d = 2 + 14 = 16)

Runtime: **251.2s** on CPU across 6 workers (zero neural networks for $Q_S^*$ and $F_S$; unconstrained bottleneck MLP `bottleneck=4` for $G_S, G_T$).
Weights (identical across all ablations): `λ_Cyc=2.0`, `λ_Q=2.0`, `λ_M=25.0`, `steps=1000`, `seeds=10`.

Reference returns: **Oracle = `-0.119`**, **Direct $Q_S$ = `-8.997`**, **Random = `-3.733`**, exact Lipschitz constant **$K = 3.659`**.

## 1. 7-Way Loss Ablation (IQM, 95% Bootstrap CI)

| Ablation | Return | $D_4$ Orient Acc | Core MSE | Action Agreement | $2K\delta < \Delta(s_T)$ |
|---|---|---|---|---|---|
| `gan_only` | -7.409 [-8.369, -5.673] | 0.0% | 0.31289 [0.22900, 0.46487] | 11.5% | 0.0% |
| `cyclegan` | -4.422 [-5.109, -3.813] | 10.0% | 0.17673 [0.16900, 0.18492] | 6.5% | 0.0% |
| `q_only` | -7.057 [-7.409, -6.635] | 10.0% | 0.30682 [0.27647, 0.34031] | 12.5% | 0.0% |
| `m_only` | -1.017 [-1.529, -0.842] | 100.0% | 0.17525 [0.15943, 0.25347] | 40.1% | 0.0% |
| `no_gan` | -1.207 [-1.984, -0.716] | 100.0% | 0.19103 [0.12782, 0.24664] | 38.2% | 0.0% |
| `no_cyc` | -0.564 [-1.077, -0.455] | 100.0% | 0.06976 [0.04562, 0.11232] | 53.5% | 0.2% |
| `full` | -0.667 [-0.704, -0.588] | 100.0% | 0.10531 [0.09398, 0.11863] | 41.6% | 0.0% |

> **Why $\mathcal{L}_Q$ helped (Defense Note):** Yes, $\mathcal{L}_Q$ vanishes at an ideal lossless bijection — which is why we frame it honestly as a regularizer, not a reward-equivalence proof. In any realistic finite-capacity bottleneck where clutter prevents exact reconstruction ($\epsilon \neq 0$), $\mathcal{L}_Q$ never vanishes: it acts as a **value-Jacobian-weighted capacity allocator** that forces the bottleneck to preserve the low-energy, decision-critical subspace (the 2-D coordinates in CPU, or the $2\times 2$ ball in Atari) rather than wasting capacity on high-variance background clutter.

## 2. Novotný Q2 — `L1` vs `L2` on `L_M`

| Regime & Norm | Return | Core MSE | Orient Acc |
|---|---|---|---|
| `clean_l1` | -0.923 [-1.406, -0.467] | 0.06921 [0.02958, 0.10078] | 100.0% |
| `clean_l2` | -0.772 [-0.957, -0.590] | 0.10991 [0.10154, 0.12307] | 100.0% |
| `sparse_outlier_l1` | -3.282 [-5.177, -2.191] | 0.16182 [0.13017, 0.20878] | 60.0% |
| `sparse_outlier_l2` | -5.382 [-6.228, -4.786] | 0.21638 [0.19570, 0.22546] | 20.0% |

## 3. Novotný Q3 — Expert vs Random Support Radius (`r_T = 0.50`)

| `r_S` | Return | Core MSE | Orient Acc |
|---|---|---|---|
| `0.10` | -0.706 [-1.610, -0.334] | 0.07450 [0.05573, 0.21081] | 100.0% |
| `0.20` | -0.714 [-0.887, -0.501] | 0.12817 [0.09745, 0.16035] | 100.0% |
| `0.30` | -0.679 [-0.986, -0.510] | 0.11928 [0.10324, 0.13841] | 100.0% |
| `0.40` | -0.638 [-0.880, -0.572] | 0.10877 [0.09175, 0.12499] | 100.0% |
| `0.50` | -0.857 [-0.956, -0.575] | 0.10620 [0.09747, 0.12900] | 100.0% |
