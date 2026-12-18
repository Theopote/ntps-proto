import numpy as np
import pytest

from ntps.envs import SoftScatterConfig, SoftScatterEnv, pair_force, radial_force
from ntps.eval.law_metrics import eval_range, mass_ratio_hat, profile_nrmse
from ntps.symbolic.pair_laws import (fit_nonparametric, fit_power_library, fit_power_library_subset,
                                     pair_samples, stlsq_relative)
from ntps.types import Trajectories


@pytest.mark.parametrize("law", ["coulomb", "yukawa", "gaussian"])
def test_vector_and_radial_force_agree(law):
    cfg = SoftScatterConfig(law=law, strength=2.0)
    d = np.array([1.2, -0.7])
    assert abs(np.linalg.norm(pair_force(d, cfg)) - radial_force(np.linalg.norm(d), cfg)) < 1e-12


def _samples(law, n=6, pos_noise=0.0):
    cfg = SoftScatterConfig(law=law, strength=2.0)
    env = SoftScatterEnv(cfg)
    trs = []
    for sd in range(n):                       # 不经渲染：直接用真值位置（像素），检验方法本身
        ep = env.rollout(sd, render=False)
        pos = ep.camera.world_to_px(ep.truth["pos"])
        if pos_noise:
            pos = pos + np.random.default_rng(100 + sd).normal(0, pos_noise, pos.shape)
        trs.append(Trajectories(ep.t, pos, np.ones(pos.shape[:2]), [0, 1]))
    return cfg, env.camera.scale, pair_samples(trs)


def test_subset_sindy_identifies_coulomb_dominant_term():
    """真实力是软化库仑 d/(r²+ε²)^{3/2} = d/r³ − 1.5ε² d/r⁵ + …：无噪声时 d/r⁵ 修正可被检出（[3,5]），
    带感知噪声时修正低于噪声、只剩主导项 [3]（正式实验 21/21 个数据集如此）。"""
    cfg, sc, S = _samples("coulomb")
    m = fit_power_library_subset(S)
    assert m.info["support_body1"] in ([3], [3, 5]) and m.info["support_body1"] == m.info["support_body2"]
    _, _, S_noisy = _samples("coulomb", pos_noise=0.03)
    assert fit_power_library_subset(S_noisy).info["support_body1"] == [3]               # 力 ∝ 1/r²
    rg = eval_range(S)
    assert profile_nrmse(m, cfg, sc, rg) < 0.02
    assert abs(m.gamma.mean() - cfg.drag) / cfg.drag < 0.03
    assert abs(mass_ratio_hat(m, rg) - 2.5) / 2.5 < 0.03


@pytest.mark.parametrize("law", ["coulomb", "gaussian"])
def test_nonparametric_recovers_profile_in_range_for_any_law(law):
    cfg, sc, S = _samples(law)
    m = fit_nonparametric(S)
    rg = eval_range(S)
    assert profile_nrmse(m, cfg, sc, rg) < 0.02
    assert abs(m.gamma.mean() - cfg.drag) / cfg.drag < 0.03
    assert abs(mass_ratio_hat(m, rg) - 2.5) / 2.5 < 0.03


def test_nonparametric_cannot_extrapolate_inward():
    """记录已知限制：只用 r ≥ q40 的样本拟合时，向内外推（力更强的区域）误差很大。"""
    cfg, sc, S = _samples("coulomb")
    q = np.percentile(S.r, [5, 40])
    m = fit_nonparametric(S.subset(S.r >= q[1]))
    assert profile_nrmse(m, cfg, sc, np.linspace(q[0], q[1], 60)) > 0.1


def test_relative_threshold_stlsq_cannot_prune_collinear_power_library_under_noise():
    """回归测试：带噪声时，共线的幂函数库上相对阈值 STLSQ 剪不动（6 项全留，即使阈值 0.2）；
    无噪声时它能剪到 1 项。这是改用穷举最优子集的原因。"""
    _, _, S = _samples("coulomb", pos_noise=0.03)
    assert len(fit_power_library(S, rel_thr=0.2).info["support_body1"]) == 6
    assert len(fit_power_library_subset(S).info["support_body1"]) <= 3


def test_stlsq_relative_recovers_planted_sparse_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5)) * np.array([1, 10, 100, 0.1, 1.0])      # 量纲差异很大
    y = 3.0 * X[:, 0] + 0.02 * X[:, 2]
    c = stlsq_relative(X, y, rel_thr=0.05)
    assert c[0] != 0 and c[2] != 0 and c[1] == 0 and c[3] == 0 and c[4] == 0
