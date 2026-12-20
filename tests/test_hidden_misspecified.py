import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.symbolic.hidden_source import (locate_adjusted, locate_adjusted_full, pair_field_samples)
from ntps.types import Trajectories

B = (20, 236, 20, 236)


def _world(w, noise_px=0.03, n_ep=4, **kw):
    env = HiddenSourceEnv(HiddenSourceConfig(**kw))
    trs = []
    for i in range(n_ep):
        ep = env.rollout(w * 100 + i, render=False, world_seed=w)
        pos = env.camera.world_to_px(ep.truth["pos"]) + np.random.default_rng(w * 100 + i).normal(0, noise_px, (len(ep.t), 2, 2))
        trs.append(Trajectories(ep.t, pos, np.ones((len(ep.t), 2)), [0, 1]))
    return trs


def test_time_varying_wind_has_world_direction_but_episode_phase():
    env = HiddenSourceEnv(HiddenSourceConfig(kappa=0.0, wind=0.2, wind_period=3.0))
    a = env.rollout(1, render=False, world_seed=3)
    b = env.rollout(2, render=False, world_seed=3)
    assert not np.allclose(a.truth["pos"], b.truth["pos"])
    assert np.isclose(np.linalg.norm(a.truth["wind"]), 0.0, atol=0.2 + 1e-9)       # wind(0)=û·sin(θ)，幅值 ≤ 0.2


def test_swirl_pair_force_conserves_momentum_and_aniso_drag_acts_per_axis():
    cfg = HiddenSourceConfig(kappa=0.0, pair_strength=1.0, pair_swirl=0.8)
    ep = HiddenSourceEnv(cfg).rollout(3, render=False)
    P = ep.truth["vel"].sum(axis=1)                              # 等质量：内力（含切向）成对抵消
    assert np.abs(P - P[0] * np.exp(-cfg.drag * ep.t)[:, None]).max() < 1e-6
    cfg2 = HiddenSourceConfig(kappa=0.0, drag_aniso=0.5)
    e2 = HiddenSourceEnv(cfg2).rollout(3, render=False)
    v = e2.truth["vel"]
    assert np.allclose(v[-1, :, 0] / v[0, :, 0], np.exp(-0.1 * 1.5 * e2.t[-1]), atol=1e-6)
    assert np.allclose(v[-1, :, 1] / v[0, :, 1], np.exp(-0.1 * 0.5 * e2.t[-1]), atol=1e-6)


def test_full_nuisance_model_shrinks_null_statistic_under_misspecification():
    """失配（时变风 + 切向成对力 + 各向异性阻尼）的无源世界：完整嵌套的 ΔR² 应远小于上一版嵌套。"""
    trs = _world(0, kappa=0.0, wind=0.2, wind_period=3.0, pair_strength=1.0, pair_swirl=0.5, drag_aniso=0.5)
    S = pair_field_samples(trs)
    adj, full = locate_adjusted(S, B)["delta_r2"], locate_adjusted_full(S, B)["delta_r2"]
    assert full < 0.5 * adj and full < 0.05
