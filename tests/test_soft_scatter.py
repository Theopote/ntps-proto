import numpy as np

from ntps.envs import SoftScatterConfig, SoftScatterEnv
from ntps.baselines.event_baselines import accel_smooth_score, rel_accel_smooth_score


def _ep(A, seed=3, render=False):
    return SoftScatterEnv(SoftScatterConfig(strength=A)).rollout(seed, render=render)


def test_total_momentum_decays_exactly_with_drag():
    """内力成对抵消，只剩阻尼：P(t) = P(0)·exp(−γt)，与相互作用强度无关。"""
    g = SoftScatterConfig().drag
    for A in (0.0, 0.3, 3.0):
        ep = _ep(A)
        m, v = ep.truth["mass"], ep.truth["vel"]
        P = (m[None, :, None] * v).sum(1)
        ref = P[0][None, :] * np.exp(-g * ep.t)[:, None]
        assert np.abs(P - ref).max() < 1e-7


def test_paired_control_shares_initial_conditions():
    a, b = _ep(0.0, seed=7), _ep(1.0, seed=7)
    assert np.allclose(a.truth["pos"][0], b.truth["pos"][0]) and np.allclose(a.truth["vel"][0], b.truth["vel"][0])
    assert not a.truth["interacting"] and b.truth["interacting"]


def test_repulsion_increases_closest_approach_and_has_no_velocity_jumps():
    s0, s1 = _ep(0.0).truth["min_sep"], _ep(1.0).truth["min_sep"]
    assert s1 > s0
    v = _ep(3.0).truth["vel"]
    assert np.abs(np.diff(v, axis=0)).max() < 0.05           # 对比碰撞环境单次跳变 ≳ 1


def test_smoothed_baselines_run_and_have_right_shape():
    ep = _ep(1.0)
    pos = ep.camera.world_to_px(ep.truth["pos"])
    for f in (accel_smooth_score, rel_accel_smooth_score):
        s = f(pos, ep.dt)
        assert s.shape == (len(ep.t),) and np.isfinite(s).all()
