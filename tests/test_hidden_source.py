import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.symbolic.hidden_source import (centroid_baseline, drag_only, field_samples, locate_param_oracle,
                                         locate_profile, locate_triangulation)
from ntps.types import Trajectories


def _world(w, kappa=3.0, noise_px=0.03, n_ep=4):
    env = HiddenSourceEnv(HiddenSourceConfig(kappa=kappa))
    trs = []
    for i in range(n_ep):
        ep = env.rollout(w * 100 + i, render=False, world_seed=w)
        pos = env.camera.world_to_px(ep.truth["pos"])
        pos = pos + np.random.default_rng(w * 100 + i).normal(0, noise_px, pos.shape)
        trs.append(Trajectories(ep.t, pos, np.ones(pos.shape[:2]), [0, 1]))
    return env, ep, trs


def test_world_seed_shares_source_across_episodes_and_pairs_with_control():
    env = HiddenSourceEnv()
    a = env.rollout(1, render=False, world_seed=7); b = env.rollout(2, render=False, world_seed=7)
    assert np.allclose(a.truth["source"], b.truth["source"]) and not np.allclose(a.truth["pos"][0], b.truth["pos"][0])
    c = HiddenSourceEnv(HiddenSourceConfig(kappa=0.0)).rollout(1, render=False, world_seed=7)
    assert np.allclose(a.truth["pos"][0], c.truth["pos"][0]) and not c.truth["has_source"]


def test_no_source_gives_pure_drag_decay():
    ep = HiddenSourceEnv(HiddenSourceConfig(kappa=0.0)).rollout(3, render=False)
    v = np.linalg.norm(ep.truth["vel"], axis=-1)
    assert np.allclose(v[-1] / v[0], np.exp(-0.1 * ep.t[-1]))


def test_methods_localise_strong_source_and_beat_centroid():
    for w in (0, 1, 2):
        env, ep, trs = _world(w)
        S = field_samples(trs)
        sc, c_true = env.camera.scale, ep.truth["source_px"]
        b = (20, 236, 20, 236)
        err = lambda c: np.linalg.norm(c - c_true) / sc
        assert err(locate_profile(S, b)["c"]) < 0.05
        assert err(locate_param_oracle(S, b, 0.5 * sc)["c"]) < 0.05
        assert err(locate_triangulation(S)["c"]) < 0.1
        assert err(centroid_baseline(S)["c"]) > 0.3          # 平凡基线不应碰巧成功


def test_detection_statistic_separates_source_from_control():
    env, ep, trs = _world(0, kappa=3.0)
    _, _, trs0 = _world(0, kappa=0.0)
    b = (20, 236, 20, 236)
    pos = locate_profile(field_samples(trs), b)["delta_r2"]
    ctl = locate_profile(field_samples(trs0), b)["delta_r2"]
    assert pos > 0.9 and ctl < 0.5 and pos - ctl > 0.4
