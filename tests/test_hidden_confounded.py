import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.symbolic.hidden_source import (field_samples, locate_adjusted, locate_profile, nuisance_fit,
                                         pair_field_samples)
from ntps.types import Trajectories

B = (20, 236, 20, 236)


def _world(w, noise_px=0.03, n_ep=4, **kw):
    env = HiddenSourceEnv(HiddenSourceConfig(**kw))
    trs = []
    for i in range(n_ep):
        ep = env.rollout(w * 100 + i, render=False, world_seed=w)
        pos = env.camera.world_to_px(ep.truth["pos"]) + np.random.default_rng(w * 100 + i).normal(0, noise_px, (len(ep.t), 2, 2))
        trs.append(Trajectories(ep.t, pos, np.ones((len(ep.t), 2)), [0, 1]))
    return env, ep, trs


def test_confounder_fields_default_off_and_pairing_preserved():
    a = HiddenSourceEnv().rollout(3, render=False, world_seed=5)
    b = HiddenSourceEnv(HiddenSourceConfig(wind=0.0, pair_strength=0.0)).rollout(3, render=False, world_seed=5)
    assert np.allclose(a.truth["pos"], b.truth["pos"])
    kw = dict(wind=0.2, pair_strength=1.0)
    p = HiddenSourceEnv(HiddenSourceConfig(kappa=0.5, **kw)).rollout(11, render=False, world_seed=4)
    c = HiddenSourceEnv(HiddenSourceConfig(kappa=0.0, **kw)).rollout(11, render=False, world_seed=4)
    assert np.allclose(p.truth["wind"], c.truth["wind"]) and np.allclose(p.truth["pos"][0], c.truth["pos"][0])
    assert np.isclose(np.linalg.norm(p.truth["wind"]), 0.2)


def test_naive_method_false_alarms_on_wind_but_nested_model_does_not():
    _, _, trs = _world(0, kappa=0.0, wind=0.2)                   # 没有隐藏源，只有风
    naive = locate_profile(field_samples(trs), B)["delta_r2"]
    adj = locate_adjusted(pair_field_samples(trs), B)["delta_r2"]
    assert naive > 0.2 and adj < 0.02


def test_nested_model_localises_source_under_wind_and_pair_force_and_recovers_wind():
    env, ep, trs = _world(0, kappa=0.5, wind=0.2, pair_strength=1.0)
    r = locate_adjusted(pair_field_samples(trs), B)
    sc = env.camera.scale
    assert np.linalg.norm(r["c"] - ep.truth["source_px"]) / sc < 0.15
    w_px = np.array([ep.truth["wind"][0] * sc, -ep.truth["wind"][1] * sc])
    assert np.linalg.norm(r["wind"] - w_px) / np.linalg.norm(w_px) < 0.15
    assert r["delta_r2"] > 0.2


def test_nested_null_model_recovers_pure_wind_and_drag():
    _, ep, trs = _world(1, kappa=0.0, wind=0.2)
    rss, par = nuisance_fit(pair_field_samples(trs), None)
    assert abs(par["gamma"] - 0.1) < 0.02
