import numpy as np

from ntps.envs import SoftScatterConfig, SoftScatterEnv
from ntps.eval.law_metrics import true_profile_px
from ntps.symbolic.active import disagreement, px_rollout, select_experiment
from ntps.symbolic.pair_laws import RadialLawModel


def _true_model(cfg, scale):
    f1 = lambda r: true_profile_px(cfg, scale, np.asarray(r, float), 0)
    f2 = lambda r: -true_profile_px(cfg, scale, np.asarray(r, float), 1)
    return RadialLawModel("truth", np.array([cfg.drag, cfg.drag]), [f1, f2])


def test_px_rollout_with_true_law_matches_simulator():
    cfg = SoftScatterConfig(law="gaussian", strength=2.0)
    env = SoftScatterEnv(cfg)
    ep = env.rollout(4, render=False)
    pos = env.camera.world_to_px(ep.truth["pos"])
    vel = np.stack([ep.truth["vel"][..., 0] * env.camera.scale, -ep.truth["vel"][..., 1] * env.camera.scale], axis=-1)
    d = px_rollout(_true_model(cfg, env.camera.scale), pos[0], vel[0], ep.dt, 120)
    assert np.abs(d - (pos[:121, 0] - pos[:121, 1])).max() < 0.5          # 像素


def test_disagreement_zero_for_identical_models_positive_for_different():
    cfg = SoftScatterConfig(law="coulomb", strength=2.0)
    env = SoftScatterEnv(cfg)
    sc = env.camera.scale
    m = _true_model(cfg, sc)
    weak = RadialLawModel("weak", np.array([cfg.drag] * 2), [lambda r: 0.3 * m.f1(r), lambda r: -0.3 * m.f2(r)])
    x0, v0, dur = env.sample_probe_ic(np.random.default_rng(0))
    xp, vp = env.ic_to_px(x0, v0)
    n = int(dur * cfg.fps)
    assert disagreement([m, m], xp, vp, 1 / cfg.fps, n) == 0.0
    assert disagreement([m, weak], xp, vp, 1 / cfg.fps, n) > 1.0


def test_probe_distribution_reaches_smaller_separations_than_default():
    env = SoftScatterEnv(SoftScatterConfig(law="gaussian", strength=2.0))
    rng = np.random.default_rng(0)
    probe = [env.rollout_ic(*env.sample_probe_ic(rng)[:2], render=False,
                            duration=2.4).truth["min_sep"] for _ in range(12)]
    default = [env.rollout(s, render=False).truth["min_sep"] for s in range(12)]
    assert np.median(probe) < 0.7 * np.median(default)


def test_select_experiment_returns_valid_candidate():
    cfg = SoftScatterConfig(law="coulomb", strength=2.0)
    env = SoftScatterEnv(cfg)
    m = _true_model(cfg, env.camera.scale)
    weak = RadialLawModel("weak", np.array([cfg.drag] * 2), [lambda r: 0.3 * m.f1(r), lambda r: -0.3 * m.f2(r)])
    x0, v0, dur, score = select_experiment(env, [m, weak], np.random.default_rng(1), n_cand=6)
    assert x0.shape == (2, 2) and v0.shape == (2, 2) and dur > 0 and score > 0
