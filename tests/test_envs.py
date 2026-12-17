import numpy as np
from ntps.envs import DiscCollisionEnv, PendulumEnv


def test_collision_conserves_momentum_and_energy():
    ep = DiscCollisionEnv().rollout(0, render=False)
    m, v = ep.truth["mass"], ep.truth["vel"]
    P = (m[None, :, None] * v).sum(1)
    E = 0.5 * (m[None, :] * (v ** 2).sum(-1)).sum(1)
    assert np.ptp(P, axis=0).max() < 1e-9
    assert np.ptp(E) < 1e-9
    assert len(ep.truth["collision_times"]) == 1


def test_determinism():
    a = DiscCollisionEnv().rollout(5)
    b = DiscCollisionEnv().rollout(5)
    assert np.array_equal(a.frames, b.frames)
    c = PendulumEnv().rollout(5, render=False)
    d = PendulumEnv().rollout(5, render=False)
    assert np.array_equal(c.truth["theta"], d.truth["theta"])


def test_pendulum_energy_conserved():
    ep = PendulumEnv().rollout(1, render=False)
    th, w, k = ep.truth["theta"], ep.truth["omega"], ep.truth["kappa"]
    E = 0.5 * w ** 2 - k * np.cos(th)
    assert np.ptp(E) < 1e-7


def test_truth_not_in_frames():
    ep = PendulumEnv().rollout(2)
    assert ep.frames.dtype == np.uint8 and ep.frames.ndim == 4
