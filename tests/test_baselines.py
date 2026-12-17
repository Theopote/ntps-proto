from ntps.baselines import discover_collision_invariants, discover_pendulum
from ntps.eval.metrics import rel_error


def test_pendulum_recovers_sin_law(pendulum_trajs):
    trs, truth = pendulum_trajs
    d = discover_pendulum(trs)
    assert d.support == ["sin(th)"]
    assert rel_error(d.kappa_hat, truth["kappa"]) < 0.02


def test_collision_laws_and_mass_ratio(collision_trajs):
    trs, truth = collision_trajs
    c = discover_collision_invariants(trs)
    r = truth["mass"][1] / truth["mass"][0]
    assert c.n_momentum_laws == 2 and c.n_energy_laws == 1
    assert rel_error(c.mass_ratio_momentum, r) < 0.02
    assert rel_error(c.mass_ratio_energy, r) < 0.02
