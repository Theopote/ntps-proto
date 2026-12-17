"""M2 基线：感知 → 运动学 → SINDy / 零空间。**NTPS 几何内核必须在此基线之上证明价值。**"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ntps.perception import kinematics as kin
from ntps.symbolic import (SINDy, discover_conserved, kinetic_features,
                           mass_ratio_from_energy, mass_ratio_from_momentum,
                           momentum_features, polynomial_trig_library)
from ntps.types import Trajectories


# ---------------------------------------------------------------- 单摆
@dataclass
class PendulumDiscovery:
    kappa_hat: float
    support: list[str]
    equation: str
    r2: float
    pivot_px: np.ndarray
    radius_px: float


def pendulum_series(traj: Trajectories, window: int = 15, polyorder: int = 4):
    pos = traj.interpolate_missing().pos[:, 0, :]
    center, radius = kin.fit_circle(pos)
    theta = kin.angle_from_pivot(pos, center)
    th1 = kin.sg_derivative(theta, traj.dt, 1, window, polyorder)
    th2 = kin.sg_derivative(theta, traj.dt, 2, window, polyorder)
    s = slice(window // 2, -(window // 2))
    return np.stack([theta[s], th1[s]], axis=1), th2[s], center, radius


def discover_pendulum(trajs: list[Trajectories], threshold: float = 0.5,
                      window: int = 15, polyorder: int = 4) -> PendulumDiscovery:
    Xs, ys, c, r = [], [], None, None
    for tr in trajs:
        X, y, c, r = pendulum_series(tr, window, polyorder)
        Xs.append(X); ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    lib = polynomial_trig_library(["th", "w"], degree=2, trig=True)
    model = SINDy(lib, threshold=threshold).fit(X, y)
    sup = model.support()
    coef = dict(zip(lib.names, model.coef_[:, 0]))
    return PendulumDiscovery(kappa_hat=float(-coef.get("sin(th)", 0.0)), support=sup,
                             equation=model.equation("th_ddot"), r2=model.r2(X, y),
                             pivot_px=c, radius_px=r)


# ---------------------------------------------------------------- 碰撞
@dataclass
class CollisionDiscovery:
    n_momentum_laws: int
    n_energy_laws: int
    mass_ratio_momentum: float
    mass_ratio_energy: float
    sv_momentum: np.ndarray
    sv_energy: np.ndarray


def discover_collision_invariants(trajs: list[Trajectories], rel_tol: float = 0.02) -> CollisionDiscovery:
    mom, kin_blocks = [], []
    for tr in trajs:
        st = kin.piecewise_constant_velocity(tr.interpolate_missing().pos, tr.dt).states
        if len(st) < 2:
            continue
        mom.append(momentum_features(st)); kin_blocks.append(kinetic_features(st))
    pm = discover_conserved(mom, rel_tol)
    en = discover_conserved(kin_blocks, rel_tol)
    return CollisionDiscovery(
        n_momentum_laws=pm.n_conserved, n_energy_laws=en.n_conserved,
        mass_ratio_momentum=mass_ratio_from_momentum(pm),
        mass_ratio_energy=mass_ratio_from_energy(en),
        sv_momentum=pm.singular_values, sv_energy=en.singular_values)
