"""M0-b：非线性单摆 θ'' + (g/l) sin θ = 0（高精度 DOP853 积分）。

θ 自最低点起算，向右为正。大摆幅（最高 ~2.2 rad）保证 sinθ 与 θ 可区分。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.integrate import solve_ivp

from ntps.envs.base import Environment
from ntps.envs.render import (Camera, ENTITY_COLORS, ROD_LEVEL, add_disc,
                              add_segment, new_canvas, to_uint8)
from ntps.types import Episode


@dataclass
class PendulumConfig:
    g: float = 9.806
    length: float = 1.0
    theta0_range: tuple[float, float] = (0.4, 2.2)
    bob_radius: float = 0.07
    rod_half_width: float = 0.012
    draw_rod: bool = True
    resolution: int = 256
    fps: float = 60.0
    duration: float = 6.0
    noise_std: float = 0.0


class PendulumEnv(Environment):
    name = "pendulum"

    def __init__(self, config: PendulumConfig | None = None):
        self.cfg = config or PendulumConfig()
        self.camera = Camera.fit(self.cfg.resolution, -1.5, 1.5, -2.0, 1.0)

    def rollout(self, seed: int, render: bool = True) -> Episode:
        c = self.cfg
        rng = np.random.default_rng(seed)
        th0 = rng.uniform(*c.theta0_range) * rng.choice([-1.0, 1.0])
        T = int(round(c.duration * c.fps)) + 1
        dt = 1.0 / c.fps
        t = np.arange(T) * dt
        kappa = c.g / c.length
        sol = solve_ivp(lambda _t, y: [y[1], -kappa * np.sin(y[0])], (0.0, t[-1]),
                        [th0, 0.0], method="DOP853", t_eval=t, rtol=1e-11, atol=1e-12)
        theta, omega = sol.y
        pos = np.stack([c.length * np.sin(theta), -c.length * np.cos(theta)], axis=-1)[:, None, :]

        frames = None
        if render:
            cam = self.camera
            piv = cam.world_to_px([0.0, 0.0])
            r_px = c.bob_radius * cam.scale
            frames = np.empty((T, cam.height, cam.width, 3), dtype=np.uint8)
            for k in range(T):
                canvas = new_canvas(cam)
                bob = cam.world_to_px(pos[k, 0])
                if c.draw_rod:
                    add_segment(canvas, piv, bob, c.rod_half_width * cam.scale,
                                (ROD_LEVEL,) * 3)
                add_disc(canvas, bob, r_px, ENTITY_COLORS[0])
                frames[k] = to_uint8(canvas, c.noise_std, rng)
        return Episode(
            env=self.name, dt=dt, t=t,
            truth={"pos": pos, "theta": theta, "omega": omega,
                   "kappa": kappa, "g": c.g, "length": c.length},
            meta={"seed": seed, "config": asdict(c)},
            frames=frames, camera=self.camera,
        )
