"""M0-a：2D 无摩擦刚性圆盘弹性碰撞（事件驱动，精确碰撞时刻，无子步误差）。

质量是**隐藏参数**：圆盘大小相同、颜色仅用于身份编码，质量比只能从动力学推断。
当前版本：无墙壁（TODO：可选反射墙），每回合恰好发生一次两体碰撞。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from ntps.envs.base import Environment
from ntps.envs.render import Camera, ENTITY_COLORS, add_disc, new_canvas, to_uint8
from ntps.types import Episode


@dataclass
class DiscCollisionConfig:
    masses: tuple[float, float] | None = (1.0, 2.5)   # 隐藏质量；固定 => 同一对物体多次碰撞
    mass_range: tuple[float, float] = (1.0, 4.0)      # masses=None 时每回合随机
    radius: float = 0.35               # 世界单位
    speed_range: tuple[float, float] = (0.8, 1.8)
    t_collision_range: tuple[float, float] = (1.0, 2.0)
    min_approach_speed: float = 0.4
    arena_half_width: float = 5.0
    resolution: int = 256
    fps: float = 60.0
    duration: float = 3.5
    noise_std: float = 0.0


def _collide(v1, v2, m1, m2, n):
    """弹性碰撞，n 为 1→2 的单位法向。"""
    rel = float((v1 - v2) @ n)
    v1n = v1 - (2.0 * m2 / (m1 + m2)) * rel * n
    v2n = v2 + (2.0 * m1 / (m1 + m2)) * rel * n
    return v1n, v2n


def simulate_two_discs(x, v, m, radius, dt_frame, n_frames):
    """返回 pos(T,2,2), vel(T,2,2), 碰撞时刻列表。x,v: (2,2)。"""
    x = x.copy().astype(float)
    v = v.copy().astype(float)
    R = 2.0 * radius
    pos = np.zeros((n_frames, 2, 2))
    vel = np.zeros((n_frames, 2, 2))
    events: list[float] = []
    t_now = 0.0
    pos[0], vel[0] = x, v
    for k in range(1, n_frames):
        remaining = dt_frame
        while True:
            d = x[1] - x[0]
            w = v[1] - v[0]
            a = w @ w
            b = d @ w
            c = d @ d - R * R
            t_hit = np.inf
            if a > 0 and b < 0:
                disc = b * b - a * c
                if disc >= 0:
                    t_hit = max((-b - np.sqrt(disc)) / a, 0.0)
            if t_hit <= remaining:
                x += v * t_hit
                remaining -= t_hit
                t_now += t_hit
                n = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0])
                v[0], v[1] = _collide(v[0], v[1], m[0], m[1], n)
                events.append(t_now)
            else:
                x += v * remaining
                t_now += remaining
                break
        pos[k], vel[k] = x, v
    return pos, vel, events


class DiscCollisionEnv(Environment):
    name = "disc_collision"

    def __init__(self, config: DiscCollisionConfig | None = None):
        self.cfg = config or DiscCollisionConfig()
        c = self.cfg
        hw = c.arena_half_width
        self.camera = Camera.fit(c.resolution, -hw, hw, -hw, hw)

    def _sample(self, rng: np.random.Generator):
        c = self.cfg
        n_frames = int(round(c.duration * c.fps)) + 1
        dt = 1.0 / c.fps
        for _ in range(500):
            m = (np.array(c.masses, dtype=float) if c.masses is not None
                 else rng.uniform(*c.mass_range, size=2))
            phi = rng.uniform(0, 2 * np.pi)
            n = np.array([np.cos(phi), np.sin(phi)])
            P = rng.uniform(-0.5, 0.5, size=2)
            xc = np.stack([P - c.radius * n, P + c.radius * n])
            sp = rng.uniform(*c.speed_range, size=2)
            ang = rng.uniform(0, 2 * np.pi, size=2)
            v = np.stack([sp * np.cos(ang), sp * np.sin(ang)], axis=-1)
            if (v[0] - v[1]) @ n < c.min_approach_speed:
                continue
            tc = rng.uniform(*c.t_collision_range)
            x0 = xc - v * tc
            pos, vel, ev = simulate_two_discs(x0, v, m, c.radius, dt, n_frames)
            if len(ev) != 1:
                continue
            if np.abs(pos).max() > c.arena_half_width - c.radius - 0.1:
                continue
            return m, pos, vel, ev, dt, n_frames
        raise RuntimeError("采样失败：请放宽 arena/速度配置")

    def rollout(self, seed: int, render: bool = True) -> Episode:
        c = self.cfg
        rng = np.random.default_rng(seed)
        m, pos, vel, ev, dt, T = self._sample(rng)
        frames = None
        if render:
            r_px = c.radius * self.camera.scale
            frames = np.empty((T, self.camera.height, self.camera.width, 3), dtype=np.uint8)
            for k in range(T):
                canvas = new_canvas(self.camera)
                px = self.camera.world_to_px(pos[k])
                for i in range(2):
                    add_disc(canvas, px[i], r_px, ENTITY_COLORS[i])
                frames[k] = to_uint8(canvas, c.noise_std, rng)
        return Episode(
            env=self.name, dt=dt, t=np.arange(T) * dt,
            truth={"pos": pos, "vel": vel, "mass": m, "collision_times": np.array(ev)},
            meta={"seed": seed, "config": asdict(c)},
            frames=frames, camera=self.camera,
        )
