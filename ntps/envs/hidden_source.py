"""M0-d：隐藏天体——可见物体受一个**看不见**的固定源（软化引力）作用。

a_i = −κ·ρ_i / (|ρ_i|² + ε²)^{3/2} − γ·v_i ,  ρ_i = x_i − c （c 是隐藏源位置，**不渲染**）。
加速度与物体质量无关（等效原理），两个可见物体是同一个场的独立采样。
``kappa=0`` 给出配对对照：相同种子 → 相同的 c 与初始条件，只是没有源。
一个“世界”= 一个 (c, κ)；同一世界的多个回合共享它：``rollout(seed, world_seed=w)`` 的源位置只由 w 决定，
初始条件由 seed 决定（world_seed=None 时源位置由 seed 一并决定，单回合用法）。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.integrate import solve_ivp

from ntps.envs.base import Environment
from ntps.envs.render import Camera, ENTITY_COLORS, add_disc, new_canvas, to_uint8
from ntps.types import Episode


@dataclass
class HiddenSourceConfig:
    kappa: float = 3.0                 # 0 = 无隐藏源
    softening: float = 0.5
    drag: float = 0.1
    radius: float = 0.35
    source_range: float = 2.5          # |c_x|, |c_y| ≤ source_range
    speed_range: tuple[float, float] = (0.2, 0.8)
    arena_half_width: float = 5.0
    resolution: int = 256
    fps: float = 60.0
    duration: float = 5.0
    noise_std: float = 0.0
    # ---- 混杂力（默认关闭，默认行为不变）----
    pair_strength: float = 0.0         # 可见物体之间的软化库仑斥力强度（等质量 1）
    wind: float = 0.0                  # 均匀风的幅值（世界单位/s²），方向由世界种子决定
    wind_period: float = 0.0           # >0：风按 sin(2πt/P+θ) 随时间变化，相位 θ 每个回合不同（失配混杂 A）
    pair_swirl: float = 0.0            # 成对力的**切向**分量强度（非中心力，失配混杂 B）
    drag_aniso: float = 0.0            # 各向异性阻尼：γx=γ(1+a)、γy=γ(1−a)（失配混杂 C）


def _simulate(x0, v0, c, kappa, eps, gamma, t_eval, wind_vec=None, pair=0.0, swirl=0.0, aniso=0.0):
    n = len(x0)
    wfn = (lambda t: np.zeros(2)) if wind_vec is None else (wind_vec if callable(wind_vec) else (lambda t, w0=np.asarray(wind_vec, float): w0))
    gvec = gamma * np.array([1.0 + aniso, 1.0 - aniso])

    def rhs(_t, y):
        x, v = y[: 2 * n].reshape(n, 2), y[2 * n:].reshape(n, 2)
        rho = x - c
        r2 = (rho ** 2).sum(1) + eps * eps
        a = -kappa * rho / r2[:, None] ** 1.5 - gvec * v + wfn(_t)
        if (pair != 0.0 or swirl != 0.0) and n == 2:
            d = x[0] - x[1]
            g = (d @ d + eps * eps) ** 1.5
            f = (pair * d + swirl * np.array([-d[1], d[0]])) / g
            a = a + np.stack([f, -f])
        return np.concatenate([v.ravel(), a.ravel()])

    sol = solve_ivp(rhs, (0.0, t_eval[-1]), np.concatenate([x0.ravel(), v0.ravel()]),
                    method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    y = sol.y.T
    return y[:, : 2 * n].reshape(-1, n, 2), y[:, 2 * n:].reshape(-1, n, 2)


class HiddenSourceEnv(Environment):
    name = "hidden_source"

    def __init__(self, config: HiddenSourceConfig | None = None):
        self.cfg = config or HiddenSourceConfig()
        hw = self.cfg.arena_half_width
        self.camera = Camera.fit(self.cfg.resolution, -hw, hw, -hw, hw)

    def _wind_vec(self, seed, world_seed):
        """恒定风向量，或（wind_period>0）时变风 t→向量；方向由世界决定，时变风的相位由回合决定。"""
        if self.cfg.wind == 0.0:
            return np.zeros(2)
        ang = np.random.default_rng((world_seed if world_seed is not None else seed) + 777).uniform(0, 2 * np.pi)
        u = self.cfg.wind * np.array([np.cos(ang), np.sin(ang)])
        if self.cfg.wind_period <= 0:
            return u
        th = np.random.default_rng(seed + 555).uniform(0, 2 * np.pi)
        P = self.cfg.wind_period
        return lambda t: u * np.sin(2 * np.pi * t / P + th)

    def _initial(self, rng: np.random.Generator, src=None, wind_vec=None):
        """c 与初始条件的采样与 κ 无关（保证配对）：用 κ=0 的直线+阻尼轨迹判定是否留在视野内。"""
        c = self.cfg
        t0 = np.arange(int(round(c.duration * c.fps)) + 1) / c.fps
        if src is None:
            src = rng.uniform(-c.source_range, c.source_range, size=2)
        for _ in range(2000):
            x0 = rng.uniform(-2.5, 2.5, size=(2, 2))
            sp = rng.uniform(*c.speed_range, size=2)
            ang = rng.uniform(0, 2 * np.pi, size=2)
            v0 = np.stack([sp * np.cos(ang), sp * np.sin(ang)], axis=-1)
            pos, _ = _simulate(x0, v0, src, 0.0, c.softening, c.drag, t0, wind_vec, c.pair_strength, c.pair_swirl, c.drag_aniso)
            if np.abs(pos).max() < c.arena_half_width - c.radius - 0.5:
                return src, x0, v0
        raise RuntimeError("初始条件采样失败")

    def rollout(self, seed: int, render: bool = True, world_seed: int | None = None) -> Episode:
        c = self.cfg
        rng = np.random.default_rng(seed)
        src_fixed = None
        if world_seed is not None:
            src_fixed = np.random.default_rng(world_seed).uniform(-c.source_range, c.source_range, size=2)
        wv = self._wind_vec(seed, world_seed)
        src, x0, v0 = self._initial(rng, src_fixed, wv)
        T = int(round(c.duration * c.fps)) + 1
        dt = 1.0 / c.fps
        t = np.arange(T) * dt
        pos, vel = _simulate(x0, v0, src, c.kappa, c.softening, c.drag, t, wv, c.pair_strength, c.pair_swirl, c.drag_aniso)
        frames = None
        if render:
            r_px = c.radius * self.camera.scale
            frames = np.empty((T, self.camera.height, self.camera.width, 3), dtype=np.uint8)
            for i in range(T):
                canvas = new_canvas(self.camera)
                px = self.camera.world_to_px(pos[i])
                for j in range(2):
                    add_disc(canvas, px[j], r_px, ENTITY_COLORS[j])      # 源不渲染
                frames[i] = to_uint8(canvas, c.noise_std, rng)
        return Episode(env=self.name, dt=dt, t=t,
                       truth={"pos": pos, "vel": vel, "source": src, "kappa": c.kappa,
                              "source_px": self.camera.world_to_px(src), "has_source": c.kappa > 0,
                              "wind": (wv(0.0) if callable(wv) else wv)},
                       meta={"seed": seed, "config": asdict(c)}, frames=frames, camera=self.camera)
