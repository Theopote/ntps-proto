"""M0-c：软势场 + 线性阻尼的两体散射（**无速度跳变**，用于“基线会失效”的任务）。

力：软化库仑斥力 F = A·d/(|d|²+ε²)^{3/2}（作用在物体 1 上，d = x1 − x2），
阻尼：−γ·v 作用在每个物体上。因此
* 没有任何不连续：二阶差分/速度跳变检测器看不到“事件”，相互作用只表现为平滑的加速度隆起；
* 总动量按 P(t)=P(0)·exp(−γt) 衰减（内力成对抵消，只有阻尼耗散）——可用于测试；
* ``strength=0`` 给出**配对对照**：相同种子产生完全相同的初始条件，只是不相互作用。

事件定义：两物体最近接近时刻 t_ca（在 10× 细网格上求得）。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.integrate import solve_ivp

from ntps.envs.base import Environment
from ntps.envs.render import Camera, ENTITY_COLORS, add_disc, new_canvas, to_uint8
from ntps.types import Episode


@dataclass
class SoftScatterConfig:
    masses: tuple[float, float] = (1.0, 2.5)
    strength: float = 0.3              # A；0 = 无相互作用（配对对照）
    softening: float = 0.3             # ε
    law: str = "coulomb"               # coulomb（幂律族）| yukawa | gaussian | exp（A·e^{-r/λ}，不在任何预设函数库内）
    yukawa_range: float = 1.0          # λ
    gauss_width: float = 1.0           # w
    drag: float = 0.2                  # γ（1/s）
    radius: float = 0.35
    impact_range: tuple[float, float] = (0.5, 1.3)
    rel_speed_range: tuple[float, float] = (1.0, 2.0)
    t_ca_range: tuple[float, float] = (1.5, 2.5)
    drift_speed: float = 0.3
    arena_half_width: float = 5.0
    resolution: int = 256
    fps: float = 60.0
    duration: float = 4.0
    noise_std: float = 0.0


def radial_force(r, cfg: "SoftScatterConfig"):
    """作用在物体 1 上、沿 +d̂ 方向（斥力为正）的力的大小 F(r)，d = x1 − x2。
    评估代码用它构造真值力曲线；与 ``pair_force`` 的向量形式一致（有测试）。"""
    r = np.asarray(r, dtype=float)
    A, eps = cfg.strength, cfg.softening
    if cfg.law == "coulomb":
        return A * r / (r ** 2 + eps ** 2) ** 1.5
    if cfg.law == "yukawa":
        rs = np.sqrt(r ** 2 + eps ** 2)
        lam = cfg.yukawa_range
        return A * (r / rs) * np.exp(-rs / lam) * (1.0 / rs ** 2 + 1.0 / (lam * rs))
    if cfg.law == "gaussian":
        w = cfg.gauss_width
        return A * r * np.exp(-r ** 2 / (2 * w * w)) / (w * w)
    if cfg.law == "exp":                                  # 指数衰减力（λ 复用 yukawa_range）
        rs = np.sqrt(r ** 2 + eps ** 2)
        return A * np.exp(-rs / cfg.yukawa_range) * (r / rs)
    raise ValueError(f"未知力律: {cfg.law}")


def pair_force(d: np.ndarray, cfg: "SoftScatterConfig") -> np.ndarray:
    r = float(np.linalg.norm(d))
    if r < 1e-12:
        return np.zeros(2)
    return radial_force(r, cfg) * d / r


def _simulate(x0, v0, m, cfg: "SoftScatterConfig", t_eval, strength=None):
    gamma = cfg.drag
    if strength is not None and strength != cfg.strength:
        from dataclasses import replace
        cfg = replace(cfg, strength=strength)

    def rhs(_t, y):
        x1, x2, v1, v2 = y[0:2], y[2:4], y[4:6], y[6:8]
        F = pair_force(x1 - x2, cfg)
        return np.concatenate([v1, v2, F / m[0] - gamma * v1, -F / m[1] - gamma * v2])

    y0 = np.concatenate([x0[0], x0[1], v0[0], v0[1]])
    sol = solve_ivp(rhs, (0.0, t_eval[-1]), y0, method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    y = sol.y.T
    return y[:, [0, 1, 2, 3]].reshape(-1, 2, 2), y[:, [4, 5, 6, 7]].reshape(-1, 2, 2)


class SoftScatterEnv(Environment):
    name = "soft_scatter"

    def __init__(self, config: SoftScatterConfig | None = None):
        self.cfg = config or SoftScatterConfig()
        hw = self.cfg.arena_half_width
        self.camera = Camera.fit(self.cfg.resolution, -hw, hw, -hw, hw)

    def _initial(self, rng: np.random.Generator, rel_speed_range=None, impact_range=None, t_ca_range=None):
        """采样与 strength 无关（保证配对）：用 A=0 的轨迹判定是否留在视野内。
        三个范围参数可覆盖配置（默认不变；随机数使用顺序与默认完全一致）。"""
        c = self.cfg
        rel_speed_range = rel_speed_range or c.rel_speed_range
        impact_range = impact_range or c.impact_range
        t_ca_range = t_ca_range or c.t_ca_range
        m = np.array(c.masses, dtype=float)
        M = m.sum()
        t_eval0 = np.arange(int(round(c.duration * c.fps)) + 1) / c.fps
        for _ in range(500):
            ang = rng.uniform(0, 2 * np.pi)
            u = np.array([np.cos(ang), np.sin(ang)])
            up = np.array([-u[1], u[0]])
            s = rng.uniform(*rel_speed_range)
            b = rng.uniform(*impact_range) * rng.choice([-1.0, 1.0])
            t_ca = rng.uniform(*t_ca_range)
            V = rng.uniform(-c.drift_speed, c.drift_speed, size=2)
            w = -s * u                                   # 相对速度 v2 − v1
            d0 = b * up + s * u * t_ca                   # 相对位置 x2 − x1（无力时 t_ca 达到最近）
            X0 = -V * t_ca
            x0 = np.stack([X0 - (m[1] / M) * d0, X0 + (m[0] / M) * d0])
            v0 = np.stack([V - (m[1] / M) * w, V + (m[0] / M) * w])
            pos, _ = _simulate(x0, v0, m, c, t_eval0, strength=0.0)
            if np.abs(pos).max() < c.arena_half_width - c.radius - 1.0:
                return m, x0, v0
        raise RuntimeError("初始条件采样失败：请放宽配置")

    # ---- 干预接口（主动实验）：系统可以指定初始条件 ----
    WIDE = dict(rel_speed_range=(1.0, 2.6), impact_range=(0.02, 1.0), t_ca_range=(1.6, 2.4))

    def sample_ic(self, rng: np.random.Generator, wide: bool = False):
        """返回 (x0, v0)（世界单位，形状 (2,2)）。wide=True 使用更宽的速度/碰撞参数范围（能探到更小的间距）。"""
        _, x0, v0 = self._initial(rng, **(self.WIDE if wide else {}))
        return x0, v0

    def sample_probe_ic(self, rng: np.random.Generator):
        """“探测”初始条件：高速、近似正碰，用来探到更小的间距（力更强的区域）。
        回合缩短到 2.4 s 以保证物体始终在视野内。返回 (x0, v0, duration)。"""
        c = self.cfg
        m = np.array(c.masses, dtype=float)
        M = m.sum()
        dur = 2.4
        t_eval0 = np.arange(int(round(dur * c.fps)) + 1) / c.fps
        for _ in range(500):
            ang = rng.uniform(0, 2 * np.pi)
            u = np.array([np.cos(ang), np.sin(ang)]); up = np.array([-u[1], u[0]])
            s_ = rng.uniform(1.6, 3.2)
            b = rng.uniform(0.0, 0.5) * rng.choice([-1.0, 1.0])
            t_ca = rng.uniform(0.8, 1.1)
            V = rng.uniform(-c.drift_speed, c.drift_speed, size=2)
            w = -s_ * u
            d0 = b * up + s_ * u * t_ca
            X0 = -V * t_ca
            x0 = np.stack([X0 - (m[1] / M) * d0, X0 + (m[0] / M) * d0])
            v0 = np.stack([V - (m[1] / M) * w, V + (m[0] / M) * w])
            pos, _ = _simulate(x0, v0, m, c, t_eval0, strength=0.0)
            if np.abs(pos).max() < c.arena_half_width - c.radius - 0.6:
                return x0, v0, dur
        raise RuntimeError("探测初始条件采样失败")

    def ic_to_px(self, x0, v0):
        """世界单位初始条件 -> 像素单位（位置、速度；y 轴翻转）。"""
        sc = self.camera.scale
        return self.camera.world_to_px(x0), np.stack([v0[:, 0] * sc, -v0[:, 1] * sc], axis=-1)

    def rollout_ic(self, x0, v0, seed: int = 0, render: bool = True, duration=None) -> Episode:
        """从指定初始条件做实验（干预）。"""
        m = np.array(self.cfg.masses, dtype=float)
        return self._build(m, np.asarray(x0, float), np.asarray(v0, float), seed, render, np.random.default_rng(seed), duration)

    def rollout(self, seed: int, render: bool = True) -> Episode:
        rng = np.random.default_rng(seed)
        m, x0, v0 = self._initial(rng)
        return self._build(m, x0, v0, seed, render, rng)

    def _build(self, m, x0, v0, seed, render, rng, duration=None) -> Episode:
        c = self.cfg
        T = int(round((duration or c.duration) * c.fps)) + 1
        dt = 1.0 / c.fps
        t = np.arange(T) * dt
        pos, vel = _simulate(x0, v0, m, c, t)
        # 最近接近：10× 细网格
        t_f = np.linspace(0.0, t[-1], 10 * (T - 1) + 1)
        pos_f, _ = _simulate(x0, v0, m, c, t_f)
        sep = np.linalg.norm(pos_f[:, 0] - pos_f[:, 1], axis=1)
        k = int(np.argmin(sep))
        frames = None
        if render:
            r_px = c.radius * self.camera.scale
            frames = np.empty((T, self.camera.height, self.camera.width, 3), dtype=np.uint8)
            for i in range(T):
                canvas = new_canvas(self.camera)
                px = self.camera.world_to_px(pos[i])
                for j in range(2):
                    add_disc(canvas, px[j], r_px, ENTITY_COLORS[j])
                frames[i] = to_uint8(canvas, c.noise_std, rng)
        return Episode(
            env=self.name, dt=dt, t=t,
            truth={"pos": pos, "vel": vel, "mass": m, "strength": c.strength,
                   "event_times": np.array([t_f[k]]), "event_kinds": np.array([2]),   # 2 = 平滑最近接近
                   "min_sep": float(sep[k]), "interacting": c.strength > 0},
            meta={"seed": seed, "config": asdict(c)}, frames=frames, camera=self.camera)
