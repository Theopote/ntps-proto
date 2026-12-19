"""M5：主动实验设计——选择能最大程度区分候选模型的初始条件。

做法（模型分歧驱动，query-by-committee）：
1. 在当前数据上拟合一个**模型委员会**（不同函数形式的力律）；
2. 提出一批候选实验（初始条件），用每个委员会成员在像素空间里**预演**轨迹；
3. 取成员之间相对位置轨迹分歧最大的候选，在真实环境里做这个实验，加入数据，重复。
目的：解决“只用已见 r 范围的数据时，库外形式在未见区域不可识别”的问题（见 DESIGN §8.4）。
"""
from __future__ import annotations

import numpy as np

from ntps.symbolic.pair_laws import RadialLawModel

R_FLOOR = 1.0          # 像素；避免 r→0 的奇异
A_CAP = 1e5            # 像素/秒²；委员会成员外推发散时截断


def _acc(model: RadialLawModel, x, v):
    d = x[0] - x[1]
    r = max(float(np.linalg.norm(d)), R_FLOOR)
    dh = d / r
    a = np.empty((2, 2))
    for b in range(2):
        f = float(np.asarray(model.f_signed(np.array([r]), b)).reshape(-1)[0])
        a[b] = np.clip(f, -A_CAP, A_CAP) * dh - model.gamma[b] * v[b]
    return a


def px_rollout(model: RadialLawModel, x0_px, v0_px, dt: float, n_steps: int) -> np.ndarray:
    """像素空间 RK4 预演，返回相对位置 d(t)=x1−x2，形状 (n_steps+1, 2)。"""
    x, v = np.array(x0_px, float), np.array(v0_px, float)
    out = np.empty((n_steps + 1, 2))
    out[0] = x[0] - x[1]
    for k in range(n_steps):
        k1v = _acc(model, x, v); k1x = v
        k2v = _acc(model, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v); k2x = v + 0.5 * dt * k1v
        k3v = _acc(model, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v); k3x = v + 0.5 * dt * k2v
        k4v = _acc(model, x + dt * k3x, v + dt * k3v); k4x = v + dt * k3v
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        out[k + 1] = x[0] - x[1]
    return np.nan_to_num(out, nan=1e4, posinf=1e4, neginf=-1e4)


def disagreement(models, x0_px, v0_px, dt: float, n_steps: int) -> float:
    """委员会成员预演的相对位置轨迹之间的最大标准差（像素）。"""
    D = np.stack([px_rollout(m, x0_px, v0_px, dt, n_steps) for m in models])      # (M,T,2)
    return float(np.max(np.linalg.norm(D.std(axis=0), axis=1)))


def select_experiment(env, models, rng: np.random.Generator, n_cand: int = 24):
    """从探测分布里提 n_cand 个候选，返回分歧最大者 (x0, v0, duration, score)。"""
    best = None
    for _ in range(n_cand):
        x0, v0, dur = env.sample_probe_ic(rng)
        xp, vp = env.ic_to_px(x0, v0)
        sc = disagreement(models, xp, vp, 1.0 / env.cfg.fps, int(round(dur * env.cfg.fps)))
        if best is None or sc > best[3]:
            best = (x0, v0, dur, sc)
    return best
