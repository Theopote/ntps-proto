"""M1：由轨迹估计运动学量（圆拟合、角度、导数、分段常速）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


def fit_circle(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Kåsa 代数拟合 + 几何残差精修。points: (T,2)。"""
    x, y = points[:, 0], points[:, 1]
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    c0 = sol[:2]
    r0 = np.sqrt(sol[2] + c0 @ c0)

    def resid(p):
        return np.hypot(x - p[0], y - p[1]) - p[2]

    res = least_squares(resid, np.array([c0[0], c0[1], r0]))
    return res.x[:2], float(res.x[2])


def angle_from_pivot(pos_px: np.ndarray, pivot_px: np.ndarray) -> np.ndarray:
    """θ：自“正下方”起算，向右为正（像素 y 向下）。已展开相位。"""
    return np.unwrap(np.arctan2(pos_px[:, 0] - pivot_px[0], pos_px[:, 1] - pivot_px[1]))


def sg_derivative(y: np.ndarray, dt: float, deriv: int, window: int = 15, polyorder: int = 4):
    return savgol_filter(y, window_length=window, polyorder=polyorder, deriv=deriv, delta=dt)


@dataclass
class PlateauVelocities:
    """分段常速：碰撞把时间轴切成若干匀速段，每段取平均速度。"""

    states: np.ndarray        # (S,N,2) 每段各物体速度（像素/秒）
    lengths: np.ndarray       # (S,) 每段样本数


def piecewise_constant_velocity(pos: np.ndarray, dt: float, min_run: int = 3,
                                jump_factor: float = 0.2) -> PlateauVelocities:
    """pos:(T,N,2)。对速度做跳变检测，剔除含碰撞的帧间隔，返回各匀速段均值。"""
    v = np.diff(pos, axis=0) / dt                      # (T-1,N,2)
    dv = np.linalg.norm((v[1:] - v[:-1]).reshape(len(v) - 1, -1), axis=1)
    speed = np.median(np.linalg.norm(v.reshape(len(v), -1), axis=1))
    thr = max(jump_factor * speed, 10.0 * np.median(dv))
    bad = np.zeros(len(v), dtype=bool)
    for i in np.where(dv > thr)[0]:
        bad[i] = bad[i + 1] = True
        if i > 0:
            bad[i - 1] = True
    states, lengths = [], []
    i = 0
    while i < len(v):
        if bad[i]:
            i += 1
            continue
        j = i
        while j < len(v) and not bad[j]:
            j += 1
        if j - i >= min_run:
            states.append(v[i:j].mean(axis=0))
            lengths.append(j - i)
        i = j
    return PlateauVelocities(np.array(states), np.array(lengths))
