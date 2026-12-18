"""M3 基线事件检测器。任何几何得分都要与之比较。"""
from __future__ import annotations

import numpy as np


def accel_score(pos: np.ndarray) -> np.ndarray:
    """二阶差分幅值（非因果、居中）。pos:(T,N,2) -> (T,)。"""
    a = pos[2:] - 2 * pos[1:-1] + pos[:-2]
    out = np.zeros(len(pos))
    out[1:-1] = np.sqrt((a ** 2).sum(axis=(1, 2)))
    return out


def speed_change_score(pos: np.ndarray, dt: float) -> np.ndarray:
    """相邻帧后向速度之差的范数（等价于二阶差分，保留以便与速度跳变检测对照）。"""
    v = np.diff(pos, axis=0) / dt
    d = np.linalg.norm((v[1:] - v[:-1]).reshape(len(v) - 1, -1), axis=1)
    out = np.zeros(len(pos))
    out[2:] = d
    return out


def accel_smooth_score(pos: np.ndarray, dt: float, window: int = 15, polyorder: int = 3) -> np.ndarray:
    """平滑加速度基线：Savitzky–Golay 二阶导数的范数（跨实体、坐标）。
    比原始二阶差分抗噪得多，是平滑相互作用任务上**公平的强基线**（原始二阶差分会被噪声淹没）。"""
    from ntps.perception.kinematics import sg_derivative
    T, N, _ = pos.shape
    a = np.stack([sg_derivative(pos[:, n, c], dt, 2, window, polyorder)
                  for n in range(N) for c in range(2)], axis=1)
    return np.linalg.norm(a, axis=1)


def rel_accel_smooth_score(pos: np.ndarray, dt: float, window: int = 15, polyorder: int = 3) -> np.ndarray:
    """利用“物体对”结构的更强基线：相对位置 d = x2 − x1 的平滑二阶导范数。
    共同的外力/漂移在相对运动里被抵消，相互作用更突出（任务感知的先验，不属于通用方法）。"""
    from ntps.perception.kinematics import sg_derivative
    d = pos[:, 1] - pos[:, 0]
    a = np.stack([sg_derivative(d[:, c], dt, 2, window, polyorder) for c in range(2)], axis=1)
    return np.linalg.norm(a, axis=1)
