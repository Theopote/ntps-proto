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
