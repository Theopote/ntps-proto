"""M3：局部变分自由能（高斯预测编码形式）。

局部生成模型：对每个实体用最近 m 帧位置做 order 阶多项式外推，预测下一帧；
惊喜度 F_t = ½ e_t² / s_t²（+常数），e_t 为预测残差，s_t² 为**因果**的残差尺度
（过去 med_window 帧残差平方的中位数，带下限）。全程因果、可在线运行。
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def extrapolation_weights(m: int, order: int) -> np.ndarray:
    """等间隔 m 个点做 order 阶最小二乘多项式，外推到第 m 个位置的权重（长度 m）。"""
    V = np.vander(np.arange(m, dtype=float), order + 1, increasing=True)
    target = np.vander(np.array([float(m)]), order + 1, increasing=True)
    return (target @ np.linalg.pinv(V))[0]


def prediction_residual_sq(pos: np.ndarray, m: int = 5, order: int = 2) -> np.ndarray:
    """pos:(T,N,2) -> e²:(T,)，前 m 帧为 NaN。残差跨实体、坐标求平方和。"""
    T = len(pos)
    w = extrapolation_weights(m, order)
    win = sliding_window_view(pos, window_shape=m, axis=0)      # (T-m+1,N,2,m)
    pred = win[: T - m] @ w                                       # (T-m,N,2)  预测第 m..T-1 帧
    e2 = ((pos[m:] - pred) ** 2).sum(axis=(1, 2))
    out = np.full(T, np.nan)
    out[m:] = e2
    return out


def free_energy_series(pos: np.ndarray, m: int = 5, order: int = 2,
                       med_window: int = 30, floor: float = 1e-8) -> np.ndarray:
    """局部自由能序列 F_t（T,），NaN 位置填 0。"""
    e2 = prediction_residual_sq(pos, m, order)
    F = np.zeros(len(pos))
    for t in range(m + 1, len(pos)):
        hist = e2[max(m, t - med_window): t]
        s2 = max(float(np.median(hist)), floor)
        F[t] = 0.5 * e2[t] / s2
    return F


def refine_onset(F: np.ndarray, peak: int, back: int = 6, frac: float = 0.05) -> int:
    """把峰值帧回溯到“首次出现惊喜”的起始帧：[peak−back, peak] 内第一个 F ≥ frac·F[peak] 的帧。
    因果预测器遇到速度跳变后残差会继续增大（外推放大），峰值系统性地晚于事件，起始帧才是合理的事件时刻。"""
    lo = max(peak - back, 0)
    idx = np.where(F[lo: peak + 1] >= frac * F[peak])[0]
    return lo + int(idx[0]) if len(idx) else peak
