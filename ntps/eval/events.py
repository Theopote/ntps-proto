"""事件检测评估（阈值无关）。

* top1_hit：得分最大的帧是否落在真实事件 ±tol 帧内；
* frame_auc：事件窗口内帧 vs 窗口外帧的 AUC（Mann–Whitney）；
* peak_stat：回合级“有无事件”统计量 = (max − median)/MAD，用于 碰撞回合 vs 单摆回合（阴性对照）的 AUC。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def event_window(T: int, event_frame: int, tol: int) -> np.ndarray:
    m = np.zeros(T, dtype=bool)
    m[max(event_frame - tol, 0): event_frame + tol + 1] = True
    return m


def top1_hit(score: np.ndarray, event_frame: int, tol: int) -> tuple[bool, int]:
    k = int(np.argmax(score))
    return abs(k - event_frame) <= tol, k - event_frame


def frame_auc(score: np.ndarray, event_frame: int, tol: int) -> float:
    m = event_window(len(score), event_frame, tol)
    return auc(score[m], score[~m])


def peak_stat(score: np.ndarray) -> float:
    s = np.asarray(score, float)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-12
    return float((s.max() - med) / mad)
