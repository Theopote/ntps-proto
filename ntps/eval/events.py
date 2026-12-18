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


# ---------------------------------------------------------------- 多事件
def match_frames(est, true, tol: int) -> tuple[int, list[int]]:
    """估计事件帧与真实事件帧做一对一贪心匹配（按偏差升序）。返回 (匹配数, 各匹配的 |偏差|)。"""
    est, true = list(est), list(true)
    pairs = sorted((abs(e - t), i, j) for i, e in enumerate(est) for j, t in enumerate(true) if abs(e - t) <= tol)
    used_e, used_t, offs = set(), set(), []
    for d, i, j in pairs:
        if i in used_e or j in used_t:
            continue
        used_e.add(i); used_t.add(j); offs.append(int(d))
    return len(offs), offs


def topk_peaks(score: np.ndarray, k: int, trim: int, min_dist: int = 6) -> list[int]:
    """裁掉首尾 trim 帧后取得分最高的 k 个局部峰（阈值无关；k 取真实事件数）。"""
    from scipy.signal import find_peaks
    s = np.asarray(score, float).copy()
    s[:trim] = s[-trim:] = s.min() - 1.0
    pk, _ = find_peaks(s, distance=min_dist)
    pk = pk[(pk >= trim) & (pk < len(s) - trim)]
    return sorted(pk[np.argsort(s[pk])[::-1][:k]].tolist())


def boundaries_from_cuts(cut: np.ndarray, max_span: int = 2, merge: int = 3) -> list[float]:
    """由手术割掉的边推断事件位置：只取时间相邻（|i−j|≤max_span）的割边，取较早帧，
    相距 ≤ merge 的合并为一个事件（取均值）。"""
    if len(cut) == 0:
        return []
    fr = sorted(int(min(i, j)) for i, j, _ in cut if abs(int(i) - int(j)) <= max_span)
    groups: list[list[int]] = []
    for f in fr:
        if groups and f - groups[-1][-1] <= merge:
            groups[-1].append(f)
        else:
            groups.append([f])
    return [float(np.mean(g)) for g in groups]
