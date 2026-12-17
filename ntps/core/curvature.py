"""M3：离散 Ollivier-Ricci 曲率 + 离散里奇流 + 手术（割边）。

* 曲率：κ(x,y) = 1 − W1(μ_x, μ_y) / d(x,y)，μ_x = α δ_x + (1−α) U(N(x))（lazy 随机游走，α=0.5）；
* 里奇流（Ni et al. 2019 形式）：w_e ← w_e (1 − η κ_e)，再整体重归一化到总边长不变；
  正曲率边收缩、负曲率边（瓶颈）膨胀；
* 手术：流之后割掉“被拉长”的边，连通分量即不同的动力学区段。
这是对论文“变分里奇流 + 拓扑手术”的**离散类比**，不等价于连续黎曼里奇流。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

from ntps.core.graph import all_pairs, components


@lru_cache(maxsize=None)
def _constraints(a: int, b: int) -> np.ndarray:
    return np.vstack([np.kron(np.eye(a), np.ones((1, b))), np.kron(np.ones((1, a)), np.eye(b))])


def _w1(mx: np.ndarray, my: np.ndarray, C: np.ndarray) -> float:
    a, b = C.shape
    res = linprog(C.ravel(), A_eq=_constraints(a, b), b_eq=np.concatenate([mx, my]),
                  bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"最优传输失败: {res.message}")
    return float(res.fun)


def edge_list(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.where(np.triu(L > 0, k=1))
    return i, j


def ollivier_ricci(L: np.ndarray, alpha: float = 0.5, D: np.ndarray | None = None):
    """返回 (i, j, kappa)：每条无向边一个曲率。"""
    D = all_pairs(L) if D is None else D
    nbrs = [np.nonzero(L[v])[0] for v in range(len(L))]
    ei, ej = edge_list(L)
    kap = np.empty(len(ei))
    for e, (x, y) in enumerate(zip(ei, ej)):
        Sx = np.concatenate([[x], nbrs[x]])
        Sy = np.concatenate([[y], nbrs[y]])
        mx = np.concatenate([[alpha], np.full(len(nbrs[x]), (1 - alpha) / len(nbrs[x]))])
        my = np.concatenate([[alpha], np.full(len(nbrs[y]), (1 - alpha) / len(nbrs[y]))])
        kap[e] = 1.0 - _w1(mx, my, D[np.ix_(Sx, Sy)]) / D[x, y]
    return ei, ej, kap


def node_curvature(n: int, ei: np.ndarray, ej: np.ndarray, kap: np.ndarray):
    """节点标量曲率：关联边曲率的均值与最小值。孤立点为 NaN。"""
    s = np.zeros(n); c = np.zeros(n); mn = np.full(n, np.inf)
    for a, b, k in zip(ei, ej, kap):
        for v in (a, b):
            s[v] += k; c[v] += 1; mn[v] = min(mn[v], k)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    mn[c == 0] = np.nan
    return mean, mn


def ricci_flow(L: np.ndarray, n_iter: int = 8, eta: float = 1.0, alpha: float = 0.5):
    """返回 (流之后的边长矩阵, 每步 (min,mean,max) 曲率历史)。"""
    W = L.copy()
    ei, ej = edge_list(W)
    total = W[ei, ej].sum()
    hist = []
    for _ in range(n_iter):
        _, _, kap = ollivier_ricci(W, alpha)
        hist.append((float(kap.min()), float(kap.mean()), float(kap.max())))
        w = W[ei, ej]
        w = np.maximum(w * (1.0 - eta * kap), 1e-3 * w)
        w *= total / w.sum()
        W[ei, ej] = W[ej, ei] = w
    return W, hist


def cut_long_edges(W: np.ndarray, factor: float = 3.0):
    """手术：割掉 w > factor × 中位数 的边。返回 (割后图, 被割边 (i,j,w), 分量数, 标签)。"""
    ei, ej = edge_list(W)
    w = W[ei, ej]
    thr = factor * np.median(w)
    cut = w > thr
    Wc = W.copy()
    Wc[ei[cut], ej[cut]] = Wc[ej[cut], ei[cut]] = 0.0
    n, lab = components(Wc)
    return Wc, np.stack([ei[cut], ej[cut], w[cut]], axis=1) if cut.any() else np.zeros((0, 3)), n, lab


def cut_by_gap(W: np.ndarray, min_ratio: float = 2.0, max_cut_frac: float = 0.1):
    """尺度不变的手术规则：把边权降序排列，在第一个 w_i / w_{i+1} ≥ min_ratio 的断层处切割，
    割掉其上全部边；若无断层则不割。最多割 max_cut_frac 比例的边。
    （“中位数×倍数”规则在流收敛、中位数塌缩时会误割桥端点的邻边，见 tests 中的回归测试。）
    返回值与 ``cut_long_edges`` 相同。"""
    ei, ej = edge_list(W)
    w = W[ei, ej]
    order = np.argsort(w)[::-1]
    ws = w[order]
    m = max(int(max_cut_frac * len(w)), 1)
    ratios = ws[:m] / np.maximum(ws[1: m + 1], 1e-12)
    hit = np.where(ratios >= min_ratio)[0]
    ncut = int(hit[0]) + 1 if len(hit) else 0
    cut_idx = order[:ncut]
    Wc = W.copy()
    Wc[ei[cut_idx], ej[cut_idx]] = Wc[ej[cut_idx], ei[cut_idx]] = 0.0
    n, lab = components(Wc)
    cut = np.stack([ei[cut_idx], ej[cut_idx], w[cut_idx]], axis=1) if ncut else np.zeros((0, 3))
    return Wc, cut, n, lab
