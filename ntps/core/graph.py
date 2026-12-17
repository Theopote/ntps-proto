"""M3：相空间点云 -> kNN 图（稠密边长矩阵表示，T≲10³ 时足够；更大规模需稀疏化）。

约定：L[i,j] > 0 表示存在边且边长为 L[i,j]；0 表示无边。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path


def knn_graph(F: np.ndarray, k: int, temporal_edges: bool = False) -> np.ndarray:
    """F:(T,d)。对称化的 kNN 图，边长=欧氏距离。可选加入时间相邻边（显式的时间链先验）。"""
    T = len(F)
    D = cdist(F, F)
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    nbr = np.argsort(Dm, axis=1)[:, :k]
    A = np.zeros((T, T), dtype=bool)
    A[np.repeat(np.arange(T), k), nbr.ravel()] = True
    A |= A.T
    if temporal_edges:
        i = np.arange(T - 1)
        A[i, i + 1] = A[i + 1, i] = True
    L = np.where(A, D, 0.0)
    L[L < 1e-12] = np.where(A[L < 1e-12], 1e-12, 0.0)   # 重合点仍保留边
    return L


def all_pairs(L: np.ndarray) -> np.ndarray:
    return shortest_path(csr_matrix(L), directed=False)


def components(L: np.ndarray) -> tuple[int, np.ndarray]:
    n, lab = connected_components(csr_matrix(L), directed=False)
    return int(n), lab


def cycle_rank(L: np.ndarray) -> int:
    """β1 的图版本：E − V + C（独立环路数）。真正的持续同调见 M4.5。"""
    E = int((L > 0).sum() // 2)
    n_comp, _ = components(L)
    return E - len(L) + n_comp
