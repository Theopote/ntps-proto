"""M3：GraphManifold —— 满足 ``core.interfaces.Manifold`` 协议的离散实现。

状态点 z_t = [位置/σ_q , 速度/σ_v]（所有实体拼接）。流程：
inject → build（kNN 图）→ curvature → ricci_flow_step* → surgery → betti。
局部自由能来自 free_energy.py（只用位置，因果）。
"""
from __future__ import annotations

import numpy as np

from ntps.core import curvature as cv
from ntps.core.free_energy import free_energy_series
from ntps.core.graph import components, cycle_rank, knn_graph
from ntps.core.interfaces import EntityState, SurgeryEvent
from ntps.types import Trajectories


def regimes_from_labels(labels: np.ndarray, min_frac: float = 0.1) -> list[tuple[int, int, int]]:
    out = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) >= min_frac * len(labels):
            out.append((int(idx.min()), int(idx.max()), len(idx)))
    return sorted(out)


class GraphManifold:
    def __init__(self, k: int = 6, alpha: float = 0.5, velocity_weight: float = 1.0,
                 temporal_edges: bool = False, fe_order: int = 2, fe_window: int = 5,
                 cut_factor: float = 3.0, cut_rule: str = "factor", gap_ratio: float = 2.0):
        self.k, self.alpha, self.vw = k, alpha, velocity_weight
        self.temporal_edges = temporal_edges
        self.fe_order, self.fe_window, self.cut_factor = fe_order, fe_window, cut_factor
        self.cut_rule, self.gap_ratio = cut_rule, gap_ratio   # "factor"（中位数×倍数）| "gap"（断层规则，尺度不变）
        self.t: list[float] = []
        self.q: list[np.ndarray] = []      # 每帧 (N,2)
        self.p: list[np.ndarray] = []      # 每帧 (N,2)
        self.L: np.ndarray | None = None   # 当前边长矩阵（可被里奇流修改）
        self.L0: np.ndarray | None = None  # 初始边长（流之前）
        self._kappa = None
        self.events: list[SurgeryEvent] = []
        self.labels: np.ndarray | None = None   # 手术后的连通分量标签

    # ---- Manifold 协议 ----
    def inject(self, t: float, entities: list[EntityState]) -> None:
        self.t.append(float(t))
        self.q.append(np.stack([e.q for e in entities]))
        self.p.append(np.stack([e.p for e in entities]))
        self.L = None

    def local_free_energy(self) -> dict[int, float]:
        F = free_energy_series(np.stack(self.q), self.fe_window, self.fe_order)
        return {i: float(f) for i, f in enumerate(F)}

    def ricci_flow_step(self, dt: float = 1.0) -> None:
        self._ensure_graph()
        self.L, _ = cv.ricci_flow(self.L, n_iter=1, eta=dt, alpha=self.alpha)
        self._kappa = None

    def surgery(self) -> list[SurgeryEvent]:
        self._ensure_graph()
        if self.cut_rule == "gap":
            Wc, cut, n, lab = cv.cut_by_gap(self.L, self.gap_ratio)
        else:
            Wc, cut, n, lab = cv.cut_long_edges(self.L, self.cut_factor)
        fe = self.local_free_energy()
        out = []
        for i, j, w in cut:
            i, j = int(i), int(j)
            out.append(SurgeryEvent(t=0.5 * (self.t[i] + self.t[j]), node=i, kind="split",
                                    curvature=float(self.edge_curvature_map().get((i, j), np.nan)),
                                    free_energy_before=fe[i], free_energy_after=fe[j]))
        self.events += out
        self.L = Wc
        self._kappa = None
        self.labels = lab
        return out

    def regimes(self, min_frac: float = 0.1) -> list[tuple[int, int, int]]:
        """手术后足够大的连通分量 -> [(首帧, 末帧, 大小)]，按首帧排序（动力学区段）。"""
        if self.labels is None:
            raise RuntimeError("请先调用 surgery()")
        return regimes_from_labels(self.labels, min_frac)

    def betti(self) -> tuple[int, int, int]:
        self._ensure_graph()
        return components(self.L)[0], cycle_rank(self.L), 0

    # ---- 辅助 ----
    @staticmethod
    def from_trajectories(traj: Trajectories, **kw) -> "GraphManifold":
        g = GraphManifold(**kw)
        pos = traj.interpolate_missing().pos
        vel = np.zeros_like(pos)
        vel[1:] = np.diff(pos, axis=0) / traj.dt         # 后向差分
        vel[0] = vel[1]                                  # 第 0 帧无后向差分：沿用下一帧，避免人为离群点
        for k in range(len(pos)):
            g.inject(traj.t[k], [EntityState(i, pos[k, i], vel[k, i]) for i in range(pos.shape[1])])
        return g

    def features(self) -> np.ndarray:
        Q = np.stack(self.q).reshape(len(self.q), -1)
        P = np.stack(self.p).reshape(len(self.p), -1)
        sq, sp = Q.std() + 1e-12, P.std() + 1e-12
        return np.hstack([Q / sq, self.vw * P / sp])

    def _ensure_graph(self) -> None:
        if self.L is None:
            self.L = knn_graph(self.features(), self.k, self.temporal_edges)
            self.L0 = self.L.copy()
            self._kappa = None

    def curvature(self):
        self._ensure_graph()
        if self._kappa is None:
            self._kappa = cv.ollivier_ricci(self.L, self.alpha)
        return self._kappa

    def edge_curvature_map(self) -> dict[tuple[int, int], float]:
        ei, ej, kap = self.curvature()
        return {(int(a), int(b)): float(k) for a, b, k in zip(ei, ej, kap)}

    def node_scores(self) -> dict[str, np.ndarray]:
        """事件得分（越大越“异常”）：-平均曲率、-最小曲率。"""
        ei, ej, kap = self.curvature()
        mean, mn = cv.node_curvature(len(self.t), ei, ej, kap)
        return {"ricci_mean": -np.nan_to_num(mean, nan=0.0), "ricci_min": -np.nan_to_num(mn, nan=0.0)}
