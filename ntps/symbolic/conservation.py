"""M2：守恒量发现（零空间法）。

对候选特征 φ(状态)，若某线性组合 c·φ 在每个回合内恒定，则
``c ∈ null(centered Φ)``（每回合单独去均值，因为守恒常数随回合而变）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def momentum_features(states: np.ndarray) -> np.ndarray:
    """states:(S,N,2) -> (S,2N)，顺序 [vx1,vy1,vx2,vy2,...]。"""
    return states.reshape(len(states), -1)


def kinetic_features(states: np.ndarray) -> np.ndarray:
    """states:(S,N,2) -> (S,N)，各物体 |v|²。"""
    return (states ** 2).sum(axis=-1)


@dataclass
class ConservationResult:
    singular_values: np.ndarray       # 归一化奇异值（降序，长度=特征数）
    null_basis: np.ndarray            # (d,K) 零空间基（行向量）
    rel_tol: float

    @property
    def n_conserved(self) -> int:
        return len(self.null_basis)


def discover_conserved(blocks: list[np.ndarray], rel_tol: float = 0.02) -> ConservationResult:
    centered = np.vstack([b - b.mean(axis=0, keepdims=True) for b in blocks])
    K = centered.shape[1]
    _, s, vt = np.linalg.svd(centered, full_matrices=True)
    s_full = np.zeros(K)
    s_full[: len(s)] = s
    rel = s_full / max(s_full.max(), 1e-300)
    return ConservationResult(rel, vt[rel < rel_tol], rel_tol)


def mass_ratio_from_momentum(res: ConservationResult) -> float:
    """两体：零空间 ⊂ span{(m1,0,m2,0),(0,m1,0,m2)}，返回 m2/m1。"""
    c = res.null_basis
    if c.shape[1] != 4 or len(c) == 0:
        raise ValueError("仅支持两体动量（K=4）且需非空零空间")
    return float((c[:, 0] * c[:, 2] + c[:, 1] * c[:, 3]).sum() / (c[:, 0] ** 2 + c[:, 1] ** 2).sum())


def mass_ratio_from_energy(res: ConservationResult) -> float:
    """两体：零空间 = span{(m1,m2)}，返回 m2/m1。"""
    c = res.null_basis
    if c.shape[1] != 2 or len(c) != 1:
        raise ValueError("能量零空间应恰为 1 维")
    return float(c[0, 1] / c[0, 0])
