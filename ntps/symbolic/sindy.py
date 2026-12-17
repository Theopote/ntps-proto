"""M2：自实现的 SINDy（STLSQ）——不依赖 pysindy，便于离线与审计。

``y = Θ(X) ξ``，Θ 为候选函数库；序贯阈值最小二乘得到稀疏系数。
阈值作用于**原始量纲**的系数；列归一化仅用于改善条件数。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Callable

import numpy as np


@dataclass
class FeatureLibrary:
    names: list[str]
    funcs: list[Callable[[np.ndarray], np.ndarray]]

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.stack([f(X) for f in self.funcs], axis=1)


def polynomial_trig_library(var_names: list[str], degree: int = 2, trig: bool = True) -> FeatureLibrary:
    names, funcs = ["1"], [lambda X: np.ones(len(X))]
    nv = len(var_names)
    for d in range(1, degree + 1):
        for comb in combinations_with_replacement(range(nv), d):
            names.append("*".join(var_names[i] for i in comb))
            funcs.append(lambda X, comb=comb: np.prod(X[:, list(comb)], axis=1))
    if trig:
        for i, n in enumerate(var_names):
            names.append(f"sin({n})"); funcs.append(lambda X, i=i: np.sin(X[:, i]))
            names.append(f"cos({n})"); funcs.append(lambda X, i=i: np.cos(X[:, i]))
    return FeatureLibrary(names, funcs)


def _ridge_solve(A: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    G = A.T @ A + ridge * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ y)


def stlsq(theta: np.ndarray, y: np.ndarray, threshold: float = 0.1,
          ridge: float = 1e-8, max_iter: int = 20) -> np.ndarray:
    """返回原始量纲下的系数 (p, k)。"""
    y2 = y[:, None] if y.ndim == 1 else y
    norms = np.linalg.norm(theta, axis=0)
    norms[norms == 0] = 1.0
    A = theta / norms
    coef = _ridge_solve(A, y2, ridge) / norms[:, None]
    for _ in range(max_iter):
        small = np.abs(coef) < threshold
        new = coef.copy()
        new[small] = 0.0
        for j in range(y2.shape[1]):
            idx = ~small[:, j]
            if idx.any():
                new[idx, j] = _ridge_solve(A[:, idx], y2[:, j], ridge) / norms[idx]
        if np.allclose(new, coef):
            coef = new
            break
        coef = new
    return coef


class SINDy:
    def __init__(self, library: FeatureLibrary, threshold: float = 0.1, ridge: float = 1e-8):
        self.library, self.threshold, self.ridge = library, threshold, ridge
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SINDy":
        self.coef_ = stlsq(self.library.transform(X), y, self.threshold, self.ridge)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.library.transform(X) @ self.coef_

    def r2(self, X: np.ndarray, y: np.ndarray) -> float:
        y2 = y[:, None] if y.ndim == 1 else y
        res = ((y2 - self.predict(X)) ** 2).sum()
        tot = ((y2 - y2.mean(axis=0)) ** 2).sum()
        return float(1.0 - res / tot)

    def equation(self, target: str, col: int = 0) -> str:
        terms = [f"{c:+.4g}*{n}" for c, n in zip(self.coef_[:, col], self.library.names) if c != 0.0]
        return f"{target} = " + (" ".join(terms) if terms else "0")

    def support(self, col: int = 0) -> list[str]:
        return [n for c, n in zip(self.coef_[:, col], self.library.names) if c != 0.0]
