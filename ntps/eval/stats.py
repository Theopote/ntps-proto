"""自助法（bootstrap）置信区间。重采样单位是**回合**（回合内帧不独立）。"""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, stat=np.mean, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.array([stat(v[i]) for i in idx])
    return float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_diff_ci(a, b, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """配对差 mean(a−b) 的 bootstrap CI（按回合配对）。区间不含 0 才视为差异显著。"""
    return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), np.mean, n_boot, alpha, seed)


def auc_ci(pos, neg, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    from ntps.eval.events import auc
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    rng = np.random.default_rng(seed)
    boots = np.array([auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
                      for _ in range(n_boot)])
    return auc(pos, neg), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
