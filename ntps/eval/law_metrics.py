"""律发现评估：与真值力曲线比较（评估代码可读真值，发现算法不可）。"""
from __future__ import annotations

import numpy as np

from ntps.envs.softscatter import SoftScatterConfig, radial_force
from ntps.symbolic.pair_laws import PairSamples, RadialLawModel


def true_profile_px(cfg: SoftScatterConfig, scale: float, r_px, body: int = 0):
    """真值径向加速度曲线（像素单位），body=0/1 → 斥力大小 F/m_body。"""
    m = cfg.masses[body]
    return scale * radial_force(np.asarray(r_px, float) / scale, cfg) / m


def eval_range(s: PairSamples, lo_q: float = 5, hi_q: float = 95) -> np.ndarray:
    return np.linspace(np.percentile(s.r, lo_q), np.percentile(s.r, hi_q), 80)


def profile_nrmse(model: RadialLawModel, cfg, scale, r_grid, body: int = 0) -> float:
    est = model.f1(r_grid) if body == 0 else model.f2(r_grid)
    tru = true_profile_px(cfg, scale, r_grid, body)
    return float(np.sqrt(np.mean((est - tru) ** 2)) / np.max(np.abs(tru)))


def mass_ratio_hat(model: RadialLawModel, r_grid) -> float:
    f1, f2 = model.f1(r_grid), model.f2(r_grid)
    ok = np.abs(f2) > 1e-2 * np.max(np.abs(f2))
    return float(np.median(f1[ok] / f2[ok])) if ok.any() else float("nan")


def heldout_r2(model: RadialLawModel, s: PairSamples) -> float:
    pred = model.predict_a(s)
    res = ((s.a - pred) ** 2).sum()
    tot = ((s.a - s.a.mean(axis=0, keepdims=True)) ** 2).sum()
    return float(1.0 - res / tot)


def drag_only_r2(gamma: float, s: PairSamples) -> float:
    """参照：只有阻尼、没有相互作用的模型能解释多少方差。"""
    res = ((s.a + gamma * s.v) ** 2).sum()
    tot = ((s.a - s.a.mean(axis=0, keepdims=True)) ** 2).sum()
    return float(1.0 - res / tot)
