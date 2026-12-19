"""M6：隐藏源定位。观测模型（像素单位）：a = f(|x−c|)·(x−c)/|x−c| − γ·v，c 未知。

三种方法 + 一个平凡基线（输出都是 c 的估计，像素坐标）：
* ``locate_triangulation`` 无律假设：去阻尼后的加速度方向是通过 x 的一条直线，c 是这些线的加权最小二乘交点；
* ``locate_profile``      无律假设：对每个候选 c，把去阻尼加速度的径向分量对 |x−c| 做分箱回归，残差最小者为 c
                           （profile likelihood；比三角测量多用了“幅值只依赖距离”这一信息）；
* ``locate_param_oracle`` **已知力律形式**（软化引力，ε 已知）的变量投影最小二乘——上界基线，非通用方法；
* ``centroid_baseline``   所有观测位置的均值（sanity 基线）。
检测统计量 ΔR² = 1 − RSS_model / RSS_仅阻尼。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ntps.perception.kinematics import sg_derivative


@dataclass
class FieldSamples:
    x: np.ndarray        # (S,2) 像素
    v: np.ndarray        # (S,2) 像素/秒
    a: np.ndarray        # (S,2) 像素/秒²


def field_samples(trajs, window: int = 15, polyorder: int = 3) -> FieldSamples:
    X, V, A = [], [], []
    h = window // 2
    for tr in trajs:
        pos = tr.interpolate_missing().pos                          # (T,N,2)
        for n in range(pos.shape[1]):
            v = np.stack([sg_derivative(pos[:, n, c], tr.dt, 1, window, polyorder) for c in range(2)], axis=1)
            a = np.stack([sg_derivative(pos[:, n, c], tr.dt, 2, window, polyorder) for c in range(2)], axis=1)
            sl = slice(h, len(pos) - h)
            X.append(pos[sl, n]); V.append(v[sl]); A.append(a[sl])
    return FieldSamples(np.concatenate(X), np.concatenate(V), np.concatenate(A))


def drag_only(s: FieldSamples):
    g = -float((s.a * s.v).sum() / (s.v ** 2).sum())
    res = s.a + g * s.v
    return float((res ** 2).sum()), g


def _grid(bounds, n):
    xs = np.linspace(bounds[0], bounds[1], n); ys = np.linspace(bounds[2], bounds[3], n)
    return np.array([(x, y) for y in ys for x in xs])


# ---------------------------------------------------------------- 非参数径向剖面
def profile_rss(s: FieldSamples, c, n_bins: int = 12, n_iter: int = 6):
    rho = s.x - c
    r = np.maximum(np.linalg.norm(rho, axis=1), 1e-6)
    rh = rho / r[:, None]
    order = np.argsort(r)
    idx = np.empty(len(r), dtype=int)
    idx[order] = np.arange(len(r)) * n_bins // len(r)
    cnt = np.maximum(np.bincount(idx, minlength=n_bins), 1)
    g = 0.0
    for _ in range(n_iter):
        rad = ((s.a + g * s.v) * rh).sum(1)
        f = (np.bincount(idx, weights=rad, minlength=n_bins) / cnt)[idx]
        g = -float((((s.a - f[:, None] * rh) * s.v).sum()) / (s.v ** 2).sum())
    res = s.a - f[:, None] * rh + g * s.v
    return float((res ** 2).sum()), g


def locate_profile(s: FieldSamples, bounds, grid_n: int = 33):
    rss0, _ = drag_only(s)
    cand = _grid(bounds, grid_n)
    vals = np.array([profile_rss(s, c)[0] for c in cand])
    c0 = cand[int(np.argmin(vals))]
    res = minimize(lambda c: profile_rss(s, c)[0], c0, method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1e-6, "maxiter": 200})
    c = res.x if res.fun <= vals.min() else c0
    rss, g = profile_rss(s, c)
    return {"c": c, "delta_r2": 1.0 - rss / rss0, "gamma": g}


# ---------------------------------------------------------------- 已知形式（上界基线）
def vp_rss(s: FieldSamples, c, eps_px: float):
    rho = s.x - c
    r2 = (rho ** 2).sum(1) + eps_px ** 2
    basis = -rho / r2[:, None] ** 1.5
    X = np.stack([basis.ravel(), -s.v.ravel()], axis=1)
    y = s.a.ravel()
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ coef
    return float(res @ res), coef


def locate_param_oracle(s: FieldSamples, bounds, eps_px: float, grid_n: int = 33):
    rss0, _ = drag_only(s)
    cand = _grid(bounds, grid_n)
    vals = np.array([vp_rss(s, c, eps_px)[0] for c in cand])
    c0 = cand[int(np.argmin(vals))]
    res = minimize(lambda c: vp_rss(s, c, eps_px)[0], c0, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-9, "maxiter": 400})
    c = res.x if res.fun <= vals.min() else c0
    rss, coef = vp_rss(s, c, eps_px)
    return {"c": c, "delta_r2": 1.0 - rss / rss0, "kappa_px": float(coef[0]), "gamma": float(coef[1])}


# ---------------------------------------------------------------- 三角测量（无幅值信息）
def locate_triangulation(s: FieldSamples, gammas=np.linspace(0.0, 0.4, 17)):
    best = None
    for g in gammas:
        ar = s.a + g * s.v
        mag = np.linalg.norm(ar, axis=1)
        u = ar / np.maximum(mag, 1e-9)[:, None]
        w = mag ** 2
        P = np.eye(2)[None] - u[:, :, None] * u[:, None, :]                  # (S,2,2) 到直线的垂直投影
        A = (w[:, None, None] * P).sum(0)
        b = (w[:, None, None] * P @ s.x[:, :, None]).sum(0)[:, 0]
        try:
            c = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        d = np.einsum("sij,sj->si", P, s.x - c)
        score = float((w * (d ** 2).sum(1)).sum() / w.sum())
        if best is None or score < best[0]:
            best = (score, c, g)
    return {"c": best[1], "gamma": float(best[2])}


def centroid_baseline(s: FieldSamples):
    return {"c": s.x.mean(axis=0)}
