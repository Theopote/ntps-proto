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


# ====================================================================== 混杂力下的嵌套模型（M6-b）
@dataclass
class PairFieldSamples:
    x: np.ndarray        # (S,2,2) [样本, 物体, xy] 像素
    v: np.ndarray        # (S,2,2)
    a: np.ndarray        # (S,2,2)
    t: np.ndarray = None     # (S,) 回合内时间（秒）
    ep: np.ndarray = None    # (S,) 回合编号


def pair_field_samples(trajs, window: int = 15, polyorder: int = 3) -> PairFieldSamples:
    """与 field_samples 相同，但保留“两个物体在同一时刻”的配对结构（成对相互作用需要它）。"""
    X, V, A, Tt, E = [], [], [], [], []
    h = window // 2
    for ei, tr in enumerate(trajs):
        pos = tr.interpolate_missing().pos                          # (T,2,2)
        v = np.empty_like(pos); a = np.empty_like(pos)
        for n in range(2):
            for c in range(2):
                v[:, n, c] = sg_derivative(pos[:, n, c], tr.dt, 1, window, polyorder)
                a[:, n, c] = sg_derivative(pos[:, n, c], tr.dt, 2, window, polyorder)
        sl = slice(h, len(pos) - h)
        X.append(pos[sl]); V.append(v[sl]); A.append(a[sl]); Tt.append(tr.t[sl]); E.append(np.full(len(pos[sl]), ei))
    return PairFieldSamples(np.concatenate(X), np.concatenate(V), np.concatenate(A), np.concatenate(Tt), np.concatenate(E))


def _bin_idx(values, n_bins):
    order = np.argsort(values)
    idx = np.empty(len(values), dtype=int)
    idx[order] = np.arange(len(values)) * n_bins // len(values)
    return idx


def _bin_mean(idx, w, n_bins):
    return np.bincount(idx, weights=w, minlength=n_bins) / np.maximum(np.bincount(idx, minlength=n_bins), 1)


def nuisance_fit(s: PairFieldSamples, c=None, use_wind=True, use_pair=True, n_bins=12, n_iter=8,
                 wind_win=None, swirl=False, aniso=False):
    """回溯拟合（backfitting）：a = −γ⊙v + w + pair(r12)·(±d̂12) [+ swirl(r12)·(±p̂12)] [+ src(|x−c|)·ρ̂]。
    默认（wind_win=None, swirl=False, aniso=False）是上一版的“嵌套模型”：恒定风 + 径向成对 + 各向同性阻尼。
    完整嵌套（失配混杂的预先声明扩展）：wind_win=0.5 → 风按 (回合, 0.5 s 窗) 分段常数（两个物体共享同一个风）；
    swirl=True → 再加切向成对曲线；aniso=True → 两个图像轴各自的阻尼系数。
    c=None 即零假设；给定 c 即备择假设（再加源剖面）。返回 (RSS, 参数字典)。"""
    S = len(s.x)
    d = s.x[:, 0] - s.x[:, 1]
    r12 = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    dh = d / r12[:, None]
    pp = np.stack([-dh[:, 1], dh[:, 0]], axis=1)
    idx12 = _bin_idx(r12, n_bins)
    idx12x2 = np.concatenate([idx12, idx12])
    if c is not None:
        rho = s.x - c
        rr = np.maximum(np.linalg.norm(rho, axis=2), 1e-6)
        rh = rho / rr[..., None]
        idxr = _bin_idx(rr.ravel(), n_bins)
    if wind_win is not None:
        key = s.ep.astype(np.int64) * 100000 + np.floor(s.t / wind_win).astype(np.int64)
        _, widx = np.unique(key, return_inverse=True)
        wcnt = np.bincount(widx).astype(float)
    wind = np.zeros((S, 1, 2))
    pair = np.zeros_like(s.a)
    src = np.zeros_like(s.a)
    gam = np.zeros(2)
    vv_axis = (s.v ** 2).sum(axis=(0, 1))
    for _ in range(n_iter):
        res = s.a - wind - pair - src
        gam = -(res * s.v).sum(axis=(0, 1)) / vv_axis
        if not aniso:
            gam = np.full(2, -float((res * s.v).sum() / vv_axis.sum()))
        core = s.a + gam * s.v
        if use_wind:
            r_ = (core - pair - src).mean(axis=1)                          # (S,2) 两个物体共享的风
            if wind_win is None:
                wind = np.broadcast_to(r_.mean(axis=0), (S, 1, 2)).copy()
            else:
                wsum = np.stack([np.bincount(widx, weights=r_[:, k]) for k in range(2)], axis=1)
                wind = (wsum / wcnt[:, None])[widx][:, None, :]
        if use_pair:
            res = core - wind - src
            t = np.concatenate([(res[:, 0] * dh).sum(1), -(res[:, 1] * dh).sum(1)])
            g = _bin_mean(idx12x2, t, n_bins)[idx12]
            pair = np.stack([g[:, None] * dh, -g[:, None] * dh], axis=1)
            if swirl:
                res = core - wind - src - pair
                t = np.concatenate([(res[:, 0] * pp).sum(1), -(res[:, 1] * pp).sum(1)])
                h_ = _bin_mean(idx12x2, t, n_bins)[idx12]
                pair = pair + np.stack([h_[:, None] * pp, -h_[:, None] * pp], axis=1)
        if c is not None:
            res = core - wind - pair
            f = _bin_mean(idxr, (res * rh).sum(2).ravel(), n_bins)[idxr].reshape(S, 2)
            src = f[..., None] * rh
    rss = float(((s.a + gam * s.v - wind - pair - src) ** 2).sum())
    return rss, {"gamma": float(gam.mean()), "gamma_vec": gam, "wind": wind[:, 0, :].mean(axis=0)}


def locate_adjusted(s: PairFieldSamples, bounds, coarse_n: int = 17, use_wind=True, use_pair=True, **kw):
    """嵌套模型检验：零假设 H0 = 阻尼 + 风 + 成对；备择 H1 = H0 + 隐藏源剖面。
    ΔR²_adj = 1 − RSS_H1 / RSS_H0。定位：粗网格（coarse_n²）+ Nelder–Mead 精修。"""
    rss0, _ = nuisance_fit(s, None, use_wind, use_pair, **kw)
    cand = _grid(bounds, coarse_n)
    vals = np.array([nuisance_fit(s, c, use_wind, use_pair, **kw)[0] for c in cand])
    c0 = cand[int(np.argmin(vals))]
    res = minimize(lambda c: nuisance_fit(s, c, use_wind, use_pair, **kw)[0], c0, method="Nelder-Mead",
                   options={"xatol": 0.1, "fatol": 1e-6, "maxiter": 80})
    c = res.x if res.fun <= vals.min() else c0
    rss1, par = nuisance_fit(s, c, use_wind, use_pair, **kw)
    return {"c": c, "delta_r2": 1.0 - rss1 / rss0, "gamma": par["gamma"], "wind": par["wind"]}


FULL = dict(wind_win=0.5, swirl=True, aniso=True)      # 预先声明的“完整嵌套”设置


def locate_adjusted_full(s: PairFieldSamples, bounds, coarse_n: int = 13):
    """完整嵌套模型（见 nuisance_fit）。粗网格取 13×13 以控制耗时。"""
    return locate_adjusted(s, bounds, coarse_n=coarse_n, **FULL)
