"""M7：从若干段**自由摆弧**拟合单摆方程（轨迹拟合/打靶法，避免对噪声数据求二阶导）。

每段摆弧 k 有自己的初始条件 (θ0_k, ω0_k)；κ、γ 全局共享。变量投影：给定 (κ,γ)，每段的 (θ0,ω0) 由
小规模最小二乘求出；外层只优化 (κ,γ)。三个模型（参数个数相同，可直接比较残差）：
  sin    ：θ'' = −κ sinθ − γ θ'            （非线性摆）
  linear ：θ'' = −κ θ − γ θ'               （小角近似）
  nodamp ：θ'' = −κ sinθ                   （无阻尼，γ=0，仅 κ）
κ 的单位是（视频时间）⁻²，γ 的单位是（视频时间）⁻¹。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import ellipk


@dataclass
class Arc:
    t: np.ndarray        # (n,) 秒
    theta: np.ndarray    # (n,) 弧度（自最低点起算）


def _simulate(model: str, kappa: float, gamma: float, th0: float, w0: float, t: np.ndarray) -> np.ndarray:
    if model == "linear":
        f = lambda _t, y: [y[1], -kappa * y[0] - gamma * y[1]]
    else:
        f = lambda _t, y: [y[1], -kappa * np.sin(y[0]) - gamma * y[1]]
    sol = solve_ivp(f, (t[0], t[-1]), [th0, w0], t_eval=t, method="RK45", rtol=1e-8, atol=1e-10)
    out = sol.y[0]
    return out if len(out) == len(t) else np.full(len(t), 1e3)


def _fit_arc(model, kappa, gamma, arc: Arc):
    """给定 (κ,γ)，求该弧的最优 (θ0, ω0)；初值取前几个点的差分。"""
    k = min(4, len(arc.t) - 1)
    w_init = (arc.theta[k] - arc.theta[0]) / (arc.t[k] - arc.t[0])
    res = least_squares(lambda p: _simulate(model, kappa, gamma, p[0], p[1], arc.t) - arc.theta,
                        [arc.theta[0], w_init], method="lm", xtol=1e-9, ftol=1e-9)
    return res.x, res.fun


def total_residual(model, params, arcs):
    kappa, gamma = (params[0], 0.0) if model == "nodamp" else (params[0], params[1])
    return np.concatenate([_fit_arc(model, kappa, gamma, a)[1] for a in arcs])


def fit_pendulum(arcs: list[Arc], model: str = "sin", kappa0: float = 5.0, gamma0: float = 0.05):
    """返回 dict：kappa, gamma, rms（弧度）, n。"""
    x0 = [kappa0] if model == "nodamp" else [kappa0, gamma0]
    lb = [1e-3] if model == "nodamp" else [1e-3, -1.0]
    ub = [1e3] if model == "nodamp" else [1e3, 5.0]
    res = least_squares(lambda p: total_residual(model, p, arcs), x0, bounds=(lb, ub), diff_step=1e-3,
                        xtol=1e-8, ftol=1e-8)
    r = res.fun
    return {"model": model, "kappa": float(res.x[0]), "gamma": 0.0 if model == "nodamp" else float(res.x[1]),
            "rms": float(np.sqrt(np.mean(r ** 2))), "n": int(len(r))}


def period_from_amplitude(kappa: float, theta0) -> np.ndarray:
    """精确非线性单摆周期 T = 4 K(sin²(θ0/2)) / √κ（无阻尼）。"""
    th = np.asarray(theta0, float)
    return 4.0 * ellipk(np.sin(th / 2.0) ** 2) / np.sqrt(kappa)


def apex(t: np.ndarray, th: np.ndarray, half: int = 6):
    """顶点（|θ| 最大处）的时刻与角度：在最大值附近做抛物线拟合。"""
    k = int(np.argmax(np.abs(th)))
    lo, hi = max(k - half, 0), min(k + half + 1, len(t))
    c = np.polyfit(t[lo:hi] - t[k], th[lo:hi], 2)
    t_ap = t[k] - c[1] / (2 * c[0])
    return float(t_ap), float(np.polyval(c, t_ap - t[k]))


def per_arc_kappa(arcs: list[Arc], model: str, gamma: float, kappa0: float = 5.0):
    """对每段弧单独拟合 κ（γ 固定、(θ0,ω0) 自由）。返回 (κ_k 数组, 各弧振幅 |θ|max 数组)。
    kappa0 必须接近真值（κ 过远时每段弧会陷入局部极小，周期不对的 κ 也可能“拟合”一小段）。
    正确的模型应给出与振幅无关的 κ_k；线性模型的 κ_k 会随振幅增大而系统性变小（≈ κ(1−θ²/8)）。"""
    ks, amps = [], []
    for a in arcs:
        def resid(p):
            kk = p[0]
            return _fit_arc(model, kk, gamma, a)[1]
        r = least_squares(resid, [kappa0], bounds=([1e-2], [1e3]), diff_step=1e-3, xtol=1e-8, ftol=1e-8)
        ks.append(float(r.x[0])); amps.append(float(np.max(np.abs(a.theta))))
    return np.array(ks), np.array(amps)


def kappa_amplitude_slope(ks: np.ndarray, amps: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """κ_k 对 amp² 的相对斜率 b：κ_k ≈ κ̄(1 + b·(amp² − mean(amp²)))。返回 (b, CI下, CI上)。
    线性模型理论值约 −1/8 ≈ −0.125；与振幅无关的正确模型应为 0。"""
    x = amps ** 2 - np.mean(amps ** 2)
    def slope(idx):
        xx, yy = x[idx], ks[idx]
        return np.polyfit(xx, yy / np.mean(yy), 1)[0]
    rng = np.random.default_rng(seed)
    b = slope(np.arange(len(ks)))
    bs = np.array([slope(rng.integers(0, len(ks), len(ks))) for _ in range(n_boot)])
    return float(b), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
