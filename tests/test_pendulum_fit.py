import numpy as np
from scipy.integrate import solve_ivp

from ntps.symbolic.pendulum_fit import Arc, apex, fit_pendulum, period_from_amplitude


def _arcs(kappa=5.6, gamma=0.04, n=14, noise_deg=0.4, seed=0):
    """合成“牛顿摆式”摆弧：从大振幅摆出再摆回（模拟只在 |θ|>20° 时可见）；每段初值不同。"""
    rng = np.random.default_rng(seed)
    arcs = []
    for k in range(n):
        th0 = np.deg2rad(rng.uniform(35, 65)) * rng.choice([-1, 1])
        t = np.arange(0, 3.0, 1 / 29.97)
        sol = solve_ivp(lambda _t, y: [y[1], -kappa * np.sin(y[0]) - gamma * y[1]], (0, t[-1]), [th0, 0.0],
                        t_eval=t, rtol=1e-10, atol=1e-12)
        th = sol.y[0]
        vis = np.abs(th) > np.deg2rad(20)
        arcs.append(Arc(t[vis][:25], th[vis][:25] + np.deg2rad(noise_deg) * rng.normal(size=vis.sum())[:25]))
    return arcs


def test_recovers_kappa_and_gamma_from_noisy_arcs():
    arcs = _arcs()
    f = fit_pendulum(arcs, "sin", kappa0=3.0, gamma0=0.1)
    assert abs(f["kappa"] - 5.6) / 5.6 < 0.03 and abs(f["gamma"] - 0.04) < 0.05


def test_residuals_alone_cannot_discriminate_but_kappa_amplitude_slope_can():
    """记录一个设计教训：每段弧有自由初值时，sin 与线性模型的残差几乎一样（线性靠把 κ 估偏来补偿）；
    判别量应当是“逐弧 κ 随振幅的变化”：正确模型 ≈ 0，线性模型 ≈ −1/8。"""
    from ntps.symbolic.pendulum_fit import kappa_amplitude_slope, per_arc_kappa
    arcs = _arcs(n=24, noise_deg=0.3, seed=0)
    sin = fit_pendulum(arcs, "sin", kappa0=3.0); lin = fit_pendulum(arcs, "linear", kappa0=3.0)
    assert lin["rms"] / sin["rms"] < 1.5 and lin["kappa"] < 0.95 * sin["kappa"]        # 残差区分不了，但 κ 被估偏
    b_sin = kappa_amplitude_slope(*per_arc_kappa(arcs, "sin", 0.04))
    b_lin = kappa_amplitude_slope(*per_arc_kappa(arcs, "linear", 0.04))
    assert abs(b_sin[0]) < 0.05 and b_lin[0] < -0.06 and b_lin[2] < 0                   # 线性模型斜率的 CI 排除 0


def test_period_amplitude_relation_and_apex_finder():
    assert abs(period_from_amplitude(4.0, 1e-4) - 2 * np.pi / 2.0) < 1e-3          # 小角：2π/√κ
    assert period_from_amplitude(4.0, np.deg2rad(60)) > period_from_amplitude(4.0, np.deg2rad(20))
    t = np.linspace(0, 2, 60); th = 0.9 * np.cos(2 * np.pi * (t - 1.0) / 2.5)
    ta, tha = apex(t, th)
    assert abs(ta - 1.0) < 0.02 and abs(tha - 0.9) < 0.01


def test_constrained_pivots_recover_common_length_from_partial_arcs():
    """合成“只看到弧外侧”的轨迹：两侧端点球，共同摆长 L，支点 x = 静止 x。约束几何应恢复 L（独立圆拟合则病态）。"""
    from ntps.real.cradle_video import constrained_pivots, build_arcs_with_pivots
    rng = np.random.default_rng(0)
    L, xl, xr, yr = 430.0, 525.0, 795.0, 514.0
    rows = []
    for side, xs in (("left", xl), ("right", xr)):
        for k in range(6):
            amp = np.deg2rad(60 - 6 * k) * (-1 if side == "left" else 1)
            th = np.linspace(amp * 0.45, amp, 15).tolist() + np.linspace(amp, amp * 0.45, 15).tolist()
            t0 = 6 + 3 * k + (1.3 if side == "left" else 0)
            for j, tt in enumerate(th):
                x = xs + L * np.sin(tt) + rng.normal(0, 1.0); y = (yr - L) + L * np.cos(tt) + rng.normal(0, 1.0)
                rows.append((t0 + j / 29.97, x, y, 1500))
    track = np.array(sorted(rows))
    Lh, piv, rms = constrained_pivots(track)
    assert abs(Lh - L) / L < 0.03 and max(rms.values()) < 3.0
    arcs = build_arcs_with_pivots(track, piv)
    assert len(arcs) >= 10 and all(np.rad2deg(np.max(np.abs(a.theta))) > 20 for _, a in arcs)
