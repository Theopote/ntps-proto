"""M7：真实视频（牛顿摆）分析：提取 → 约束几何 → 逐段摆弧拟合 → κ-振幅检验 → 顶点间隔检验 → 敏感性。

用法：python -m ntps.experiments.real_cradle VIDEO.mp4 --out runs/real
说明：槽位/静止高度等像素坐标是针对 1366×720 的该视频标定的（见 cradle_video.py）；换视频需重新标定。
阻尼项 γ 在真实数据上拟合出负值（不物理），所以主分析固定 γ=0，不报告阻尼。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ntps.real.cradle_video import build_arcs, build_arcs_with_pivots, constrained_pivots, track_swinging_ball
from ntps.symbolic.pendulum_fit import (apex, fit_pendulum, kappa_amplitude_slope, per_arc_kappa,
                                        period_from_amplitude)


def analyze(name, arcs, sides=None):
    A = [a for _, a in arcs]
    sin = fit_pendulum(A, "sin", kappa0=5.0, gamma0=0.0)
    sin0 = fit_pendulum(A, "nodamp", kappa0=5.0)
    lin = fit_pendulum(A, "linear", kappa0=5.0, gamma0=0.0)
    ks, am = per_arc_kappa(A, "sin", 0.0); bs = kappa_amplitude_slope(ks, am)
    kl, _ = per_arc_kappa(A, "linear", 0.0); bl = kappa_amplitude_slope(kl, am)
    return {"name": name, "n_arcs": len(A), "kappa_sin": sin0["kappa"], "rms_sin_deg": float(np.rad2deg(sin0["rms"])),
            "kappa_lin": lin["kappa"], "gamma_free_sin": sin["gamma"],
            "slope_sin": bs, "slope_lin": bl, "per_arc": {"kappa_sin": ks.tolist(), "kappa_lin": kl.tolist(), "amp_rad": am.tolist()}}


def apex_intervals(arcs):
    ap = sorted([(apex(a.t, a.theta)[0], abs(apex(a.t, a.theta)[1]), s) for s, a in arcs])
    rows = [(ap[i + 1][0] - ap[i][0], ap[i][1], ap[i + 1][1]) for i in range(len(ap) - 1)
            if ap[i + 1][0] - ap[i][0] < 2.0 and ap[i][2] != ap[i + 1][2]]
    return np.array(rows)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("video"); ap_.add_argument("--out", default="runs/real")
    ap_.add_argument("--plot", action="store_true")
    a = ap_.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fps, track = track_swinging_ball(a.video)
    L0, piv, rms = constrained_pivots(track)
    arcs = build_arcs_with_pivots(track, piv)
    res = {"video": a.video, "fps": fps, "n_track_frames": int(len(track)), "n_detected": int(np.isfinite(track[:, 1]).sum()),
           "L_px": L0, "pivots_px": {k: v.tolist() for k, v in piv.items()}, "circle_rms_px": rms, "analyses": []}
    res["analyses"].append(analyze(f"约束几何 L×1.0 (L={L0:.0f}px)", arcs))
    for sc in (0.85, 1.15):
        pv = {s: np.array([piv[s][0], 514.0 - L0 * sc]) for s in piv}
        res["analyses"].append(analyze(f"约束几何 L×{sc} (L={L0 * sc:.0f}px)", build_arcs_with_pivots(track, pv)))
    info, _ = build_arcs(track)
    res["analyses"].append(analyze("各侧独立圆拟合支点", build_arcs_with_pivots(track, {s: v["pivot_px"] for s, v in info.items()})))
    rows = apex_intervals(arcs)
    k = res["analyses"][0]["kappa_sin"]; kl = res["analyses"][0]["kappa_lin"]
    pred_sin = (period_from_amplitude(k, rows[:, 1]) + period_from_amplitude(k, rows[:, 2])) / 4.0
    pred_lin = np.full(len(rows), np.pi / np.sqrt(kl))
    amp = np.rad2deg((rows[:, 1] + rows[:, 2]) / 2)
    rng = np.random.default_rng(0)
    bs = [np.polyfit(amp[i], rows[i, 0], 1)[0] * 1000 for i in (rng.integers(0, len(amp), len(amp)) for _ in range(3000))]
    res["apex_intervals"] = {"n": int(len(rows)), "measured_mean_s": float(rows[:, 0].mean()),
                             "pred_sin_mean_s": float(pred_sin.mean()), "pred_lin_mean_s": float(pred_lin.mean()),
                             "rel_err_sin": float(((rows[:, 0] - pred_sin) / pred_sin).mean()),
                             "rel_err_lin": float(((rows[:, 0] - pred_lin) / pred_lin).mean()),
                             "slope_ms_per_deg": float(np.polyfit(amp, rows[:, 0], 1)[0] * 1000),
                             "theory_slope_sin_ms_per_deg": float(np.polyfit(amp, pred_sin, 1)[0] * 1000),   # 用同一批振幅代入非线性周期公式
                             "kappa_from_intervals": float(k * (pred_sin.mean() / rows[:, 0].mean()) ** 2),   # 使预测间隔均值等于实测所需的 κ
                             "slope_ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
    (out / "real_cradle.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for r in res["analyses"]:
        print(f"{r['name']:<28} 弧{r['n_arcs']:>2} κ_sin={r['kappa_sin']:.2f} κ_lin={r['kappa_lin']:.2f} rms={r['rms_sin_deg']:.2f}° "
              f"斜率 sin={r['slope_sin'][0]:+.3f}[{r['slope_sin'][1]:+.2f},{r['slope_sin'][2]:+.2f}] lin={r['slope_lin'][0]:+.3f}[{r['slope_lin'][1]:+.2f},{r['slope_lin'][2]:+.2f}]")
    ai = res["apex_intervals"]
    print(f"顶点间隔(n={ai['n']}): 实测{ai['measured_mean_s']:.3f}s 非线性预测{ai['pred_sin_mean_s']:.3f}s({ai['rel_err_sin']*100:+.1f}%) "
          f"线性预测{ai['pred_lin_mean_s']:.3f}s({ai['rel_err_lin']*100:+.1f}%)")
    print(f"间隔-振幅斜率: 实测 {ai['slope_ms_per_deg']:+.1f} ms/° CI[{ai['slope_ci'][0]:+.1f},{ai['slope_ci'][1]:+.1f}]  非线性理论 {ai['theory_slope_sin_ms_per_deg']:+.1f}  线性理论 0；"
          f"使间隔吻合所需的 κ = {ai['kappa_from_intervals']:.2f}（弧拟合 κ_sin = {k:.2f}）")
    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(13, 8))
        ok = np.isfinite(track[:, 1])
        ax[0, 0].plot(track[ok, 0], track[ok, 1], ".", ms=2); ax[0, 0].set_title("提取的球 x(t)（px）"); ax[0, 0].set_xlabel("t (s)")
        for s, arc in arcs:
            ax[0, 1].plot(arc.t, np.rad2deg(arc.theta), "-", lw=1)
        ax[0, 1].set_title("自由摆弧 θ(t)（度）"); ax[0, 1].set_xlabel("t (s)")
        pa = res["analyses"][0]["per_arc"]; amp2 = np.rad2deg(pa["amp_rad"])
        ax[1, 0].plot(amp2, pa["kappa_sin"], "o", label="sin 模型"); ax[1, 0].plot(amp2, pa["kappa_lin"], "s", label="线性模型")
        ax[1, 0].set_xlabel("弧振幅 (°)"); ax[1, 0].set_ylabel("逐弧 κ (1/s²)"); ax[1, 0].legend(); ax[1, 0].set_title("逐弧 κ 随振幅")
        ax[1, 1].plot(amp, rows[:, 0], "o", label="实测间隔"); ax[1, 1].plot(amp, pred_sin, "x", label="非线性预测"); ax[1, 1].axhline(pred_lin[0], c="gray", ls="--", label="线性预测")
        ax[1, 1].set_xlabel("相邻顶点平均振幅 (°)"); ax[1, 1].set_ylabel("相邻顶点间隔 (s)"); ax[1, 1].legend(); ax[1, 1].set_title("顶点间隔 vs 振幅")
        plt.tight_layout(); plt.savefig(out / "real_cradle.png", dpi=90)
    print("输出:", out)


if __name__ == "__main__":
    main()
