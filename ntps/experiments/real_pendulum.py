"""M8：真实单摆视频 → κ、g（含标定不确定度）。

python -m ntps.experiments.real_pendulum VIDEO.mp4 --preset {01,02} --out DIR
preset 01：黄绿网球 + 深红门 + 白色长方形（长边 15 cm 已知）；preset 02：乳白球 + 红布 + 竖挂卷尺。
κ 由两种独立方法给出：逐周期（过零点 + 非线性周期公式）与轨迹拟合（打靶）。g = κ·l，l = 支点（线交点）到球心的距离/标定。
标定参照的**平面**可能与摆面不同——所以同时给出每个参照下的 g，不把它们平均成一个“更准”的数。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ntps.real.single_pendulum import (angles_from_pivot, cycle_data, equilibrium_angle, kappa_from_cycles,
                                       mask_nonred_ball, mask_tennis, string_lines_pivot, track_ball)
from ntps.symbolic.pendulum_fit import Arc, fit_pendulum, per_arc_kappa, kappa_amplitude_slope

G_REF = 9.80          # 参考值：仅用于对照，不参与任何拟合


def line_mask_01(im):
    import cv2
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return (h[..., 1] < 115) & (h[..., 2] > 150)


def line_mask_02(im):
    import cv2
    return cv2.morphologyEx(im[..., 1], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 28


def scale_rectangle(path, frame=56, long_side_cm=15.0):
    import cv2
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, frame); _, im = cap.read()
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    w = ((h[..., 1] < 50) & (h[..., 2] > 190)).astype(np.uint8)
    w = cv2.morphologyEx(w, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(w)
    k = 1 + int(np.argmax(st[1:, 4]))
    cnt, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), (a, b), _ = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
    return max(a, b) / long_side_cm, max(a, b)


def scale_tape(path, frames=(10, 400, 900, 1300), x_band=(1283, 1305)):
    """卷尺上每 10 cm 的红框（10、20、30、40、50）→ 线性拟合 px/cm。"""
    import cv2
    cap = cv2.VideoCapture(path); ims = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); _, im = cap.read(); ims.append(im.astype(np.float32))
    im = np.mean(ims, axis=0); b, g, r = im[..., 0], im[..., 1], im[..., 2]
    red = (r - np.maximum(g, b))[:, x_band[0]:x_band[1]].mean(axis=1)
    red_s = cv2.GaussianBlur(red.reshape(-1, 1), (1, 0), sigmaX=0.1, sigmaY=3).ravel(); base = np.median(red_s)
    cen = lambda p: float((np.arange(p - 20, p + 21) * np.clip(red_s[p - 20:p + 21] - base, 0, None)).sum() / np.clip(red_s[p - 20:p + 21] - base, 0, None).sum())
    guess = {10: 217, 20: 392, 30: 567, 40: 743, 50: 919}          # 针对该视频的粗略位置（峰值在其 ±25 px 内精修）
    pos = {k: cen(g_ - 25 + int(np.argmax(red_s[g_ - 25:g_ + 26]))) for k, g_ in guess.items()}
    cm = np.array(list(pos)); yy = np.array(list(pos.values())); c = np.polyfit(cm, yy, 1)
    return float(c[0]), float(np.sqrt(np.mean((yy - np.polyval(c, cm)) ** 2)))


def ball_diameter_px(path, track, kind, frac=0.08):
    """最慢帧（运动模糊最小）上的球的面积等效直径（px）。kind: 'hue'（网球）| 'G'（G 通道 Otsu，乳白球）。"""
    import cv2
    x, y = track["x"], track["y"]
    v = np.hypot(np.gradient(x), np.gradient(y)); slow = np.where(np.isfinite(v) & (v < np.nanpercentile(v, 100 * frac)))[0]
    cap = cv2.VideoCapture(path); d = []
    for i in slow[::max(1, len(slow) // 40)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); _, im = cap.read()
        if kind == "hue":
            m = mask_tennis(im).astype(np.uint8)
        else:
            cx, cy = int(x[i]), int(y[i]); crop = im[cy - 70:cy + 70, cx - 70:cx + 70, 1]
            _, m = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        d.append(2 * np.sqrt(st[1 + int(np.argmax(st[1:, 4])), 4] / np.pi))
    return float(np.median(d)), float(np.std(d))


PRESETS = {
    "01": dict(mask=mask_tennis, track=dict(open_diam=25), line=line_mask_01,
               line_kw=dict(approx_top=(560, 0), min_dx=120, y_top=120, tail=75, band_r=22),
               invalid_x=None, eq_tmin=0.0, amp_mode="both", window=7.0, kappa0=15.0,
               ball=dict(kind="hue", cm=6.7, tol_cm=0.16, label="网球直径 6.7±0.16 cm（标准 6.54–6.86）", r_cm=3.35, mass_g=57.0)),
    "02": dict(mask=mask_nonred_ball, track=dict(roi=(100, 1282, 90, 1000), open_diam=25, area_range=(1500, 12000), min_fill=0.6),
               line=line_mask_02, line_kw=dict(approx_top=(900, 20), min_dx=150, y_top=135, tail=70, band_r=16, x_max=1280),
               invalid_x=1200, eq_tmin=8.0, amp_mode="left", window=6.0, kappa0=21.0,
               ball=dict(kind="G", cm=4.0, tol_cm=0.1, label="乒乓球直径 4.0 cm（**假设**）", r_cm=2.0, mass_g=2.7)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--preset", choices=list(PRESETS), required=True); ap.add_argument("--out", default="runs/real_pendulum")
    a = ap.parse_args(); P = PRESETS[a.preset]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = track_ball(a.video, P["mask"], **P["track"])
    if P["invalid_x"] is not None:
        bad = tr["x"] > P["invalid_x"]; tr["x"] = np.where(bad, np.nan, tr["x"]); tr["y"] = np.where(bad, np.nan, tr["y"])
    t, x, y = tr["t"], tr["x"], tr["y"]
    sp = string_lines_pivot(a.video, tr, P["line"], **P["line_kw"])
    piv = sp["pivot"]; L_px = float(np.nanmean(np.hypot(x - piv[0], y - piv[1]))); L_sd = float(np.nanstd(np.hypot(x - piv[0], y - piv[1])))
    th_img = angles_from_pivot(x, y, piv); th_eq = equilibrium_angle(t, th_img, P["eq_tmin"]); th = th_img - th_eq
    Tm, T, A = cycle_data(t, th_img, th_eq, P["amp_mode"]); kc = kappa_from_cycles(T, A)
    ok = np.isfinite(th); arcs = []
    for t0 in np.arange(t[0], t[-1] - P["window"] + 1e-9, P["window"]):
        m = ok & (t >= t0) & (t < t0 + P["window"])
        if m.sum() > 0.6 * P["window"] * tr["fps"]:
            arcs.append(Arc(t[m], th[m]))
    ft = fit_pendulum(arcs, "sin", kappa0=kc["kappa"], gamma0=0.02)
    res = {"video": a.video, "preset": a.preset, "fps": tr["fps"], "n_frames": int(len(t)), "detected_frac": float(np.isfinite(x).mean()),
           "pivot_px": piv.tolist(), "pivot_boot_sd_px": sp["boot_sd"].tolist(), "string_rms_px": sp["rms_dist"], "string_n_lines": sp["n_lines"],
           "string_angle_slope": sp["angle_slope"], "string_angle_rms_deg": sp["angle_rms_deg"], "L_px": L_px, "L_sd_px": L_sd,
           "theta_eq_deg": float(np.rad2deg(th_eq)), "cycles": kc, "traj": {"kappa": ft["kappa"], "gamma": ft["gamma"], "rms_deg": float(np.rad2deg(ft["rms"])), "n_windows": len(arcs)},
           "amp_deg_range": [float(np.rad2deg(A.min())), float(np.rad2deg(A.max()))],
           "gamma_envelope": float(-2 * np.polyfit(Tm, np.log(A), 1)[0])}
    if len(arcs) >= 6:
        ks, am = per_arc_kappa(arcs, "sin", ft["gamma"], kappa0=ft["kappa"]); kl, _ = per_arc_kappa(arcs, "linear", ft["gamma"], kappa0=ft["kappa"])
        res["window_slope"] = {"sin": kappa_amplitude_slope(ks, am), "linear": kappa_amplitude_slope(kl, am)}
    # 标定参照 → g
    scales = {}
    if a.preset == "01":
        s, long_px = scale_rectangle(a.video); scales["白色长方形（长边 15 cm，贴在门上）"] = s; res["rect_long_px"] = long_px
    else:
        s, rms = scale_tape(a.video); scales["卷尺红框（10 cm 间隔）"] = s; res["tape_rms_px"] = rms
    d, dsd = ball_diameter_px(a.video, tr, P["ball"]["kind"]); scales[P["ball"]["label"]] = d / P["ball"]["cm"]; res["ball_d_px"] = [d, dsd]
    kappa = kc["kappa"]; rb = P["ball"]; beta = 1.2 * (4 / 3 * np.pi * (rb["r_cm"] / 100) ** 3) / (rb["mass_g"] / 1000)
    res["g_table"] = []
    for name, s in scales.items():
        l_cm = L_px / s; g0 = kappa * l_cm / 100
        corr = 1 + 1.5 * beta + (2 / 3) * (rb["r_cm"] / l_cm) ** 2          # 浮力+附加质量+球壳转动惯量（质量为假定值）
        res["g_table"].append({"scale_ref": name, "px_per_cm": float(s), "l_cm": float(l_cm), "g_point_mass": float(g0), "err_pct": float((g0 / G_REF - 1) * 100),
                               "g_with_corrections": float(g0 * corr), "err_corr_pct": float((g0 * corr / G_REF - 1) * 100)})
    res["l_implied_cm_from_g980"] = float(G_REF / kappa * 100)
    (out / f"real_pendulum_{a.preset}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(f"κ(周期法)={kc['kappa']:.4f}±{kc['kappa_sd']:.4f}  κ(轨迹)={ft['kappa']:.4f}  γ(轨迹)={ft['gamma']:.4f} γ(包络)={res['gamma_envelope']:.4f}  L={L_px:.1f}px  θ_eq={res['theta_eq_deg']:+.3f}°")
    print(f"线: 支点({piv[0]:.1f},{piv[1]:.1f}) bootSD{np.round(sp['boot_sd'],2)} 角度斜率{sp['angle_slope']:.4f} RMS{sp['angle_rms_deg']:.3f}°;  周期残差 非线性{kc['rms_nonlinear_ms']:.2f}ms 线性{kc['rms_linear_ms']:.2f}ms")
    for r in res["g_table"]:
        print(f"  标定[{r['scale_ref']}] {r['px_per_cm']:.3f}px/cm → l={r['l_cm']:.2f}cm  g={r['g_point_mass']:.3f} ({r['err_pct']:+.1f}%)  含物理修正 {r['g_with_corrections']:.3f} ({r['err_corr_pct']:+.1f}%)")
    print(f"  若 g={G_REF}，隐含有效摆长 l={res['l_implied_cm_from_g980']:.2f} cm（可用直尺量 悬挂点→球心 来检验）")


if __name__ == "__main__":
    main()
