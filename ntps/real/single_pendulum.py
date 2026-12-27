"""M8：真实单摆视频——球追踪（颜色分割）、标定、支点估计。

适用：固定机位、球与背景颜色差别大、摆面平行于画面。每个视频提供一个 mask 函数（BGR→HSV→二值）。
"""
from __future__ import annotations

import numpy as np


def track_ball(path: str, mask_fn, roi=None, open_diam: int = 15, t_start: float = 0.0, t_end: float | None = None,
               stride: int = 1, max_jump: float = 400.0, area_range=(0.0, 1e12), min_fill: float = 0.0):
    """逐帧提取球。返回 dict：t, x, y, area（像素，未检测为 NaN）、fps。
    roi=(x0,x1,y0,y1) 限定搜索区域；连通域取面积最大且（有上一帧时）离上一帧位置不超过 max_jump 者。"""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_diam, open_diam))
    out = []
    prev = None
    i0 = int(t_start * fps); i1 = n if t_end is None else min(n, int(t_end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    for i in range(i0, i1):
        ok, im = cap.read()
        if not ok:
            break
        if (i - i0) % stride:
            continue
        m = mask_fn(im).astype(np.uint8)
        if roi is not None:
            mm = np.zeros_like(m); x0, x1, y0, y1 = roi; mm[y0:y1, x0:x1] = m[y0:y1, x0:x1]; m = mm
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K)
        num, lab, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for j in range(1, num):
            a = st[j][4]
            if not (area_range[0] <= a <= area_range[1]):
                continue
            if min_fill > 0 and a / max(st[j][2] * st[j][3], 1) < min_fill:          # 圆的面积/外接框 ≈ 0.785
                continue
            if prev is not None and np.hypot(cen[j][0] - prev[0], cen[j][1] - prev[1]) > max_jump:
                continue
            if best is None or a > best[2]:
                best = (cen[j][0], cen[j][1], a)
        if best is not None:
            prev = (best[0], best[1])
        out.append((i / fps,) + (best if best else (np.nan, np.nan, np.nan)))
    a = np.array(out)
    return {"t": a[:, 0], "x": a[:, 1], "y": a[:, 2], "area": a[:, 3], "fps": fps}


def mask_tennis(im):
    """黄绿色网球 on 深红色门。"""
    import cv2
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] > 25) & (hsv[..., 0] < 50) & (hsv[..., 1] > 60) & (hsv[..., 2] > 90)


def mask_nonred_ball(im, red_margin: int = 45, vmin: int = 100):
    """浅色球 on 红布：红色通道不显著高于绿/蓝（对曝光变化比“饱和度+亮度”阈值稳）。"""
    b, g, r = im[..., 0].astype(np.int16), im[..., 1].astype(np.int16), im[..., 2].astype(np.int16)
    return ((r - np.maximum(g, b)) < red_margin) & (np.maximum(np.maximum(r, g), b) > vmin)


def mask_nonred_ball(im, max_redness: int = 40, min_v: int = 110):
    """乳白色球 on 红布：判据是“不红”（R − max(G,B) 很小）且不太暗——对曝光变化比“低饱和高亮度”稳健；
    粉红色的反光（R 明显大于 G、B）被排除。"""
    b, g, r = (im[..., k].astype(np.int16) for k in range(3))
    return ((r - np.maximum(g, b)) < max_redness) & (np.maximum(np.maximum(r, g), b) > min_v)


def mask_white_ball(im):
    """白/乳白色球 on 红布（低饱和度、高亮度）。"""
    import cv2
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] < 70) & (hsv[..., 2] > 165)


# ====================================================================== 分析
def circle_pivot(x: np.ndarray, y: np.ndarray, n_iter: int = 4):
    """球心轨迹的圆拟合 → (支点 (cx,cy), 摆长 L, 残差RMS, 内点掩码)。带 3×MAD 离群点剔除。"""
    from ntps.perception.kinematics import fit_circle
    pts = np.stack([x, y], 1); ok = np.isfinite(pts).all(1)
    keep = ok.copy()
    for _ in range(n_iter):
        c, r = fit_circle(pts[keep])
        res = np.abs(np.linalg.norm(pts - c, axis=1) - r)
        mad = 1.4826 * np.median(res[keep]) + 1e-9
        new = ok & (res < max(3 * mad, 1.0))
        if (new == keep).all():
            break
        keep = new
    c, r = fit_circle(pts[keep])
    res = np.linalg.norm(pts[keep] - c, axis=1) - r
    return c, float(r), float(np.sqrt(np.mean(res ** 2))), keep


def angles_from_pivot(x, y, pivot):
    """θ：自正下方起算，向右为正（像素 y 向下）。"""
    return np.arctan2(x - pivot[0], y - pivot[1])


def cycle_periods(t: np.ndarray, th: np.ndarray):
    """相邻“由负到正”过零点的间隔（线性插值亚帧精度）= 每个周期；同时返回每个周期内的振幅 max|θ|。"""
    ok = np.isfinite(th)
    t, th = t[ok], th[ok]
    idx = np.where((th[:-1] < 0) & (th[1:] >= 0))[0]
    dt0 = np.median(np.diff(t))
    idx = idx[(t[idx + 1] - t[idx]) < 1.5 * dt0]                  # 过零点所在的相邻样本必须连续（跨缺失段的插值不可靠）
    tz = t[idx] - th[idx] * (t[idx + 1] - t[idx]) / (th[idx + 1] - th[idx])
    T, A, Tm = [], [], []
    for a, b, ia, ib in zip(tz[:-1], tz[1:], idx[:-1], idx[1:]):
        if (b - a) > 2.5 * np.median(np.diff(tz)) or (b - a) < 0.4 * np.median(np.diff(tz)):
            continue                                            # 跳过含缺失的周期
        seg = th[ia:ib + 1]
        T.append(b - a); A.append(0.5 * (seg.max() - seg.min()) / 1.0); Tm.append(0.5 * (a + b))
    return np.array(Tm), np.array(T), np.array(A)


def string_pivot(path: str, track: dict, approx_pivot, y_cut_top: float = 130.0, ball_clear: float = 70.0,
                 x_max: float | None = None, band: int = 12, ridge_thr: float = 35.0, n_lines: int = 200,
                 min_dx: float = 150.0, seed: int = 0, channel: int = 1):
    """由**线本身**求支点：对若干摆角较大的帧，检测细线（小尺度亮 − 大尺度亮 的脊检测，取一个颜色通道）、
    稳健直线拟合，再对所有直线做最小二乘求交点。返回 dict：piv, piv_sd(bootstrap), line_rms, n_lines, angles(帧索引, 线角度)。
    比对球心轨迹做圆拟合可靠得多（轨迹只覆盖小弧时，圆拟合在“摆长—支点位置”之间退化）。"""
    import cv2
    x, y = track["x"], track["y"]
    cap = cv2.VideoCapture(path); rng = np.random.default_rng(seed)
    cand = np.where(np.isfinite(x))[0]; cand = cand[np.abs(x[cand] - approx_pivot[0]) > min_dx]
    lines = []
    for i in rng.choice(cand, min(n_lines, len(cand)), replace=False):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = cap.read()
        if not ok:
            continue
        g = im[..., channel].astype(np.float32)
        ridge = cv2.GaussianBlur(g, (0, 0), 1.2) - cv2.GaussianBlur(g, (0, 0), 9)
        m = (ridge > ridge_thr).astype(np.uint8)
        m[: int(y_cut_top)] = 0; m[int(y[i] - ball_clear):] = 0
        if x_max is not None:
            m[:, int(x_max):] = 0
        bnd = np.zeros_like(m)
        for a, b_ in zip(np.linspace(approx_pivot[0], x[i], 250), np.linspace(approx_pivot[1], y[i], 250)):
            cv2.circle(bnd, (int(a), int(b_)), band, 1, -1)
        pts = np.column_stack(np.where((m * bnd) > 0)[::-1]).astype(np.float32)
        if len(pts) < 100:
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((i, vx, vy, x0, y0))
    Ls = np.array(lines)

    def intersect(L_):
        A = np.zeros((2, 2)); b = np.zeros(2)
        for _, vx, vy, x0, y0 in L_:
            P = np.eye(2) - np.outer([vx, vy], [vx, vy]); A += P; b += P @ np.array([x0, y0])
        return np.linalg.solve(A, b)

    piv = intersect(Ls)
    dist = np.array([abs((piv[0] - x0) * vy - (piv[1] - y0) * vx) for _, vx, vy, x0, y0 in Ls])
    bs = np.array([intersect(Ls[rng.integers(0, len(Ls), len(Ls))]) for _ in range(300)])
    ang = np.arctan2(Ls[:, 1], Ls[:, 2]); ang = np.where(ang > np.pi / 2, ang - np.pi, np.where(ang < -np.pi / 2, ang + np.pi, ang))
    return {"piv": piv, "piv_sd": bs.std(0), "line_rms": float(np.sqrt(np.mean(dist ** 2))), "n_lines": len(Ls),
            "frames": Ls[:, 0].astype(int), "line_angles": ang}


# ====================================================================== 线几何、周期法、轨迹拟合
def string_lines_pivot(path: str, track: dict, line_mask_fn, approx_top, min_dx: float = 120.0, n_lines: int = 160,
                       y_top: int = 130, tail: int = 70, band_r: int = 20, x_max: int | None = None, seed: int = 0):
    """直接检测线：在球明显偏离竖直的帧里，对“球与支点概略位置之间的带状区域”内的线像素做稳健直线拟合，
    再对所有直线做最小二乘求交点 = 支点。返回 dict：pivot、boot_sd、rms_dist（各线到交点距离）、
    angle_slope / angle_rms_deg（线角度对球心角度：斜率应为 1）。比球心轨迹的圆拟合稳健得多（小弧上圆拟合退化）。"""
    import cv2
    x, y = track["x"], track["y"]
    ok = np.isfinite(x); x_rest = np.nanmedian(x[ok])
    cand = np.where(ok & (np.abs(x - x_rest) > min_dx))[0]
    rng = np.random.default_rng(seed)
    cap = cv2.VideoCapture(path); lines = []
    for i in rng.choice(cand, min(n_lines, len(cand)), replace=False):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); okk, im = cap.read()
        m = line_mask_fn(im).astype(np.uint8)
        yb, xb = y[i], x[i]
        m[:y_top] = 0; m[int(yb - tail):] = 0
        if x_max is not None:
            m[:, x_max:] = 0
        band = np.zeros_like(m)
        for a, b_ in zip(np.linspace(approx_top[0], xb, 200), np.linspace(approx_top[1], yb, 200)):
            cv2.circle(band, (int(a), int(b_)), band_r, 1, -1)
        pts = np.column_stack(np.where((m * band) > 0)[::-1]).astype(np.float32)
        if len(pts) < 80:
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((i, vx, vy, x0, y0))
    Ls = np.array(lines)

    def inter(L):
        A = np.zeros((2, 2)); b = np.zeros(2)
        for _, vx, vy, x0, y0 in L:
            P = np.eye(2) - np.outer([vx, vy], [vx, vy]); A += P; b += P @ np.array([x0, y0])
        return np.linalg.solve(A, b)

    piv = inter(Ls)
    dist = np.array([abs((piv[0] - x0) * vy - (piv[1] - y0) * vx) for _, vx, vy, x0, y0 in Ls])
    keep = dist < 3 * 1.4826 * np.median(dist) + 0.5
    Ls = Ls[keep]; piv = inter(Ls)
    dist = np.array([abs((piv[0] - x0) * vy - (piv[1] - y0) * vx) for _, vx, vy, x0, y0 in Ls])
    bs = np.array([inter(Ls[rng.integers(0, len(Ls), len(Ls))]) for _ in range(400)])
    idx = Ls[:, 0].astype(int)
    thl = np.arctan2(Ls[:, 1], Ls[:, 2]); thl = np.where(thl > np.pi / 2, thl - np.pi, np.where(thl < -np.pi / 2, thl + np.pi, thl))
    thb = np.arctan2(x[idx] - piv[0], y[idx] - piv[1])
    return {"pivot": piv, "boot_sd": bs.std(axis=0), "rms_dist": float(np.sqrt(np.mean(dist ** 2))), "n_lines": int(len(Ls)),
            "angle_slope": float(np.polyfit(thb, thl, 1)[0]), "angle_rms_deg": float(np.rad2deg(np.sqrt(np.mean((thl - thb) ** 2))))}


def equilibrium_angle(t, th, t_min: float = 0.0):
    """平衡角 = 整周期内 θ 的时间平均（保守系统关于平衡位置对称）。t_min 可跳过摆端被遮挡的早期。"""
    ok = np.isfinite(th) & (t >= t_min)
    med = np.nanmedian(th[ok])
    idx = np.where(ok[:-1] & ok[1:] & (th[:-1] < med) & (th[1:] >= med))[0]
    tz = t[idx]
    m = ok & (t >= tz[0]) & (t < tz[-1])
    return float(np.nanmean(th[m]))


def cycle_data(t, th, th_eq: float, amp_mode: str = "both"):
    """相邻“负→正”过零点（相对 θ_eq）→ 周期与振幅。amp_mode: 'both' 用 (max−min)/2；'left' 只用左端极值（右端被遮挡时）。"""
    ok = np.isfinite(th); okx = np.where(ok)[0]; tt, hh = t[okx], th[okx] - th_eq
    dt_nom = np.median(np.diff(tt))
    zc = np.where((hh[:-1] < 0) & (hh[1:] >= 0) & (np.diff(tt) < 3 * dt_nom))[0]
    tzc = tt[zc] - hh[zc] * (tt[zc + 1] - tt[zc]) / (hh[zc + 1] - hh[zc])
    med = np.median(np.diff(tzc))
    Tm, T, A = [], [], []
    for a, b, ia, ib in zip(tzc[:-1], tzc[1:], zc[:-1], zc[1:]):
        seg, segt = hh[ia:ib + 1], tt[ia:ib + 1]
        if not (0.8 * med < b - a < 1.25 * med) or len(seg) < 0.8 * (b - a) / dt_nom:
            continue
        if amp_mode == "both":
            amp = 0.5 * (seg.max() - seg.min())
        else:
            k = int(np.argmin(seg)); lo, hi = max(k - 4, 0), min(k + 5, len(seg))
            c = np.polyfit(segt[lo:hi] - segt[k], seg[lo:hi], 2); amp = abs(np.polyval(c, -c[1] / (2 * c[0])))
        Tm.append(0.5 * (a + b)); T.append(b - a); A.append(amp)
    return np.array(Tm), np.array(T), np.array(A)


def kappa_from_cycles(T, A):
    """非线性周期公式 T = 4K(sin²(A/2))/√κ 与线性（T 与振幅无关）的对比。返回 dict。"""
    from scipy.optimize import least_squares
    from ntps.symbolic.pendulum_fit import period_from_amplitude
    k0 = (2 * np.pi / np.median(T)) ** 2
    r = least_squares(lambda p: period_from_amplitude(p[0], A) - T, [k0])
    sd = float(np.sqrt(np.sum(r.fun ** 2) / (len(T) - 1) / np.sum(r.jac ** 2)))
    rl = least_squares(lambda p: 2 * np.pi / np.sqrt(p[0]) - T, [k0])
    return {"kappa": float(r.x[0]), "kappa_sd": sd, "rms_nonlinear_ms": float(np.sqrt(np.mean(r.fun ** 2)) * 1e3),
            "kappa_linear": float(rl.x[0]), "rms_linear_ms": float(np.sqrt(np.mean(rl.fun ** 2)) * 1e3), "n_cycles": int(len(T))}
