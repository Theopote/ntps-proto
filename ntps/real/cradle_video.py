"""M7：真实视频（牛顿摆）——提取摆出的球的轨迹并整理成自由摆弧。

适用：固定机位、深色背景、球为暗色；球在**画面平面内**摆动。方法（只用相对静止参考帧的“变亮”差分，
忽略被球离开的位置变暗）：
1. 参考帧 = 开头静止段（球都在静止位置、手未入画）的中位数；
2. 每帧：高斯模糊 → (当前 − 参考) > thr → 形态学开运算（去掉细线）→ 连通域；
3. 球形斑块筛选：面积/长宽比合理、不在静止槽位附近的小斑块；取离球堆中心最远者。
这只在球**离开球堆**时可靠；球在球堆附近/碰撞时不可见，所以得到的是每次摆出的**外侧部分弧**。
"""
from __future__ import annotations

import numpy as np

from ntps.symbolic.pendulum_fit import Arc


def track_swinging_ball(path: str, ref_window=(2.0, 3.5), t_start: float = 5.4, thr: float = 22.0,
                        slots_x=(525, 595, 661, 728, 795), y_slot: float = 514.0, x_center: float = 660.0):
    """返回 (fps, track[N,4])：列 = t, x, y, area；未检测到为 NaN。参数中的槽位坐标是针对该视频（1366×720）的标定。"""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref = []
    for t in np.linspace(ref_window[0], ref_window[1], 10):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); _, im = cap.read()
        ref.append(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0))
    ref = np.median(np.stack(ref), axis=0).astype(np.float32)
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    slots = np.asarray(slots_x, float)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = []
    for i in range(n):
        ok, im = cap.read()
        if not ok:
            break
        t = i / fps
        if t < t_start:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        m = cv2.morphologyEx(((g - ref) > thr).astype(np.uint8), cv2.MORPH_OPEN, K)
        num, _, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for j in range(1, num):
            x, y = cen[j]; a = st[j][4]; w, h = st[j][2], st[j][3]
            if not (500 <= a <= 3200 and 0.55 < w / max(h, 1) < 2.2) or y < 200 or y > 640:
                continue
            if np.min(np.abs(slots - x)) < 28 and abs(y - y_slot) < 28 and a < 1300:
                continue
            d = abs(x - x_center)
            if best is None or d > best[0]:
                best = (d, x, y, a)
        out.append((t,) + ((best[1], best[2], best[3]) if best else (np.nan, np.nan, np.nan)))
    return fps, np.array(out)


def robust_circle(points: np.ndarray, n_iter: int = 4):
    """带离群点剔除的圆拟合（Kåsa + 几何精修，迭代按 3×MAD 剔除）。返回 (圆心, 半径, 内点掩码, 残差RMS)。"""
    from ntps.perception.kinematics import fit_circle
    keep = np.ones(len(points), bool)
    for _ in range(n_iter):
        c, r = fit_circle(points[keep])
        res = np.abs(np.linalg.norm(points - c, axis=1) - r)
        mad = 1.4826 * np.median(res[keep]) + 1e-9
        new = res < max(3 * mad, 1.0)
        if new.sum() == keep.sum() and (new == keep).all():
            break
        keep = new
    c, r = fit_circle(points[keep])
    res = np.linalg.norm(points[keep] - c, axis=1) - r
    return c, float(r), keep, float(np.sqrt(np.mean(res ** 2)))


def build_arcs(track: np.ndarray, x_center: float = 660.0, max_gap: int = 2, trim: int = 2, min_len: int = 12):
    """track → 每侧的圆拟合（支点、摆长）与自由摆弧列表。θ 自最低点起算，向右为正（像素 y 向下）。"""
    info, arcs = {}, []
    ok = np.isfinite(track[:, 1])
    for side, sel in (("left", ok & (track[:, 1] < x_center)), ("right", ok & (track[:, 1] > x_center))):
        pts = track[sel][:, 1:3]
        c, r, keep, rms = robust_circle(pts)
        info[side] = {"pivot_px": c, "length_px": r, "circle_rms_px": rms, "n_points": int(len(pts)), "inlier_frac": float(keep.mean())}
        idx = np.where(sel)[0]
        good = np.zeros(len(track), bool); good[idx[keep]] = True
        # 连续段（容忍短间隙）
        runs, cur = [], []
        for i in range(len(track)):
            if good[i]:
                cur.append(i)
            elif cur and (i - cur[-1]) <= max_gap + 0 and i + 1 < len(track) and good[i + 1:i + 1 + max_gap].any():
                continue
            else:
                if cur:
                    runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            run = run[trim:-trim] if trim else run
            run = [i for i in run if good[i]]
            if len(run) < min_len:
                continue
            tt = track[run, 0]; xx = track[run, 1] - c[0]; yy = track[run, 2] - c[1]
            arcs.append((side, Arc(tt, np.arctan2(xx, yy))))
    return info, arcs


def constrained_pivots(track: np.ndarray, x_center: float = 660.0, x_left: float = 525.0, x_right: float = 795.0,
                       y_rest: float = 514.0):
    """几何约束的支点估计：端点球静止时线垂直 ⇒ 支点 x = 该球静止 x；两球共用摆长 L ⇒ 支点 y = y_rest − L。
    只剩 L 一个未知数（对两侧所有点最小化 (|p − 支点| − L)²，带离群点剔除）。
    比各侧独立的圆拟合稳健得多（后者只看到弧的外侧部分，病态）。返回 (L, {side: 支点}, 各侧残差RMS)。"""
    from scipy.optimize import minimize_scalar
    ok = np.isfinite(track[:, 1])
    sides = {"left": (track[ok & (track[:, 1] < x_center)][:, 1:3], x_left),
             "right": (track[ok & (track[:, 1] > x_center)][:, 1:3], x_right)}

    def resid(L):
        out = []
        for pts, xs in sides.values():
            out.append(np.linalg.norm(pts - np.array([xs, y_rest - L]), axis=1) - L)
        return out

    keep = [np.ones(len(p), bool) for p, _ in sides.values()]
    L = 380.0
    for _ in range(4):
        def cost(L_):
            return sum(float((r[k] ** 2).sum()) for r, k in zip(resid(L_), keep))
        L = minimize_scalar(cost, bounds=(150, 800), method="bounded").x
        for i, r in enumerate(resid(L)):
            mad = 1.4826 * np.median(np.abs(r[keep[i]])) + 1e-9
            keep[i] = np.abs(r) < max(3 * mad, 1.5)
    rms = {name: float(np.sqrt(np.mean(resid(L)[i][keep[i]] ** 2))) for i, name in enumerate(sides)}
    piv = {"left": np.array([x_left, y_rest - L]), "right": np.array([x_right, y_rest - L])}
    return float(L), piv, rms


def build_arcs_with_pivots(track: np.ndarray, pivots: dict, x_center: float = 660.0, max_gap: int = 2, trim: int = 2,
                           min_len: int = 12, min_amp_deg: float = 15.0, min_span_deg: float = 10.0):
    """给定（约束得到的）支点，按侧划分连续段并转成 (侧, Arc)；过滤振幅/跨度过小的伪弧。"""
    ok = np.isfinite(track[:, 1])
    arcs = []
    for side in ("left", "right"):
        sel = ok & ((track[:, 1] < x_center) if side == "left" else (track[:, 1] > x_center))
        idx = np.where(sel)[0]
        runs, cur = [], []
        for i in idx:
            if cur and i - cur[-1] > max_gap + 1:
                runs.append(cur); cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        for run in runs:
            run = run[trim:-trim] if trim else run
            if len(run) < min_len:
                continue
            xx = track[run, 1] - pivots[side][0]; yy = track[run, 2] - pivots[side][1]
            th = np.arctan2(xx, yy)
            if np.rad2deg(np.max(np.abs(th))) < min_amp_deg or np.rad2deg(np.ptp(th)) < min_span_deg:
                continue
            arcs.append((side, Arc(track[run, 0], th)))
    return arcs
