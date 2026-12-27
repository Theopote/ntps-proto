"""端到端验证（有真值）：合成一段单摆视频（黄绿球、白线、深红背景），跑完整管线，检验能否恢复 κ 与 g。"""
import cv2
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from ntps.real.single_pendulum import (angles_from_pivot, cycle_data, equilibrium_angle, kappa_from_cycles,
                                       mask_tennis, string_lines_pivot, track_ball)

G_TRUE, L_CM, SCALE, GAMMA = 9.80, 60.0, 6.0, 0.025            # 世界：g、摆长(cm)、像素/厘米
KAPPA_TRUE = G_TRUE / (L_CM / 100.0)


def _make_video(path, amp_deg=24.0, secs=22.0, fps=30.0, size=(480, 640)):
    W, H = size
    piv = np.array([W / 2 + 3.0, 22.0]); L_px = L_CM * SCALE; r_px = int(3.35 * SCALE)
    t = np.arange(int(secs * fps)) / fps
    sol = solve_ivp(lambda _t, y: [y[1], -KAPPA_TRUE * np.sin(y[0]) - GAMMA * y[1]], (0, t[-1]),
                    [np.deg2rad(amp_deg), 0.0], t_eval=t, rtol=1e-11, atol=1e-12)
    th = sol.y[0]
    ball_bgr = cv2.cvtColor(np.uint8([[[33, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k in range(len(t)):
        im = np.full((H, W, 3), (35, 35, 120), np.uint8)
        bx, by = piv[0] + L_px * np.sin(th[k]), piv[1] + L_px * np.cos(th[k])
        cv2.line(im, (int(round(piv[0])), int(round(piv[1]))), (int(round(bx)), int(round(by))), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(im, (int(round(bx)), int(round(by))), r_px, ball_bgr, -1, cv2.LINE_AA)
        vw.write(cv2.GaussianBlur(im, (3, 3), 0))
    vw.release()
    return piv, L_px


@pytest.mark.skipif(not hasattr(cv2, "VideoWriter"), reason="需要 OpenCV")
def test_pipeline_recovers_kappa_and_g_from_a_synthetic_video(tmp_path):
    path = tmp_path / "synthetic.mp4"
    piv_true, L_px = _make_video(path)
    tr = track_ball(str(path), mask_tennis, open_diam=15)
    assert np.isfinite(tr["x"]).mean() > 0.99
    def line_mask(im):
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        return (hsv[..., 1] < 110) & (hsv[..., 2] > 150)
    sp = string_lines_pivot(str(path), tr, line_mask, approx_top=(240, 0), min_dx=60, n_lines=60, y_top=45, tail=40, band_r=10)
    assert np.linalg.norm(sp["pivot"] - piv_true) < 2.0                   # 线交点恢复支点（像素）
    assert abs(sp["angle_slope"] - 1.0) < 0.01
    th = angles_from_pivot(tr["x"], tr["y"], sp["pivot"])
    L_est = float(np.nanmean(np.hypot(tr["x"] - sp["pivot"][0], tr["y"] - sp["pivot"][1])))
    assert abs(L_est - L_px) / L_px < 0.005
    Tm, T, A = cycle_data(tr["t"], th, equilibrium_angle(tr["t"], th))
    kc = kappa_from_cycles(T, A)
    assert abs(kc["kappa"] - KAPPA_TRUE) / KAPPA_TRUE < 0.005             # κ 误差 < 0.5%
    assert kc["rms_nonlinear_ms"] < kc["rms_linear_ms"]                     # 非线性周期公式优于线性
    g_est = kc["kappa"] * (L_est / SCALE) / 100.0                          # 标定已知 → g
    assert abs(g_est - G_TRUE) / G_TRUE < 0.01                             # 理想条件下 g 误差 < 1%
