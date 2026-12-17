import numpy as np
from ntps.envs import DiscCollisionConfig, DiscCollisionEnv, PendulumEnv
from ntps.envs.render import Camera, add_disc, new_canvas, to_uint8, ENTITY_COLORS
from ntps.eval.metrics import tracking_error_px
from ntps.perception import (ColorChannelSegmenter, ConnectedComponentsSegmenter,
                             Tracker, extract_trajectories)


def test_subpixel_centroid_accuracy():
    cam = Camera.fit(128, -1, 1, -1, 1)
    rng = np.random.default_rng(0)
    seg = ColorChannelSegmenter()
    errs = []
    for _ in range(50):
        c = rng.uniform(30, 98, size=2)
        cv = new_canvas(cam)
        add_disc(cv, c, 6.0, ENTITY_COLORS[1])
        b = seg.segment(to_uint8(cv))[0]
        errs.append(np.linalg.norm(b.centroid - c))
    assert max(errs) < 0.03


def test_tracking_error_clean():
    seg = ColorChannelSegmenter()
    for env in (DiscCollisionEnv(), PendulumEnv()):
        ep = env.rollout(3)
        m = tracking_error_px(ep, extract_trajectories(ep.frames, ep.dt, seg))
        assert m["rmse_px"] < 0.05 and m["missing_frac"] == 0.0


def test_tracking_error_noisy():
    ep = DiscCollisionEnv(DiscCollisionConfig(noise_std=0.005)).rollout(4)
    m = tracking_error_px(ep, extract_trajectories(ep.frames, ep.dt, ColorChannelSegmenter()))
    assert m["rmse_px"] < 0.2


def test_label_free_pipeline_on_separated_discs():
    """无标签通路：连通域 + 匈牙利。碰撞前（圆盘分离）的帧应能稳定跟踪。"""
    ep = DiscCollisionEnv().rollout(6)
    k_hit = int(ep.truth["collision_times"][0] / ep.dt) - 5   # 留出间隙，避免抗锯齿边缘粘连
    tr = extract_trajectories(ep.frames[:k_hit], ep.dt, ConnectedComponentsSegmenter(), Tracker())
    truth = ep.camera.world_to_px(ep.truth["pos"][:k_hit])
    # 轨迹 id 顺序可能与真值互换：取两种配对的较小误差
    e1 = np.linalg.norm(tr.pos - truth, axis=-1).max()
    e2 = np.linalg.norm(tr.pos[:, ::-1] - truth, axis=-1).max()
    assert min(e1, e2) < 0.1 and tr.pos.shape[1] == 2


def test_tracking_robust_to_heavy_noise():
    """噪声自适应阈值：σ=0.03 时不应出现虚假轨迹，误差 < 0.1 px。"""
    ep = DiscCollisionEnv(DiscCollisionConfig(noise_std=0.03)).rollout(4)
    tr = extract_trajectories(ep.frames, ep.dt, ColorChannelSegmenter())
    assert tr.pos.shape[1] == 2
    assert tracking_error_px(ep, tr)["rmse_px"] < 0.1
