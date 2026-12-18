import numpy as np

from ntps.core.free_energy import free_energy_series, refine_onset
from ntps.envs import DiscCollisionConfig, DiscCollisionEnv
from ntps.eval.events import boundaries_from_cuts, match_frames, topk_peaks
from ntps.eval.metrics import tracking_error_px
from ntps.eval.stats import auc_ci, bootstrap_ci, paired_diff_ci
from ntps.perception import ColorChannelSegmenter, extract_trajectories

WALLS = DiscCollisionConfig(walls=True, arena_half_width=3.0, duration=4.5)


def test_default_mode_unchanged_by_walls_feature():
    ep = DiscCollisionEnv().rollout(0, render=False)
    assert int(round(ep.truth["collision_times"][0] / ep.dt)) == 104      # M3 报告所用的基准回合
    assert list(ep.truth["event_kinds"]) == [0]


def test_walls_mode_physics():
    env = DiscCollisionEnv(WALLS)
    for seed in range(8):
        ep = env.rollout(seed, render=False)
        m, v, pos = ep.truth["mass"], ep.truth["vel"], ep.truth["pos"]
        E = 0.5 * (m[None, :] * (v ** 2).sum(-1)).sum(1)
        assert np.ptp(E) < 1e-8                                   # 弹性：动能守恒
        assert np.abs(pos).max() <= 3.0 - WALLS.radius + 1e-9      # 不穿墙
        t, k = ep.truth["event_times"], ep.truth["event_kinds"]
        assert len(t) >= WALLS.min_events and (k == 0).any()       # 至少一次盘-盘碰撞
        assert np.all(np.diff(t) >= WALLS.min_event_gap - 1e-9)    # 事件可分辨
        P = (m[None, :, None] * v).sum(1)
        assert np.ptp(P, axis=0).max() > 1e-3 if (k == 1).any() else True   # 撞墙使动量不守恒


def test_walls_mode_deterministic():
    a = DiscCollisionEnv(WALLS).rollout(3, render=False)
    b = DiscCollisionEnv(WALLS).rollout(3, render=False)
    assert np.array_equal(a.truth["pos"], b.truth["pos"])


def test_perception_with_large_discs_small_arena():
    """回归：圆盘面积占比 >1% 时，旧的 99 分位噪声估计会把目标全部滤掉。"""
    for noise in (0.0, 0.03):
        cfg = DiscCollisionConfig(walls=True, arena_half_width=3.0, duration=4.5, noise_std=noise)
        ep = DiscCollisionEnv(cfg).rollout(1)
        tr = extract_trajectories(ep.frames, ep.dt, ColorChannelSegmenter())
        assert tr.pos.shape[1] == 2
        assert tracking_error_px(ep, tr)["rmse_px"] < 0.1


def test_match_frames_and_topk():
    tp, offs = match_frames([10, 50, 90], [11, 52, 200], tol=3)
    assert tp == 2 and sorted(offs) == [1, 2]
    s = np.zeros(100); s[[20, 50, 80]] = [3.0, 5.0, 4.0]; s[:5] = 99; s[-5:] = 99   # 端点伪峰被裁掉
    assert topk_peaks(s, 2, trim=10) == [50, 80]


def test_boundaries_from_cuts_merges_and_ignores_long_range_edges():
    cut = np.array([[100, 101, 3.0], [101, 103, 2.0], [40, 41, 3.0], [10, 200, 2.5]])
    b = boundaries_from_cuts(cut)
    assert len(b) == 2 and abs(b[0] - 40) < 1e-9 and abs(b[1] - 100.5) < 1


def test_refine_onset_moves_peak_back_to_first_surprise():
    t = np.arange(120) / 60.0
    x = np.where(t < 1.0, 30 * t, 30 - 25 * (t - 1.0))[:, None, None] * np.ones((1, 1, 2))
    F = free_energy_series(x + 1e-3 * np.random.default_rng(0).normal(size=x.shape))
    pk = int(np.argmax(F[20:]) + 20)
    on = refine_onset(F, pk)
    assert on <= pk and abs(on - 60) <= 3


def test_bootstrap_ci_properties():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 0.5, size=200)
    m, lo, hi = bootstrap_ci(v)
    assert lo < m < hi and lo < 1.0 < hi
    _, lo, hi = paired_diff_ci(v + 0.3, v)                      # 恒定正差 → 区间不含 0
    assert lo > 0.25
    a, lo, hi = auc_ci(rng.normal(2, 1, 100), rng.normal(0, 1, 100))
    assert 0.85 < a < 1.0 and lo < a < hi
