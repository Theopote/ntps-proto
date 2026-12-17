import numpy as np

from ntps.baselines.event_baselines import accel_score
from ntps.core import GraphManifold, free_energy_series
from ntps.core import curvature as cv
from ntps.core.graph import components, cycle_rank
from ntps.envs import DiscCollisionEnv
from ntps.eval.events import auc, peak_stat, top1_hit
from ntps.types import Trajectories


def _graph(edges, n):
    L = np.zeros((n, n))
    for a, b in edges:
        L[a, b] = L[b, a] = 1.0
    return L


def _kappa(L):
    ei, ej, k = cv.ollivier_ricci(L)
    return {(int(a), int(b)): float(x) for a, b, x in zip(ei, ej, k)}


def test_curvature_signs_on_known_graphs():
    # 路径图内部边：lazy Ollivier 曲率 = 0
    path = _graph([(i, i + 1) for i in range(8)], 9)
    assert abs(_kappa(path)[(3, 4)]) < 1e-9
    # 完全图：正曲率
    K = _graph([(i, j) for i in range(6) for j in range(i + 1, 6)], 6)
    assert min(_kappa(K).values()) > 0.2
    # 两个团 + 一座桥：桥边曲率为负，团内边为正
    e = [(i, j) for i in range(5) for j in range(i + 1, 5)] + \
        [(i, j) for i in range(5, 10) for j in range(i + 1, 10)] + [(4, 5)]
    k = _kappa(_graph(e, 10))
    assert k[(4, 5)] < -0.3 and k[(0, 1)] > 0.1


def _two_cliques():
    e = [(i, j) for i in range(5) for j in range(i + 1, 5)] + \
        [(i, j) for i in range(5, 10) for j in range(i + 1, 10)] + [(4, 5)]
    return _graph(e, 10)


def test_ricci_flow_makes_bridge_longest_and_gap_rule_cuts_only_it():
    W, hist = cv.ricci_flow(_two_cliques(), n_iter=6)
    assert hist[-1][0] > hist[0][0]                        # 最负曲率被整平
    ei, ej = cv.edge_list(W)
    k = int(np.argmax(W[ei, ej]))
    assert (int(ei[k]), int(ej[k])) == (4, 5)
    _, cut, n, _ = cv.cut_by_gap(W)
    assert n == 2 and len(cut) == 1


def test_median_rule_overcuts_after_convergence_known_limitation():
    """回归测试：记录“中位数×倍数”规则在流收敛后会把桥端点孤立（>2 个分量）。"""
    W, _ = cv.ricci_flow(_two_cliques(), n_iter=6)
    _, _, n, _ = cv.cut_long_edges(W, factor=3.0)
    assert n > 2


def test_graph_invariants():
    cyc = _graph([(i, (i + 1) % 8) for i in range(8)], 8)
    assert components(cyc)[0] == 1 and cycle_rank(cyc) == 1


def test_free_energy_flags_velocity_jump_not_smooth_motion():
    t = np.arange(200) / 60.0
    x = np.where(t < 1.5, 30 * t, 45 - 20 * (t - 1.5))[:, None, None] * np.ones((1, 1, 2))
    F = free_energy_series(x + 1e-3 * np.random.default_rng(0).normal(size=x.shape))
    assert abs(int(np.argmax(F)) - 90) <= 3
    smooth = (50 * np.sin(2 * t))[:, None, None] * np.ones((1, 1, 2))
    Fs = free_energy_series(smooth + 1e-3 * np.random.default_rng(1).normal(size=smooth.shape))
    assert peak_stat(F[10:-10]) > 5 * peak_stat(Fs[10:-10])


def _truth_traj(seed):
    ep = DiscCollisionEnv().rollout(seed, render=False)
    pos = ep.camera.world_to_px(ep.truth["pos"])
    kc = int(round(ep.truth["collision_times"][0] / ep.dt))
    return Trajectories(ep.t, pos, np.ones(pos.shape[:2]), [0, 1]), kc


def test_manifold_curvature_localises_collision_and_surgery_splits():
    tr, kc = _truth_traj(0)
    g = GraphManifold.from_trajectories(tr, k=4, temporal_edges=True)
    s = g.node_scores()["ricci_mean"].copy()
    s[:10] = s[-10:] = -np.inf
    assert top1_hit(s, kc, 3)[0]
    fe = g.local_free_energy()
    assert abs(max(fe, key=fe.get) - kc) <= 3
    g.L, _ = cv.ricci_flow(g.L, n_iter=6)
    g.cut_rule = "gap"
    ev = g.surgery()
    reg = g.regimes(0.1)
    assert len(reg) == 2 and len(ev) >= 1
    assert abs(0.5 * (reg[0][1] + reg[1][0]) - kc) <= 2


def test_event_metrics():
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert top1_hit(np.array([0, 1, 5, 1, 0.0]), 3, 1)[0]
    pos = np.zeros((20, 1, 2)); pos[10:, 0, 0] = np.arange(10) ** 2
    assert int(np.argmax(accel_score(pos))) in (9, 10, 11)
