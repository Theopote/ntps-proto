"""M3-c：多事件场景（反射墙 + 多次碰撞）复核 M3 结论，并逐回合落盘以便跨运行聚合。

--mode detect ：局部自由能 / 曲率 / 二阶差分基线的事件定位（取 top-K 峰，K=真实事件数，阈值无关）
--mode surgery：里奇流 + 手术：由被割的时间相邻边推断事件位置，评估精确率/召回率；0 次迭代为对照
控制组：单摆回合（无事件），detect 看回合级判别，surgery 看误报事件数。
聚合与置信区间见 ``ntps.experiments.aggregate``。
"""
from __future__ import annotations

import numpy as np

from ntps.baselines.event_baselines import accel_score
from ntps.core import GraphManifold
from ntps.core import curvature as cv
from ntps.core.free_energy import free_energy_series, refine_onset
from ntps.envs import DiscCollisionConfig, DiscCollisionEnv, PendulumConfig, PendulumEnv
from ntps.experiments.common import base_parser
from ntps.eval.events import (boundaries_from_cuts, frame_auc, match_frames,
                              peak_stat, topk_peaks)
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories

DETECTORS = ["accel", "free_energy", "free_energy_onset", "ricci_mean", "ricci_min"]
RULES = ("factor", "gap")


def detector_scores(traj, k: int, temporal: bool, ricci: bool = True):
    pos = traj.interpolate_missing().pos
    F = free_energy_series(pos)
    out = {"accel": accel_score(pos), "free_energy": F, "free_energy_onset": F}
    if ricci:
        sc = GraphManifold.from_trajectories(traj, k=k, temporal_edges=temporal).node_scores()
        out.update(ricci_mean=sc["ricci_mean"], ricci_min=sc["ricci_min"])
    return out


def main():
    ap = base_parser("M3 多事件")
    ap.add_argument("--mode", choices=["detect", "surgery"], required=True)
    ap.add_argument("--controls", type=int, default=None, help="单摆阴性对照回合数")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-ricci", action="store_true", help="detect 模式跳过曲率（快速，仅基线与自由能）")
    ap.add_argument("--no-temporal", action="store_true", help="消融：去掉时间相邻边")
    ap.add_argument("--trim", type=int, default=10)
    ap.add_argument("--tol", type=int, default=3)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--factor", type=float, default=5.0)
    ap.add_argument("--gap", type=float, default=2.0)
    args = ap.parse_args()
    N = args.episodes or 12
    seed0 = 700 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    res = args.resolution or 256
    nctl = args.controls if args.controls is not None else max(N // 2, 1)
    temporal = not args.no_temporal
    tag = f"m3_multi_{args.mode}" + ("_notemporal" if args.no_temporal else "")
    log = RunLogger(tag, vars(args), args.out)
    seg = ColorChannelSegmenter()
    coll = DiscCollisionEnv(DiscCollisionConfig(walls=True, arena_half_width=3.0, duration=4.5,
                                                resolution=res, noise_std=noise))
    pend = PendulumEnv(PendulumConfig(duration=4.5, resolution=res, noise_std=noise))
    trim, tol = args.trim, args.tol

    def event_frames(ep):
        T = len(ep.t)
        fr = np.round(ep.truth["event_times"] / ep.dt).astype(int)
        return [int(f) for f in fr if trim <= f < T - trim]

    for i in range(N + nctl):
        is_coll = i < N
        if is_coll:
            ep = coll.rollout(seed0 + i)
            true = event_frames(ep)
            if not true:
                continue
        else:
            ep = pend.rollout(seed0 + 9000 + i)
            true = []
        tr = extract_trajectories(ep.frames, ep.dt, seg)
        rec = {"kind": "collision" if is_coll else "pendulum", "seed": int(seed0 + i), "n_true": len(true),
               "noise": noise, "m": {}}
        if args.mode == "detect":
            sc = detector_scores(tr, args.k, temporal, ricci=not args.no_ricci)
            for d in sc:
                s = sc[d][trim:-trim]
                rec["m"][f"{d}.peak_stat"] = peak_stat(s)
                if is_coll:
                    est = topk_peaks(sc[d], len(true), trim)
                    if d == "free_energy_onset":
                        est = [refine_onset(sc[d], p) for p in est]
                    tp, offs = match_frames(est, true, tol)
                    rec["m"][f"{d}.recall"] = tp / len(true)
                    rec["m"][f"{d}.mean_off"] = float(np.mean(offs)) if offs else float("nan")
                    ok = np.zeros(len(s), bool)
                    for f in true:
                        ok[max(f - trim - tol, 0): f - trim + tol + 1] = True
                    from ntps.eval.events import auc
                    rec["m"][f"{d}.frame_auc"] = auc(s[ok], s[~ok])
        else:
            g = GraphManifold.from_trajectories(tr, k=args.k, temporal_edges=temporal)
            g._ensure_graph()
            for n in (0, args.iters):
                W = cv.ricci_flow(g.L, n_iter=n)[0] if n > 0 else g.L
                for r in RULES:
                    cut = (cv.cut_by_gap(W, args.gap) if r == "gap" else cv.cut_long_edges(W, args.factor))[1]
                    est = [e for e in boundaries_from_cuts(cut) if trim <= e < len(ep.t) - trim]
                    tp, _ = match_frames(est, true, tol)
                    rec["m"][f"iters{n}.{r}.tp"] = tp
                    rec["m"][f"iters{n}.{r}.n_est"] = len(est)
        log.log_episode(rec)
    log.info(f"完成 {tag}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
