"""M3-d：软势场 + 阻尼散射——“基线会失效”的任务（平滑相互作用，无速度跳变）。

事件 = 两物体最近接近时刻；命中判据：得分最大帧落在 t_ca ±tol 帧内（tol 默认 8）。
配对对照：同一种子、strength=0（无相互作用）→ 回合级 AUC 衡量“能否发现相互作用存在”。
检测器：原始二阶差分、平滑加速度、相对平滑加速度（强基线）、局部自由能、曲率（需时间相邻边）。
"""
from __future__ import annotations

import numpy as np

from ntps.baselines.event_baselines import (accel_score, accel_smooth_score,
                                            rel_accel_smooth_score)
from ntps.core import GraphManifold
from ntps.core.free_energy import free_energy_series
from ntps.envs import SoftScatterConfig, SoftScatterEnv
from ntps.experiments.common import base_parser
from ntps.eval.events import peak_stat
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories


def scores(traj, dt: float, k: int, ricci: bool):
    pos = traj.interpolate_missing().pos
    out = {"accel_raw": accel_score(pos), "accel_smooth": accel_smooth_score(pos, dt),
           "rel_accel_smooth": rel_accel_smooth_score(pos, dt), "free_energy": free_energy_series(pos)}
    if ricci:
        sc = GraphManifold.from_trajectories(traj, k=k, temporal_edges=True).node_scores()
        out.update(ricci_mean=sc["ricci_mean"], ricci_min=sc["ricci_min"])
    return out


def main():
    ap = base_parser("M3 软势场散射")
    ap.add_argument("--strength", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--trim", type=int, default=15)
    ap.add_argument("--tol", type=int, default=8)
    ap.add_argument("--no-ricci", action="store_true")
    args = ap.parse_args()
    N = args.episodes or 20
    seed0 = 0 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    res = args.resolution or 256
    log = RunLogger(f"m3_soft_A{args.strength:g}", vars(args), args.out)
    seg = ColorChannelSegmenter()
    mk = lambda A: SoftScatterEnv(SoftScatterConfig(strength=A, resolution=res, noise_std=noise))
    env_i, env_c = mk(args.strength), mk(0.0)
    trim, tol = args.trim, args.tol
    for i in range(N):
        seed = seed0 + i
        ep = env_i.rollout(seed)
        kc = int(round(ep.truth["event_times"][0] / ep.dt))
        if not (trim + tol <= kc < len(ep.t) - trim - tol):
            continue                                            # 事件太靠近裁剪区，评估无意义
        sc_i = scores(extract_trajectories(ep.frames, ep.dt, seg), ep.dt, args.k, not args.no_ricci)
        epc = env_c.rollout(seed)
        sc_c = scores(extract_trajectories(epc.frames, epc.dt, seg), epc.dt, args.k, not args.no_ricci)
        rec_i = {"kind": "collision", "seed": seed, "n_true": 1, "noise": noise, "strength": args.strength,
                 "min_sep": ep.truth["min_sep"], "m": {}}
        rec_c = {"kind": "pendulum", "seed": seed, "n_true": 0, "noise": noise, "strength": 0.0, "m": {}}
        for d, s in sc_i.items():
            m = s.copy(); m[:trim] = m[-trim:] = -np.inf
            off = abs(int(np.argmax(m)) - kc)
            rec_i["m"][f"{d}.recall"] = float(off <= tol)
            rec_i["m"][f"{d}.mean_off"] = float(off)
            rec_i["m"][f"{d}.peak_stat"] = peak_stat(s[trim:-trim])
            rec_c["m"][f"{d}.peak_stat"] = peak_stat(sc_c[d][trim:-trim])
        log.log_episode(rec_i); log.log_episode(rec_c)
    log.info(f"完成: 目录 {log.dir}")


if __name__ == "__main__":
    main()
