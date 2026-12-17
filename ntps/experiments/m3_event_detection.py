"""M3-a：局部自由能 / Ollivier-Ricci 曲率能否定位碰撞事件？（对比二阶差分基线）

协议（预先固定，避免对测试集调参）
* 图构造参数在“开发种子 0–7”上选定：temporal_edges=True, k=4；本脚本默认只用测试种子；
* 所有检测器统一裁掉首尾 trim 帧（曲率在轨迹端点有边界效应，基线同样裁剪）；
* 指标：top1 命中率（±tol 帧）、帧级 AUC、回合级 AUC（碰撞回合 vs 单摆阴性对照）。
"""
from __future__ import annotations

import numpy as np

from ntps.baselines.event_baselines import accel_score
from ntps.core import GraphManifold
from ntps.core.free_energy import free_energy_series
from ntps.envs import DiscCollisionEnv, PendulumEnv, PendulumConfig
from ntps.experiments.common import base_parser, env_config, resolve
from ntps.eval.events import auc, frame_auc, peak_stat, top1_hit
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories

DETECTORS = ["accel(基线)", "free_energy", "ricci_mean", "ricci_min"]


def scores_for(traj, k: int, temporal: bool) -> dict[str, np.ndarray]:
    g = GraphManifold.from_trajectories(traj, k=k, temporal_edges=temporal)
    sc = g.node_scores()
    pos = traj.interpolate_missing().pos
    return {"accel(基线)": accel_score(pos),
            "free_energy": free_energy_series(pos),
            "ricci_mean": sc["ricci_mean"], "ricci_min": sc["ricci_min"]}


def main():
    ap = base_parser("M3 事件检测")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--trim", type=int, default=10)
    ap.add_argument("--tol", type=int, default=3)
    args = ap.parse_args()
    cfg = resolve(args, {"seed": 100, "resolution": 256, "noise": 0.0, "episodes": 24})
    cfg.update(k=args.k, temporal_edges=not args.no_temporal, trim=args.trim, tol=args.tol)
    log = RunLogger("m3_events", cfg, args.out)
    seg = ColorChannelSegmenter()
    trim, tol = args.trim, args.tol

    coll_env = DiscCollisionEnv(env_config("disc_collision", cfg))
    pend_cfg = env_config("pendulum", cfg); pend_cfg.duration = 3.5     # 与碰撞回合等长
    pend_env = PendulumEnv(pend_cfg)

    hit = {d: [] for d in DETECTORS}; off = {d: [] for d in DETECTORS}
    fauc = {d: [] for d in DETECTORS}; pk_c = {d: [] for d in DETECTORS}; pk_p = {d: [] for d in DETECTORS}
    for i in range(cfg["episodes"]):
        ep = coll_env.rollout(cfg["seed"] + i)
        kc = int(round(ep.truth["collision_times"][0] / ep.dt))
        sc = scores_for(extract_trajectories(ep.frames, ep.dt, seg), args.k, not args.no_temporal)
        for d in DETECTORS:
            s = sc[d]
            masked = s.copy(); masked[:trim] = -np.inf; masked[-trim:] = -np.inf
            h, o = top1_hit(masked, kc, tol)
            hit[d].append(h); off[d].append(abs(o))
            fauc[d].append(frame_auc(s[trim:-trim], kc - trim, tol))
            pk_c[d].append(peak_stat(s[trim:-trim]))
        ep = pend_env.rollout(cfg["seed"] + 5000 + i)
        sc = scores_for(extract_trajectories(ep.frames, ep.dt, seg), args.k, not args.no_temporal)
        for d in DETECTORS:
            pk_p[d].append(peak_stat(sc[d][trim:-trim]))

    log.info(f"N={cfg['episodes']} 碰撞回合 + {cfg['episodes']} 单摆阴性对照 | noise={cfg['noise']} k={args.k} "
             f"temporal={not args.no_temporal} trim={trim} tol=±{tol}")
    log.info(f"{'检测器':<14}{'top1命中':>10}{'|偏差|帧(中位)':>16}{'帧AUC':>9}{'回合AUC(碰撞vs单摆)':>22}")
    for d in DETECTORS:
        a = auc(pk_c[d], pk_p[d])
        log.info(f"{d:<14}{np.mean(hit[d]):>10.2f}{np.median(off[d]):>16.1f}{np.mean(fauc[d]):>9.3f}{a:>22.3f}")
        log.log_metrics(**{f"{d}.top1": float(np.mean(hit[d])), f"{d}.median_offset": float(np.median(off[d])),
                           f"{d}.frame_auc": float(np.mean(fauc[d])), f"{d}.episode_auc": a})
    log.info(f"输出目录: {log.dir}")


if __name__ == "__main__":
    main()
