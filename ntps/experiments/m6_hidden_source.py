"""M6：隐藏天体——定位与检测。

一个“世界”= 一个隐藏源 (c, κ)，4 个回合共享它；每个世界配一个 κ=0 的配对对照（同一 c、同一初始条件、无源）。
预先固定的成功标准（REDESIGN G3）：定位误差 < 0.5（画面宽 10 的 5%）的世界占比 ≥ 80%；
检测（有源 vs 配对对照）AUC ≥ 0.9。方法：三角测量 / 剖面（无律假设）/ 已知形式上界 / 质心基线。
"""
from __future__ import annotations

import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.experiments.common import base_parser
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories
from ntps.symbolic.hidden_source import (centroid_baseline, field_samples, locate_param_oracle,
                                         locate_profile, locate_triangulation, drag_only,
                                         profile_rss, vp_rss)


def main():
    ap = base_parser("M6 隐藏天体")
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--worlds", type=int, default=20)
    ap.add_argument("--per", type=int, default=4, help="每个世界的回合数")
    args = ap.parse_args()
    seed0 = 5000 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    res = args.resolution or 256
    log = RunLogger(f"m6_hidden_k{args.kappa:g}", vars(args), args.out)
    seg = ColorChannelSegmenter()
    env_p = HiddenSourceEnv(HiddenSourceConfig(kappa=args.kappa, noise_std=noise, resolution=res))
    env_c = HiddenSourceEnv(HiddenSourceConfig(kappa=0.0, noise_std=noise, resolution=res))
    sc = env_p.camera.scale
    W = env_p.camera.width
    bounds = (0.08 * W, 0.92 * W, 0.08 * W, 0.92 * W)
    eps_px = env_p.cfg.softening * sc
    for w in range(args.worlds):
        ws = seed0 + w
        eps_seeds = [100000 + ws * 10 + i for i in range(args.per)]
        trs_p, trs_c = [], []
        for es in eps_seeds:
            ep = env_p.rollout(es, world_seed=ws)
            trs_p.append(extract_trajectories(ep.frames, ep.dt, seg))
            c_true = ep.truth["source_px"]
            epc = env_c.rollout(es, world_seed=ws)
            trs_c.append(extract_trajectories(epc.frames, epc.dt, seg))
        Sp, Sc = field_samples(trs_p), field_samples(trs_c)
        out = {"centroid": centroid_baseline(Sp), "triangulation": locate_triangulation(Sp),
               "profile": locate_profile(Sp, bounds), "param_oracle": locate_param_oracle(Sp, bounds, eps_px)}
        m = {f"{k}.err": float(np.linalg.norm(v["c"] - c_true) / sc) for k, v in out.items()}
        m["profile.dr2"] = out["profile"]["delta_r2"]
        m["param_oracle.dr2"] = out["param_oracle"]["delta_r2"]
        # 配对对照：同一套搜索（网格 + 精修），统计量取最佳拟合的 ΔR²
        m["profile.dr2_ctrl"] = locate_profile(Sc, bounds)["delta_r2"]
        m["param_oracle.dr2_ctrl"] = locate_param_oracle(Sc, bounds, eps_px)["delta_r2"]
        log.log_episode({"kind": "hidden", "kappa": args.kappa, "noise": noise, "world": ws, "m": m})
    log.info(f"完成 κ={args.kappa}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
