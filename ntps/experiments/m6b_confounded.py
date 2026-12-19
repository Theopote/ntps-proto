"""M6-b：混杂力下的隐藏天体——朴素剖面法（零模型仅有阻尼）vs 嵌套模型（零模型含 风 + 成对相互作用）。

每个世界：有源（κ）与同一 c、同一初始条件、同一混杂的**κ=0 对照**。
预先固定的检测阈值 τ=0.02（ΔR²，约为无混杂对照最大值 0.0068 的 3 倍）：报告对照的误报率与有源的检出率；
另报告阈值无关的 AUC 与定位误差（成功=误差<0.5）。
"""
from __future__ import annotations

import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.experiments.common import base_parser
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories
from ntps.symbolic.hidden_source import (field_samples, locate_adjusted, locate_profile,
                                         pair_field_samples)


def main():
    ap = base_parser("M6-b 混杂力下的隐藏天体")
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--pair", type=float, default=0.0)
    ap.add_argument("--worlds", type=int, default=10)
    ap.add_argument("--per", type=int, default=4)
    args = ap.parse_args()
    seed0 = 7000 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    res = args.resolution or 256
    log = RunLogger(f"m6b_k{args.kappa:g}_w{args.wind:g}_p{args.pair:g}", vars(args), args.out)
    seg = ColorChannelSegmenter()
    mk = lambda k: HiddenSourceEnv(HiddenSourceConfig(kappa=k, wind=args.wind, pair_strength=args.pair,
                                                      noise_std=noise, resolution=res))
    env_p, env_c = mk(args.kappa), mk(0.0)
    sc, W = env_p.camera.scale, env_p.camera.width
    bounds = (0.08 * W, 0.92 * W, 0.08 * W, 0.92 * W)
    for w in range(args.worlds):
        ws = seed0 + w
        trs_p, trs_c = [], []
        for i in range(args.per):
            es = 200000 + ws * 10 + i
            ep = env_p.rollout(es, world_seed=ws)
            trs_p.append(extract_trajectories(ep.frames, ep.dt, seg))
            trs_c.append(extract_trajectories(env_c.rollout(es, world_seed=ws).frames, ep.dt, seg))
        c_true = ep.truth["source_px"]
        wind_px = np.array([ep.truth["wind"][0] * sc, -ep.truth["wind"][1] * sc])
        nv_p, nv_c = locate_profile(field_samples(trs_p), bounds), locate_profile(field_samples(trs_c), bounds)
        ad_p, ad_c = locate_adjusted(pair_field_samples(trs_p), bounds), locate_adjusted(pair_field_samples(trs_c), bounds)
        m = {"naive.err": float(np.linalg.norm(nv_p["c"] - c_true) / sc),
             "adjusted.err": float(np.linalg.norm(ad_p["c"] - c_true) / sc),
             "naive.dr2": nv_p["delta_r2"], "naive.dr2_ctrl": nv_c["delta_r2"],
             "adjusted.dr2": ad_p["delta_r2"], "adjusted.dr2_ctrl": ad_c["delta_r2"]}
        if args.wind > 0:
            m["adjusted.wind_err"] = float(np.linalg.norm(ad_p["wind"] - wind_px) / np.linalg.norm(wind_px))
        log.log_episode({"kind": "confounded", "kappa": args.kappa, "wind": args.wind, "pair": args.pair,
                         "noise": noise, "world": ws, "m": m})
    log.info(f"完成 κ={args.kappa} wind={args.wind} pair={args.pair}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
