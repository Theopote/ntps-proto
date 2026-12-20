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
from ntps.symbolic.hidden_source import (field_samples, locate_adjusted, locate_adjusted_full, locate_profile,
                                         pair_field_samples)


def main():
    ap = base_parser("M6-b 混杂力下的隐藏天体")
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--pair", type=float, default=0.0)
    ap.add_argument("--wind-period", type=float, default=0.0, help=">0：时变风（失配混杂 A）")
    ap.add_argument("--swirl", type=float, default=0.0, help="成对力的切向分量（失配混杂 B）")
    ap.add_argument("--aniso", type=float, default=0.0, help="各向异性阻尼（失配混杂 C）")
    ap.add_argument("--full", action="store_true", help="同时评估预先声明的“完整嵌套”模型")
    ap.add_argument("--worlds", type=int, default=10)
    ap.add_argument("--per", type=int, default=4)
    args = ap.parse_args()
    seed0 = 7000 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    res = args.resolution or 256
    tag = f"m6b_k{args.kappa:g}_w{args.wind:g}_p{args.pair:g}" + (f"_P{args.wind_period:g}" if args.wind_period else "") + (f"_S{args.swirl:g}" if args.swirl else "") + (f"_A{args.aniso:g}" if args.aniso else "")
    log = RunLogger(tag, vars(args), args.out)
    seg = ColorChannelSegmenter()
    mk = lambda k: HiddenSourceEnv(HiddenSourceConfig(kappa=k, wind=args.wind, pair_strength=args.pair, wind_period=args.wind_period,
                                                      pair_swirl=args.swirl, drag_aniso=args.aniso, noise_std=noise, resolution=res))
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
        Sp, Sc = pair_field_samples(trs_p), pair_field_samples(trs_c)
        ad_p, ad_c = locate_adjusted(Sp, bounds), locate_adjusted(Sc, bounds)
        m = {"naive.err": float(np.linalg.norm(nv_p["c"] - c_true) / sc),
             "adjusted.err": float(np.linalg.norm(ad_p["c"] - c_true) / sc),
             "naive.dr2": nv_p["delta_r2"], "naive.dr2_ctrl": nv_c["delta_r2"],
             "adjusted.dr2": ad_p["delta_r2"], "adjusted.dr2_ctrl": ad_c["delta_r2"]}
        if args.full:
            fu_p, fu_c = locate_adjusted_full(Sp, bounds), locate_adjusted_full(Sc, bounds)
            m.update({"full.err": float(np.linalg.norm(fu_p["c"] - c_true) / sc), "full.dr2": fu_p["delta_r2"], "full.dr2_ctrl": fu_c["delta_r2"]})
        if args.wind > 0 and not args.wind_period:
            m["adjusted.wind_err"] = float(np.linalg.norm(ad_p["wind"] - wind_px) / np.linalg.norm(wind_px))
        log.log_episode({"kind": "confounded", "kappa": args.kappa, "wind": args.wind, "pair": args.pair,
                         "wind_period": args.wind_period, "swirl": args.swirl, "aniso": args.aniso,
                         "noise": noise, "world": ws, "m": m})
    log.info(f"完成 κ={args.kappa} wind={args.wind} pair={args.pair}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
