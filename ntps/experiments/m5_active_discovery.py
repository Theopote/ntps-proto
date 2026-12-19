"""M5：主动实验 vs 被动采集——能否用更少/更合适的实验识别库外力律？

三个采集“臂”共享同一批初始数据（N0 个默认分布回合），再各自追加 K 个回合：
  passive_default  从默认分布随机追加（被动，覆盖范围不变）
  passive_probe    从“探测分布”随机追加（人类先验：高速近似正碰能探到小间距）
  active           从同一个探测分布里提 24 个候选，选模型委员会分歧最大者（模型分歧驱动）
关键对照是 active vs passive_probe：两者共享同一探测先验，差别只在“是否按分歧选择”。
评估：在**宽范围** r∈[0.6, 4.0]（世界单位，含训练数据从未覆盖的小间距）上的径向力曲线 NRMSE，
      对每种拟合方法分别报告；另记录各臂数据实际到达的最小 r。
"""
from __future__ import annotations

import numpy as np

from ntps.envs import SoftScatterConfig, SoftScatterEnv
from ntps.experiments.common import base_parser
from ntps.eval.law_metrics import profile_nrmse
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories
from ntps.symbolic.active import select_experiment
from ntps.symbolic.pair_laws import (fit_expanded_subset, fit_nonparametric, fit_odd_linear,
                                     fit_power_library_subset, pair_samples)

FINAL = {"power_subset": fit_power_library_subset, "expanded_subset": fit_expanded_subset,
         "nonparametric": fit_nonparametric, "odd_linear": fit_odd_linear}
COMMITTEE = (fit_power_library_subset, fit_nonparametric, fit_odd_linear)      # 便宜的委员会，不含 expanded


def run_ep(env, seg, ic=None, seed=0):
    ep = env.rollout(seed) if ic is None else env.rollout_ic(ic[0], ic[1], seed=seed, duration=ic[2])
    return extract_trajectories(ep.frames, ep.dt, seg)


def main():
    ap = base_parser("M5 主动实验")
    ap.add_argument("--law", default="gaussian", choices=["coulomb", "yukawa", "gaussian", "exp"])
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--n0", type=int, default=4)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--cand", type=int, default=24)
    args = ap.parse_args()
    seed0 = 8000 if args.seed is None else args.seed
    noise = 0.0 if args.noise is None else args.noise
    log = RunLogger(f"m5_active_{args.law}", vars(args), args.out)
    seg = ColorChannelSegmenter()
    cfg = SoftScatterConfig(law=args.law, strength=args.strength, noise_std=noise)
    env = SoftScatterEnv(cfg)
    sc = env.camera.scale
    r_grid = np.linspace(0.6, 4.0, 80) * sc

    for rep in range(args.replicates):
        base = seed0 + rep * 1000
        t0 = [run_ep(env, seg, seed=base + i) for i in range(args.n0)]
        arms = {a: list(t0) for a in ("passive_default", "passive_probe", "active")}
        rng_p, rng_a = np.random.default_rng(base + 1), np.random.default_rng(base + 2)
        for k in range(args.k):
            arms["passive_default"].append(run_ep(env, seg, seed=base + 100 + k))
            x0, v0, dur = env.sample_probe_ic(rng_p)
            arms["passive_probe"].append(run_ep(env, seg, (x0, v0, dur), seed=base + 200 + k))
            S = pair_samples(arms["active"])
            models = [f(S) for f in COMMITTEE]
            x0, v0, dur, _ = select_experiment(env, models, rng_a, args.cand)
            arms["active"].append(run_ep(env, seg, (x0, v0, dur), seed=base + 300 + k))
        rec = {"kind": "active", "law": args.law, "noise": noise, "rep": rep, "m": {}}
        for arm, trs in arms.items():
            S = pair_samples(trs)
            rec["m"][f"{arm}.min_r_world"] = float(S.r.min() / sc)
            for name, fit in FINAL.items():
                rec["m"][f"{arm}.{name}"] = profile_nrmse(fit(S), cfg, sc, r_grid)
        log.log_episode(rec)
    log.info(f"完成 {args.law}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
