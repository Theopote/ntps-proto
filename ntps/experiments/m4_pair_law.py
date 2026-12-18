"""M4：成对相互作用律的发现——参数化函数库（穷举最优子集 SINDy）vs 无函数库的非参数径向曲线。

协议（运行前固定）：两体中心力 + 阻尼，强度 A=2；每个数据集 8 个回合，重复 R 个独立数据集（回合级 bootstrap 不适用：
一个估计量由整个数据集产生，所以 CI 来自**数据集重复**）；留出集 6 个回合；噪声 σ∈{0, 0.03}（像素帧噪声）。
指标：
  nrmse_in     径向力曲线在训练 r 范围（5–95 分位）内的 NRMSE（/真值最大幅值）
  nrmse_extrap 只用 r ≥ q40 的样本拟合，在 r∈[q5,q40]（更靠内、力更强的区域）上的 NRMSE —— 外推
  gamma_err / mass_err 阻尼与质量比 m2/m1 的相对误差
  r2_test      留出集加速度的 R²（参照：只有阻尼模型的 R²）
  consistent   两物体各自拟合的支持集是否一致（牛顿第三定律要求一致；仅参数化方法有）
"""
from __future__ import annotations

import numpy as np

from ntps.envs import SoftScatterConfig, SoftScatterEnv
from ntps.experiments.common import base_parser
from ntps.eval.law_metrics import (drag_only_r2, eval_range, heldout_r2, mass_ratio_hat,
                                   profile_nrmse)
from ntps.eval.logging import RunLogger
from ntps.eval.stats import bootstrap_ci, paired_diff_ci
from ntps.perception import ColorChannelSegmenter, extract_trajectories
from ntps.symbolic.pair_laws import fit_nonparametric, fit_power_library_subset, pair_samples

METHODS = {"power_subset": fit_power_library_subset, "nonparametric": fit_nonparametric}


def collect(env, seeds, seg):
    trs = []
    for sd in seeds:
        ep = env.rollout(sd)
        trs.append(extract_trajectories(ep.frames, ep.dt, seg))
    return pair_samples(trs)


def main():
    ap = base_parser("M4 成对相互作用律发现")
    ap.add_argument("--law", default="coulomb", choices=["coulomb", "yukawa", "gaussian"])
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--replicates", type=int, default=12)
    ap.add_argument("--per", type=int, default=8, help="每个数据集的回合数")
    ap.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.03])
    ap.add_argument("--extrap-q", type=float, default=40.0)
    args = ap.parse_args()
    seed0 = 5000 if args.seed is None else args.seed
    log = RunLogger(f"m4_{args.law}", vars(args), args.out)
    seg = ColorChannelSegmenter()

    for noise in args.noises:
        cfg = SoftScatterConfig(law=args.law, strength=args.strength, noise_std=noise)
        env = SoftScatterEnv(cfg)
        scale = env.camera.scale
        S_test = collect(env, range(900000, 900006), seg)
        ref = drag_only_r2(cfg.drag, S_test)
        for rep in range(args.replicates):
            S = collect(env, [seed0 + rep * 1000 + i for i in range(args.per)], seg)
            rg = eval_range(S)
            q = np.percentile(S.r, [5, args.extrap_q])
            rg_ex = np.linspace(q[0], q[1], 60)
            S_tr = S.subset(S.r >= q[1])
            rec = {"kind": "law", "law": args.law, "noise": noise, "rep": rep, "ref_drag_r2": ref, "m": {}}
            for name, fit in METHODS.items():
                m, m_ex = fit(S), fit(S_tr)
                g = float(m.gamma.mean())
                rec["m"][f"{name}.nrmse_in"] = profile_nrmse(m, cfg, scale, rg)
                rec["m"][f"{name}.nrmse_extrap"] = profile_nrmse(m_ex, cfg, scale, rg_ex)
                rec["m"][f"{name}.gamma_err"] = abs(g - cfg.drag) / cfg.drag
                rec["m"][f"{name}.mass_err"] = abs(mass_ratio_hat(m, rg) - cfg.masses[1] / cfg.masses[0]) / (cfg.masses[1] / cfg.masses[0])
                rec["m"][f"{name}.r2_test"] = heldout_r2(m, S_test)
                if name == "power_subset":
                    s1, s2 = m.info["support_body1"], m.info["support_body2"]
                    rec["m"][f"{name}.consistent"] = float(s1 == s2)
                    rec["m"][f"{name}.support_size"] = float(len(s1))
                    rec["support"] = [s1, s2]
            log.log_episode(rec)
    log.info(f"完成 {args.law}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
