"""M6d：用“复现一致性”做隐藏源检测——两份独立数据（回合 {0,1} 与 {2,3}）各自定位，
检测成立当且仅当 两半的 ΔR² 都 > TAU 且 两个估计位置相距 < DIST（世界单位）。

**运行前固定的参数**：TAU=0.02、DIST=0.5（= 定位成功标准）、κ=0.5、每个条件 30 个世界、世界种子 11000+、
评估用“真值轨迹 + σ=0.03 像素高斯噪声”（不经渲染，为了样本量；此前渲染管线的跟踪噪声是同一量级）。
条件：matched（恒定风+径向成对，与零模型匹配）与 A/B/C 三种失配混杂（同 M6c）。
方法：naive（仅阻尼）/ nested（阻尼+恒定风+径向成对）/ full（M6c 预先声明的完整嵌套）。
"""
from __future__ import annotations

import numpy as np

from ntps.envs import HiddenSourceConfig, HiddenSourceEnv
from ntps.experiments.common import base_parser
from ntps.eval.logging import RunLogger
from ntps.symbolic.hidden_source import (field_samples, locate_adjusted, locate_adjusted_full, locate_profile,
                                         pair_field_samples)
from ntps.types import Trajectories

COND = {"matched": dict(wind=0.2, pair_strength=1.0),
        "A": dict(wind=0.2, wind_period=3.0, pair_strength=1.0),
        "B": dict(wind=0.2, pair_strength=1.0, pair_swirl=0.5),
        "C": dict(wind=0.2, pair_strength=1.0, drag_aniso=0.5)}
TAU, DIST = 0.02, 0.5


def world_trajs(kappa, cond, w, noise_px, n_ep=4):          # 回合种子只依赖 (世界, 序号)，所以 n_ep 增大时前 4 个回合不变
    env = HiddenSourceEnv(HiddenSourceConfig(kappa=kappa, **COND[cond]))
    trs = []
    for i in range(n_ep):
        es = 300000 + w * 10 + i
        ep = env.rollout(es, render=False, world_seed=w)
        pos = env.camera.world_to_px(ep.truth["pos"]) + np.random.default_rng(es).normal(0, noise_px, (len(ep.t), 2, 2))
        trs.append(Trajectories(ep.t, pos, np.ones((len(ep.t), 2)), [0, 1]))
    return env, ep, trs


def half_results(trs, bounds):
    out = {}
    h2 = len(trs) // 2
    for name, idx in (("A", list(range(h2))), ("B", list(range(h2, 2 * h2)))):
        h = [trs[i] for i in idx]
        S = pair_field_samples(h)
        out[name] = {"naive": locate_profile(field_samples(h), bounds, grid_n=21),
                     "nested": locate_adjusted(S, bounds, coarse_n=13),
                     "full": locate_adjusted_full(S, bounds, coarse_n=11)}
    return out


def main():
    ap = base_parser("M6d 复现一致性检测")
    ap.add_argument("--cond", choices=list(COND), required=True)
    ap.add_argument("--worlds", type=int, default=15)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--per", type=int, default=4, help="每个世界的回合数（前一半 / 后一半各自独立定位）")
    ap.add_argument("--noise-px", type=float, default=0.03)
    args = ap.parse_args()
    seed0 = 11000 if args.seed is None else args.seed
    log = RunLogger(f"m6d_{args.cond}_k{args.kappa:g}_n{args.per}", vars(args), args.out)
    bounds = (20, 236, 20, 236)
    for w in range(args.worlds):
        ws = seed0 + w
        env, ep, trp = world_trajs(args.kappa, args.cond, ws, args.noise_px, args.per)
        _, _, trc = world_trajs(0.0, args.cond, ws, args.noise_px, args.per)
        sc, c_true = env.camera.scale, ep.truth["source_px"]
        hp, hc = half_results(trp, bounds), half_results(trc, bounds)
        m = {}
        for meth in ("naive", "nested", "full"):
            for tag, h in (("", hp), ("_ctrl", hc)):
                m[f"{meth}.dr2_A{tag}"] = h["A"][meth]["delta_r2"]; m[f"{meth}.dr2_B{tag}"] = h["B"][meth]["delta_r2"]
                m[f"{meth}.dist{tag}"] = float(np.linalg.norm(h["A"][meth]["c"] - h["B"][meth]["c"]) / sc)
            m[f"{meth}.errA"] = float(np.linalg.norm(hp["A"][meth]["c"] - c_true) / sc)
            m[f"{meth}.errB"] = float(np.linalg.norm(hp["B"][meth]["c"] - c_true) / sc)
        log.log_episode({"kind": "replication", "cond": args.cond, "per": args.per, "kappa": args.kappa, "world": ws, "m": m})
    log.info(f"完成 {args.cond}: 目录 {log.dir}")


if __name__ == "__main__":
    main()
