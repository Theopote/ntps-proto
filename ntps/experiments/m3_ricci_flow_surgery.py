"""M3-b：离散里奇流 + 手术能否把轨迹切成“碰撞前 / 碰撞后”两个动力学区段？

关键对照：n_iter=0（不做里奇流，直接按初始边长割边）。里奇流只有在优于该对照时才算有贡献。
指标：
* 碰撞回合：大分量数是否 = 2、区段边界与真实碰撞帧的偏差（≤2 帧算命中）；
* 单摆阴性对照：大分量数应为 1（不应凭空切开）。
"""
from __future__ import annotations

import numpy as np

from ntps.core import GraphManifold
from ntps.core.manifold import regimes_from_labels
from ntps.core import curvature as cv
from ntps.envs import DiscCollisionEnv, PendulumEnv
from ntps.experiments.common import base_parser, env_config, resolve
from ntps.eval.logging import RunLogger
from ntps.perception import ColorChannelSegmenter, extract_trajectories


RULES = ("factor", "gap")


def run_surgery(traj, n_iter: int, factor: float, k: int, gap: float):
    """流只算一次，两种割边规则共用。返回 ({规则: 区段列表}, 曲率历史)。"""
    g = GraphManifold.from_trajectories(traj, k=k, temporal_edges=True)
    g._ensure_graph()
    W, hist = (cv.ricci_flow(g.L, n_iter=n_iter) if n_iter > 0 else (g.L, []))
    out = {}
    for r in RULES:
        _, _, _, lab = cv.cut_by_gap(W, gap) if r == "gap" else cv.cut_long_edges(W, factor)
        out[r] = regimes_from_labels(lab, 0.1)
    return out, hist


def main():
    ap = base_parser("M3 里奇流+手术")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--factor", type=float, default=5.0)
    ap.add_argument("--gap", type=float, default=2.0)
    args = ap.parse_args()
    cfg = resolve(args, {"seed": 100, "resolution": 256, "noise": 0.0, "episodes": 10})
    cfg.update(k=args.k, iters=args.iters, factor=args.factor, gap=args.gap)
    log = RunLogger("m3_flow_surgery", cfg, args.out)
    seg = ColorChannelSegmenter()
    coll_env = DiscCollisionEnv(env_config("disc_collision", cfg))
    pc = env_config("pendulum", cfg); pc.duration = 3.5
    pend_env = PendulumEnv(pc)

    stats = {(n, r): {"two": [], "err": [], "pend_one": []} for n in (0, args.iters) for r in RULES}
    kappa_range = []
    for i in range(cfg["episodes"]):
        ep = coll_env.rollout(cfg["seed"] + i)
        kc = int(round(ep.truth["collision_times"][0] / ep.dt))
        tr = extract_trajectories(ep.frames, ep.dt, seg)
        for n in (0, args.iters):
            regs, hist = run_surgery(tr, n, args.factor, args.k, args.gap)
            for r in RULES:
                reg = regs[r]; two = len(reg) == 2
                stats[(n, r)]["two"].append(two)
                if two:
                    stats[(n, r)]["err"].append(abs(0.5 * (reg[0][1] + reg[1][0]) - kc))
            if n > 0:
                kappa_range.append((hist[0][0], hist[-1][0]))
        ep = pend_env.rollout(cfg["seed"] + 5000 + i)
        tr = extract_trajectories(ep.frames, ep.dt, seg)
        for n in (0, args.iters):
            regs, _ = run_surgery(tr, n, args.factor, args.k, args.gap)
            for r in RULES:
                stats[(n, r)]["pend_one"].append(len(regs[r]) == 1)

    N = cfg["episodes"]
    log.info(f"N={N}+{N} | k={args.k} factor={args.factor} gap={args.gap} noise={cfg['noise']}")
    log.info(f"里奇流前后最小边曲率（均值）: {np.mean([a for a,_ in kappa_range]):.2f} -> {np.mean([b for _,b in kappa_range]):.2f}")
    log.info(f"{'迭代数':<6}{'规则':<8}{'碰撞:恰2段':>11}{'边界偏差(帧,中位)':>20}{'边界≤2帧':>10}{'单摆:恰1段':>12}")
    for (n, r), s_ in stats.items():
        errs = np.array(s_["err"]) if s_["err"] else np.array([np.nan])
        log.info(f"{n:<6}{r:<8}{np.mean(s_['two']):>11.2f}{np.median(errs):>20.1f}{np.mean(errs <= 2):>10.2f}{np.mean(s_['pend_one']):>12.2f}")
        log.log_metrics(**{f"iters{n}.{r}.two_regimes": float(np.mean(s_["two"])),
                           f"iters{n}.{r}.boundary_median": float(np.median(errs)),
                           f"iters{n}.{r}.boundary_hit_among_two": float(np.mean(errs <= 2)),
                           f"iters{n}.{r}.pendulum_one_regime": float(np.mean(s_["pend_one"]))})
    log.info(f"输出目录: {log.dir}")


if __name__ == "__main__":
    main()
