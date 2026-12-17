"""M2：SINDy/零空间基线端到端。
验收（干净帧，≥8 单摆回合 / ≥30 碰撞回合）：κ 相对误差 < 2%，质量比相对误差 < 2%，
且单摆支持集恰为 {sin(th)}、动量守恒律 2 条、能量守恒律 1 条。
"""
from __future__ import annotations

from ntps.envs import REGISTRY
from ntps.experiments.common import base_parser, env_config, resolve
from ntps.eval.logging import RunLogger
from ntps.eval.metrics import rel_error
from ntps.perception import ColorChannelSegmenter, extract_trajectories
from ntps.baselines import discover_collision_invariants, discover_pendulum


def main():
    args = base_parser("M2 SINDy 基线").parse_args()
    cfg = resolve(args, {"seed": 0, "resolution": 256, "noise": 0.0, "episodes": 30,
                         "pendulum_episodes": 8, "pendulum_threshold": 0.5})
    log = RunLogger("m2_sindy", cfg, args.out)
    seg = ColorChannelSegmenter()

    # ---- 单摆
    env = REGISTRY["pendulum"](env_config("pendulum", cfg))
    trs, truth = [], None
    for i in range(cfg["pendulum_episodes"]):
        ep = env.rollout(cfg["seed"] + i)
        trs.append(extract_trajectories(ep.frames, ep.dt, seg)); truth = ep.truth
    d = discover_pendulum(trs, threshold=cfg["pendulum_threshold"])
    e_k = rel_error(d.kappa_hat, truth["kappa"])
    log.info(f"[pendulum] {d.equation}   (R²={d.r2:.6f})")
    log.info(f"[pendulum] κ_hat={d.kappa_hat:.4f}  κ_true={truth['kappa']:.4f}  rel.err={e_k:.2%}  support={d.support}")

    # ---- 碰撞
    env = REGISTRY["disc_collision"](env_config("disc_collision", cfg))
    trs, truth = [], None
    for i in range(cfg["episodes"]):
        ep = env.rollout(cfg["seed"] + 1000 + i)
        trs.append(extract_trajectories(ep.frames, ep.dt, seg)); truth = ep.truth
    c = discover_collision_invariants(trs)
    r_true = float(truth["mass"][1] / truth["mass"][0])
    log.info(f"[collision] 动量守恒律={c.n_momentum_laws}  能量守恒律={c.n_energy_laws}")
    log.info(f"[collision] m2/m1: 动量法={c.mass_ratio_momentum:.4f} 能量法={c.mass_ratio_energy:.4f} 真值={r_true:.4f}")
    log.log_metrics(kappa_hat=d.kappa_hat, kappa_rel_err=e_k, pendulum_support=d.support,
                    n_momentum_laws=c.n_momentum_laws, n_energy_laws=c.n_energy_laws,
                    mass_ratio_momentum=c.mass_ratio_momentum, mass_ratio_energy=c.mass_ratio_energy,
                    mass_ratio_true=r_true,
                    mass_ratio_rel_err_momentum=rel_error(c.mass_ratio_momentum, r_true),
                    mass_ratio_rel_err_energy=rel_error(c.mass_ratio_energy, r_true))
    if args.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].semilogy(c.sv_momentum + 1e-12, "o-"); ax[0].set_title("momentum: normalized singular values")
        ax[1].semilogy(c.sv_energy + 1e-12, "o-"); ax[1].set_title("energy: normalized singular values")
        log.save_fig(fig, "singular_values.png")
    log.info(f"输出目录: {log.dir}")


if __name__ == "__main__":
    main()
