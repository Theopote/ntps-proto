"""M0：生成演示图（帧条带），人工检查渲染与碰撞是否合理。"""
from __future__ import annotations

import numpy as np

from ntps.envs import REGISTRY
from ntps.experiments.common import base_parser, env_config, resolve
from ntps.eval.logging import RunLogger


def main():
    args = base_parser("M0 演示").parse_args()
    cfg = resolve(args, {"seed": 0, "resolution": 256, "noise": 0.0, "episodes": 1})
    log = RunLogger("m0_demo", cfg, args.out)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("disc_collision", "pendulum"):
        ep = REGISTRY[name](env_config(name, cfg)).rollout(cfg["seed"])
        idx = np.linspace(0, len(ep.t) - 1, 6).astype(int)
        fig, ax = plt.subplots(1, 6, figsize=(18, 3.3))
        for a, k in zip(ax, idx):
            a.imshow(ep.frames[k]); a.set_title(f"t={ep.t[k]:.2f}s"); a.axis("off")
        log.save_fig(fig, f"{name}_frames.png"); plt.close(fig)
        log.info(f"{name}: frames={ep.frames.shape}, truth keys={list(ep.truth)}")
    log.info(f"输出目录: {log.dir}")


if __name__ == "__main__":
    main()
