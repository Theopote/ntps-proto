"""M1：感知层评估——跟踪误差（像素）。验收：干净帧 RMSE < 0.05 px。"""
from __future__ import annotations

import numpy as np

from ntps.envs import REGISTRY
from ntps.experiments.common import base_parser, env_config, resolve
from ntps.eval.logging import RunLogger
from ntps.eval.metrics import tracking_error_px
from ntps.perception import ColorChannelSegmenter, extract_trajectories


def main():
    args = base_parser("M1 感知评估").parse_args()
    cfg = resolve(args, {"seed": 0, "resolution": 256, "noise": 0.0, "episodes": 5})
    log = RunLogger("m1_perception", cfg, args.out)
    seg = ColorChannelSegmenter()
    for name in ("disc_collision", "pendulum"):
        env = REGISTRY[name](env_config(name, cfg))
        rm, mx = [], []
        for i in range(cfg["episodes"]):
            ep = env.rollout(cfg["seed"] + i)
            m = tracking_error_px(ep, extract_trajectories(ep.frames, ep.dt, seg))
            rm.append(m["rmse_px"]); mx.append(m["max_px"])
        log.info(f"[{name}] RMSE={np.mean(rm):.4f}px  max={np.max(mx):.4f}px")
        log.log_metrics(**{f"{name}.rmse_px": float(np.mean(rm)), f"{name}.max_px": float(np.max(mx))})


if __name__ == "__main__":
    main()
