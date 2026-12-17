"""评估指标。只有评估代码允许读取 Episode.truth。"""
from __future__ import annotations

import numpy as np

from ntps.types import Episode, Trajectories


def rel_error(est: float, true: float) -> float:
    return float(abs(est - true) / abs(true))


def tracking_error_px(ep: Episode, traj: Trajectories) -> dict[str, float]:
    """跟踪误差（像素）。按 id 顺序与真值实体一一对应（颜色通道约定）。"""
    truth_px = ep.camera.world_to_px(ep.truth["pos"])
    err = np.linalg.norm(traj.pos - truth_px, axis=-1)
    err = err[np.isfinite(err)]
    return {"rmse_px": float(np.sqrt((err ** 2).mean())), "max_px": float(err.max()),
            "missing_frac": float(1.0 - len(err) / truth_px[..., 0].size)}
