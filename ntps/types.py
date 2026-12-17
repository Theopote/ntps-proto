"""跨模块共享的数据结构。

坐标约定
--------
* 世界坐标：x 向右、y 向上，单位为“世界单位”（仿真时按 m 解释）。
* 像素坐标：连续坐标，像素 (行 i, 列 j) 的中心位于 (x=j+0.5, y=i+0.5)，y 向下。
* 感知层只输出像素坐标；所有下游发现任务只使用“尺度无关量”
  （质量比、κ=g/l 等），因此不需要标定。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class Episode:
    """一次仿真回合：帧 + 真值（真值只允许评估代码读取，禁止进入发现算法）。"""

    env: str
    dt: float
    t: np.ndarray                      # (T,)
    truth: dict[str, Any]              # 真值数组/标量，键见各环境文档
    meta: dict[str, Any] = field(default_factory=dict)
    frames: Optional[np.ndarray] = None  # (T,H,W,3) uint8
    camera: Any = None                 # envs.render.Camera


@dataclass
class Blob:
    """单帧中一个被分割出来的目标。"""

    centroid: np.ndarray               # (2,) 像素坐标 (x, y)
    area: float                        # 强度加权面积
    label: Optional[int] = None        # 颜色通道等先验标签；无则为 None


@dataclass
class Trajectories:
    """跟踪结果。缺失观测用 NaN 表示。"""

    t: np.ndarray                      # (T,)
    pos: np.ndarray                    # (T,N,2) 像素坐标
    area: np.ndarray                   # (T,N)
    ids: list[int]

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t)))

    def interpolate_missing(self) -> "Trajectories":
        """对 NaN 做线性插值（首尾缺失用最近值填充）。"""
        pos = self.pos.copy()
        idx = np.arange(len(self.t))
        for n in range(pos.shape[1]):
            for c in range(2):
                y = pos[:, n, c]
                ok = np.isfinite(y)
                if ok.all():
                    continue
                if not ok.any():
                    raise ValueError(f"track {self.ids[n]} 完全缺失")
                pos[:, n, c] = np.interp(idx, idx[ok], y[ok])
        return Trajectories(self.t, pos, self.area, self.ids)
