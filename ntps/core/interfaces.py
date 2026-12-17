"""M3+ 的接口占位（尚未实现）。先固定契约，后续实现可以直接替换基线。

契约要点见 docs/DESIGN.md §8。任何 Manifold 实现都必须能被 ``eval.ablation``
以“关闭某组件”的方式运行，并与 ``baselines`` 在同一数据集上比较。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ntps.types import Trajectories


@dataclass
class EntityState:
    entity_id: int
    q: np.ndarray            # 广义坐标
    p: np.ndarray            # 广义动量


@dataclass
class SurgeryEvent:
    t: float
    node: int
    kind: str                # "split" | "graft" | "prune"
    curvature: float
    free_energy_before: float
    free_energy_after: float


class Manifold(Protocol):
    def inject(self, t: float, entities: list[EntityState]) -> None: ...
    def local_free_energy(self) -> dict[int, float]: ...      # 局部惊喜度（预测误差）
    def ricci_flow_step(self, dt: float) -> None: ...         # 离散里奇流（边权）
    def surgery(self) -> list[SurgeryEvent]: ...              # 结构学习算子
    def betti(self) -> tuple[int, int, int]: ...


class Projector(Protocol):
    def extract(self, manifold: Manifold) -> list[str]: ...    # 可检验的方程/不变量
