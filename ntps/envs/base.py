"""环境基类。新增环境只需实现 ``rollout``，并保证：

1. 相同 (config, seed) 产生完全相同的 Episode；
2. ``Episode.truth`` 只供评估使用；
3. 帧只含像素，不含任何文本或标签。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ntps.types import Episode


class Environment(ABC):
    name: str = "env"

    @abstractmethod
    def rollout(self, seed: int, render: bool = True) -> Episode:
        ...
