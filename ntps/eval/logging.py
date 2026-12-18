"""实验记录：每次运行写入 runs/<name>-<时间戳>/{config.json, metrics.json, run.log, *.png}。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


class RunLogger:
    def __init__(self, name: str, config: dict, root: str = "runs"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / f"{name}-{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.metrics: dict = {}
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=_default, ensure_ascii=False))

    def info(self, msg: str) -> None:
        print(msg)
        with open(self.dir / "run.log", "a") as f:
            f.write(msg + "\n")

    def log_metrics(self, **kw) -> None:
        self.metrics.update(kw)
        (self.dir / "metrics.json").write_text(json.dumps(self.metrics, indent=2, default=_default, ensure_ascii=False))

    def log_episode(self, rec: dict) -> None:
        """逐回合记录（jsonl），供 aggregate 跨多次运行合并并做置信区间。"""
        with open(self.dir / "per_episode.jsonl", "a") as f:
            f.write(json.dumps(rec, default=_default, ensure_ascii=False) + "\n")

    def save_fig(self, fig, name: str) -> None:
        fig.savefig(self.dir / name, dpi=120, bbox_inches="tight")
