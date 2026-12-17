"""M1：跨帧数据关联。有标签用标签，无标签用匈牙利匹配（常速预测 + 距离门限）。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ntps.perception.segmentation import Segmenter
from ntps.types import Blob, Trajectories


class Tracker:
    def __init__(self, max_dist: float = 40.0, spawn: bool = True):
        self.max_dist = max_dist
        self.spawn = spawn
        self.last: dict[int, np.ndarray] = {}
        self.vel: dict[int, np.ndarray] = {}
        self._next_id = 0

    def _set(self, tid: int, p: np.ndarray):
        if tid in self.last:
            self.vel[tid] = p - self.last[tid]
        else:
            self.vel[tid] = np.zeros(2)
        self.last[tid] = p

    def update(self, blobs: list[Blob]) -> dict[int, Blob]:
        out: dict[int, Blob] = {}
        if blobs and all(b.label is not None for b in blobs):
            for b in blobs:
                out[int(b.label)] = b
                self._set(int(b.label), b.centroid)
            return out
        ids = sorted(self.last)
        if not ids:
            for b in sorted(blobs, key=lambda b: b.centroid[0]):
                tid = self._next_id; self._next_id += 1
                out[tid] = b; self._set(tid, b.centroid)
            return out
        if blobs:
            pred = np.stack([self.last[i] + self.vel[i] for i in ids])
            cur = np.stack([b.centroid for b in blobs])
            cost = np.linalg.norm(pred[:, None, :] - cur[None, :, :], axis=-1)
            rows, cols = linear_sum_assignment(cost)
            used = set()
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.max_dist:
                    out[ids[r]] = blobs[c]; self._set(ids[r], blobs[c].centroid); used.add(c)
            if self.spawn:
                for c, b in enumerate(blobs):
                    if c not in used:
                        tid = self._next_id; self._next_id += 1
                        out[tid] = b; self._set(tid, b.centroid)
        return out


def extract_trajectories(frames: np.ndarray, dt: float, segmenter: Segmenter,
                         tracker: Tracker | None = None) -> Trajectories:
    tracker = tracker or Tracker()
    per_frame: list[dict[int, Blob]] = [tracker.update(segmenter.segment(f)) for f in frames]
    ids = sorted({i for d in per_frame for i in d})
    T = len(frames)
    pos = np.full((T, len(ids), 2), np.nan)
    area = np.full((T, len(ids)), np.nan)
    col = {tid: j for j, tid in enumerate(ids)}
    for k, d in enumerate(per_frame):
        for tid, b in d.items():
            pos[k, col[tid]] = b.centroid
            area[k, col[tid]] = b.area
    return Trajectories(t=np.arange(T) * dt, pos=pos, area=area, ids=ids)
