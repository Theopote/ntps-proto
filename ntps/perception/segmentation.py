"""M1：把一帧像素分割成若干目标（Blob）。

两种实现：
* ``ColorChannelSegmenter``：利用“一个实体一个颜色通道”的渲染约定，抗接触/重叠；
* ``ConnectedComponentsSegmenter``：无标签的通用方案（连通域），目标接触会合并。
质心为强度加权质心，亚像素精度。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy import ndimage

from ntps.envs.render import ENTITY_AMPLITUDE
from ntps.types import Blob


def _to_float(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame.astype(np.float32) / 255.0
    return frame.astype(np.float32)


class Segmenter(Protocol):
    def segment(self, frame: np.ndarray) -> list[Blob]: ...


class ColorChannelSegmenter:
    def __init__(self, threshold: float = 0.04, min_area: float = 1.0,
                 amplitude: float = ENTITY_AMPLITUDE, noise_k: float = 5.5,
                 noise_pct: float = 90.0):
        self.threshold = threshold
        self.min_area = min_area
        self.amplitude = amplitude
        self.noise_k = noise_k          # 自适应阈值 = max(threshold, noise_k × 背景 noise_pct 分位数) ≈ 7σ
        self.noise_pct = noise_pct      # 假设目标面积占比 < (100 − noise_pct)%，默认 < 10%

    def segment(self, frame: np.ndarray) -> list[Blob]:
        img = _to_float(frame)
        h, w, _ = img.shape
        xs = np.arange(w) + 0.5
        ys = np.arange(h) + 0.5
        base = img.min(axis=-1)           # 灰色结构（杆等）在三个通道上等量
        blobs: list[Blob] = []
        for k in range(3):
            cov = (img[..., k] - base) / self.amplitude
            # cov 经 min(RGB) 相减与 0 截断后是半整流分布，MAD 会低估噪声；改用背景高分位数
            thr = max(self.threshold, self.noise_k * float(np.percentile(cov, self.noise_pct)))
            cov[cov < thr] = 0.0
            m = float(cov.sum())
            if m < self.min_area:
                continue
            cx = float((cov.sum(axis=0) * xs).sum() / m)
            cy = float((cov.sum(axis=1) * ys).sum() / m)
            blobs.append(Blob(np.array([cx, cy]), m, label=k))
        return blobs


class ConnectedComponentsSegmenter:
    def __init__(self, threshold: float = 0.2, min_area: float = 4.0):
        self.threshold = threshold
        self.min_area = min_area

    def segment(self, frame: np.ndarray) -> list[Blob]:
        gray = _to_float(frame).max(axis=-1)
        lab, n = ndimage.label(gray > self.threshold)
        blobs: list[Blob] = []
        for i in range(1, n + 1):
            area = float(ndimage.sum(gray, lab, i))
            if area < self.min_area:
                continue
            r, c = ndimage.center_of_mass(gray, lab, i)
            blobs.append(Blob(np.array([c + 0.5, r + 0.5]), area, label=None))
        return blobs
