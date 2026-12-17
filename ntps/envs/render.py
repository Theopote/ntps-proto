"""软件光栅化：解析覆盖率（亚像素精度）+ 加法混合。

设计要点
--------
* 每个实体使用一个纯色通道（红/绿/蓝），加法混合 → 实体之间互不干扰；
* 杆等背景结构使用灰色（三通道等量），感知层用 ``channel - min(RGB)`` 抵消；
* 实体幅值 ENTITY_AMPLITUDE=0.8，灰色幅值 ROD_LEVEL=0.15，叠加后不会饱和。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ENTITY_AMPLITUDE = 0.8
ROD_LEVEL = 0.15
ENTITY_COLORS = np.eye(3, dtype=np.float32) * ENTITY_AMPLITUDE  # R, G, B
MAX_ENTITIES = 3


@dataclass(frozen=True)
class Camera:
    """世界窗口 -> 像素的正交相机（方形像素）。"""

    width: int
    height: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @staticmethod
    def fit(width: int, x_min: float, x_max: float, y_min: float, y_max: float) -> "Camera":
        scale = width / (x_max - x_min)
        height = int(round((y_max - y_min) * scale))
        return Camera(width, height, x_min, x_max, y_min, y_max)

    @property
    def scale(self) -> float:
        return self.width / (self.x_max - self.x_min)

    def world_to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        px = (xy[..., 0] - self.x_min) * self.scale
        py = (self.y_max - xy[..., 1]) * self.scale
        return np.stack([px, py], axis=-1)


def new_canvas(cam: Camera) -> np.ndarray:
    return np.zeros((cam.height, cam.width, 3), dtype=np.float32)


def _bbox(cam_w: int, cam_h: int, lo, hi, pad=2.0):
    x0 = int(max(np.floor(lo[0] - pad), 0))
    x1 = int(min(np.ceil(hi[0] + pad), cam_w))
    y0 = int(max(np.floor(lo[1] - pad), 0))
    y1 = int(min(np.ceil(hi[1] + pad), cam_h))
    return x0, x1, y0, y1


def add_disc(canvas: np.ndarray, c_px, r_px: float, color) -> None:
    h, w, _ = canvas.shape
    x0, x1, y0, y1 = _bbox(w, h, (c_px[0] - r_px, c_px[1] - r_px), (c_px[0] + r_px, c_px[1] + r_px))
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1) + 0.5
    ys = np.arange(y0, y1) + 0.5
    d = np.hypot(xs[None, :] - c_px[0], ys[:, None] - c_px[1])
    cov = np.clip(r_px - d + 0.5, 0.0, 1.0).astype(np.float32)
    canvas[y0:y1, x0:x1, :] += cov[..., None] * np.asarray(color, dtype=np.float32)


def add_segment(canvas: np.ndarray, p0, p1, half_width_px: float, color) -> None:
    h, w, _ = canvas.shape
    lo = (min(p0[0], p1[0]) - half_width_px, min(p0[1], p1[1]) - half_width_px)
    hi = (max(p0[0], p1[0]) + half_width_px, max(p0[1], p1[1]) + half_width_px)
    x0, x1, y0, y1 = _bbox(w, h, lo, hi)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1) + 0.5
    ys = np.arange(y0, y1) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    p0 = np.asarray(p0, float)
    d = np.asarray(p1, float) - p0
    L2 = float(d @ d)
    u = np.clip(((gx - p0[0]) * d[0] + (gy - p0[1]) * d[1]) / max(L2, 1e-12), 0.0, 1.0)
    dist = np.hypot(gx - (p0[0] + u * d[0]), gy - (p0[1] + u * d[1]))
    cov = np.clip(half_width_px - dist + 0.5, 0.0, 1.0).astype(np.float32)
    canvas[y0:y1, x0:x1, :] += cov[..., None] * np.asarray(color, dtype=np.float32)


def to_uint8(canvas: np.ndarray, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    img = canvas
    if noise_std > 0.0:
        assert rng is not None
        img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
