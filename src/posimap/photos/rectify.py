"""A tilted photograph as if it had been taken straight down.

Every cell of a north-up grid on the seabed is traced back through the water surface and the lens to its pixel. Cells
seen too obliquely or too coarsely are left out: at the far edge of a photograph tilted by 40 degrees one pixel covers
three times the seabed of a pixel below the drone, and the water path is longer.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from affine import Affine

from .camera import Camera


@dataclass
class Straightened:
    """A north-up picture of the seabed with the quality of the view in every cell."""

    image: np.ndarray  # (H, W, bands)
    valid: np.ndarray  # seen, not too obliquely and not too coarsely
    view: np.ndarray  # angle from the vertical in air, degrees
    stretch: np.ndarray  # ground size of a photo pixel relative to one straight below
    transform: Affine

    @property
    def weight(self) -> np.ndarray:
        """1 straight below, falling with the angle and with lost detail; 0 where not valid."""
        return np.where(self.valid, np.cos(np.radians(self.view)) ** 2 / np.maximum(self.stretch, 1), 0).astype(
            np.float32
        )


def footprint(
    camera: Camera, level: float = 0.0, max_view: float = 60.0, n: int = 33
) -> tuple[float, float, float, float]:
    """West, south, east, north of the usable part of a photograph on the level ``level``."""
    w, h = camera.lens.width, camera.lens.height
    uv = np.stack(np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n)), -1).reshape(-1, 2)
    view = np.degrees(np.arccos(np.clip(-camera.rays(uv)[:, 2], -1, 1)))
    P = camera.ground(uv, level)[view <= max_view]
    if not len(P):
        raise ValueError(f"the photograph shows nothing within {max_view} degrees of the vertical")
    return P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()


def tables(
    camera: Camera,
    transform: Affine,
    shape: tuple[int, int],
    surface=0.0,
    step: int = 8,
    max_view=60.0,
    max_stretch=2.5,
):
    """Pixel (u, v), view angle, stretch and validity for every cell of a grid.

    ``surface`` is the level z of the ground: a number, or a function of east and north arrays. The mapping is smooth,
    so it is computed on every ``step``-th cell and interpolated.
    """
    h, w = shape
    cols, rows = np.arange(0, w + step, step), np.arange(0, h + step, step)
    C, R = np.meshgrid(cols, rows)
    E, N = transform.c + transform.a * (C + 0.5), transform.f + transform.e * (R + 0.5)
    Z = surface(E, N) if callable(surface) else np.full(E.shape, float(surface))
    uv, view, front = camera.project(np.c_[E.ravel(), N.ravel(), np.ravel(Z)])
    u, v, view = uv[:, 0].reshape(E.shape), uv[:, 1].reshape(E.shape), np.degrees(view).reshape(E.shape)
    area = np.abs(np.gradient(u, axis=1) * np.gradient(v, axis=0) - np.gradient(v, axis=1) * np.gradient(u, axis=0))
    below = camera.pixel_size(float(np.median(Z)))
    stretch = transform.a * step / np.sqrt(np.maximum(area, 1e-9)) / below
    good = front.reshape(E.shape) & (view <= max_view) & (stretch <= max_stretch)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) / step, np.arange(h, dtype=np.float32) / step)

    def fine(a):
        return cv2.remap(np.asarray(a, np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    U, V = fine(u), fine(v)
    inside = (U >= 0) & (V >= 0) & (U <= camera.lens.width - 1) & (V <= camera.lens.height - 1)
    return U, V, fine(view), fine(stretch), (fine(good) > 0.5) & inside


def straighten(
    image: np.ndarray,
    camera: Camera,
    res: float,
    surface=0.0,
    *,
    bounds=None,
    max_view: float = 60.0,
    max_stretch: float = 2.5,
) -> Straightened:
    """Lay a photograph on a north-up grid of ``res`` metres. ``image`` may be a reduced copy of the photograph."""
    cam = Camera(camera.lens.scaled(image.shape[1]), camera.centre, camera.R)
    level = float(surface) if not callable(surface) else 0.0
    w, s, e, n = bounds or footprint(cam, level, max_view)
    x0, y1 = np.floor(w / res) * res, np.ceil(n / res) * res
    shape = int(np.ceil((y1 - s) / res)), int(np.ceil((e - x0) / res))
    transform = Affine(res, 0, x0, 0, -res, y1)
    U, V, view, stretch, valid = tables(cam, transform, shape, surface, max_view=max_view, max_stretch=max_stretch)
    ratio = res / cam.pixel_size(level)
    src = cv2.GaussianBlur(image, (0, 0), 0.45 * ratio) if ratio > 1.3 else image  # no aliasing when shrinking
    out = cv2.remap(src, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out[~valid] = 0
    return Straightened(out, valid, view, stretch, transform)
