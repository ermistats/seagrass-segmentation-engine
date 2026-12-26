r"""Which photograph shows a place, and seams that do not show.

A place is best seen from straight above, so it is given to the photograph whose centre is nearest. With the distances
:math:`d_k` from the place to the centres, and :math:`e_k` to the edge of photograph k, the weights are

.. math::  w_k = \exp\!\Big(-\frac{d_k - \min_j d_j}{F}\Big)\;\mathrm{clip}\Big(\frac{e_k}{E},\ 0.02,\ 1\Big).

Inside its territory the nearest photograph stands alone and stays sharp; along the border two photographs change over
within a few times F. Glare counts as distance: with a weight :math:`q_k` from 0 (glare) to 1 (clear),
:math:`d_k` becomes :math:`d_k + G (1 - q_k)`, so another photograph takes over unless none sees the place.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp
from rasterio.windows import Window

from .adjust import Placement

FEATHER = 2.0  # F, metres
EDGE = 3.0  # E, metres: photographs fade out towards their edges, where the view is most oblique
GLARE = 60.0  # G, metres; about half the width of a photograph
LEAST = 0.02  # weight that remains at the very edge or in full glare, so that no place is left empty
TILE = 2048


@dataclass(frozen=True)
class Grid:
    """North-up pixels of a mosaic."""

    west: float
    north: float
    width: int
    height: int
    res: float

    @classmethod
    def around(cls, placements: list[Placement], res: float) -> Grid:
        """The smallest grid that holds all photographs, with corners on multiples of the pixel."""
        c = np.concatenate([p.corners for p in placements])
        west, south = np.floor(c.min(0) / res)
        east, north = np.ceil(c.max(0) / res)
        return cls(west * res, north * res, int(east - west), int(north - south), res)

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.west, 0, -self.res, self.north)


def quality(sharpness: float, glare: float) -> float:
    """Sharpness (variance of the Laplacian) times the share of the photograph that is not burnt out."""
    return sharpness * (1 - min(glare, 0.5))


def choose(placements: list[Placement], same_place: float = 8.0) -> list[int]:
    """The best photograph of every place: numbers into ``placements``, in their order.

    Several shots from one position show the same seabed under different waves; blending them would blur it. Going from
    the best photograph to the worst, each is kept if none has been kept within ``same_place`` metres.
    """
    at = np.array([p.centre for p in placements])
    kept: list[int] = []
    for k in sorted(range(len(at)), key=lambda k: -quality(placements[k].photo.sharpness, placements[k].photo.glare)):
        if not kept or np.hypot(*(at[kept] - at[k]).T).min() >= same_place:
            kept.append(k)
    return sorted(kept)


def blend(
    placements: list[Placement],
    source: Callable[[int], tuple[np.ndarray, np.ndarray | None]],
    out: str | Path,
    crs,
    res: float,
    *,
    workers: int = 4,
    log=lambda *_: None,
) -> tuple[Grid, dict]:
    """Draw the mosaic as a GeoTIFF with red, green, blue and alpha.

    ``source(k)`` returns photograph k as RGB and its weights (0 to 1) or None, both at any size; it is called from
    several threads. The mosaic is made in tiles, so its size is limited by the disk and not by the memory. Returns the
    grid and how the area is covered: the share seen by one, two and more photographs, and the share by kind of
    placement.
    """
    grid = Grid.around(placements, res)
    boxes = [(*p.corners.min(0), *p.corners.max(0)) for p in placements]
    tiles = [
        Window(c, r, min(TILE, grid.width - c), min(TILE, grid.height - r))
        for r in range(0, grid.height, TILE)
        for c in range(0, grid.width, TILE)
    ]
    options = dict(driver="GTiff", width=grid.width, height=grid.height, count=4, dtype="uint8", crs=crs)
    options.update(transform=grid.transform, compress="deflate", predictor=2, bigtiff="if_safer")
    if min(grid.width, grid.height) >= 256:
        options.update(tiled=True, blockxsize=256, blockysize=256)
    out = Path(out)
    part = out.with_name(out.stem + ".part.tif")
    seen, nearest = np.zeros(len(placements) + 1, np.int64), np.zeros(len(placements), np.int64)
    try:
        with rasterio.open(part, "w", **options) as dst, ThreadPoolExecutor(workers) as pool:
            dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
            for start in range(0, len(tiles), workers):  # in groups, so that finished tiles do not pile up
                group = tiles[start : start + workers]
                for window, tile in zip(group, pool.map(lambda w: _tile(w, grid, placements, boxes, source), group)):
                    if tile is not None:
                        image, count, owner = tile
                        dst.write(image, window=window)
                        seen += np.bincount(count.ravel(), minlength=len(seen))
                        nearest += np.bincount(owner[count > 0], minlength=len(nearest))
                log(f"mosaic: {min(start + workers, len(tiles))} of {len(tiles)} tiles")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
    area = max(int(seen[1:].sum()), 1)
    by_kind = {h: 0 for h in ("points", "seabed", "position")}
    for p, m in zip(placements, nearest):
        by_kind[p.how] = by_kind.get(p.how, 0) + int(m)
    cover = dict(
        area_ha=round(area * res**2 / 1e4, 3),
        seen_by=dict(one=seen[1] / area, two=seen[2:3].sum() / area, more=seen[3:].sum() / area),
        area_placed_by={h: m / area for h, m in by_kind.items()},
    )
    return grid, cover


def _draw(image: np.ndarray, to_uv: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Image, of any size, in a part of the mosaic; ``to_uv`` takes the pixels of that part to image coordinates."""
    h, w = image.shape[:2]
    M = np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1]]) @ to_uv
    return cv2.warpPerspective(
        image, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )


def _tile(window: Window, grid: Grid, placements, boxes, source):
    """One tile: (RGBA, number of photographs that see each pixel, number of the nearest), or None if empty."""
    res, w, h = grid.res, window.width, window.height
    west, north = grid.west + window.col_off * res, grid.north - window.row_off * res
    total, weights = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    best, owner = np.full((h, w), np.inf, np.float32), np.zeros((h, w), np.int32)
    count = np.zeros((h, w), np.int32)
    for k, (p, (x0, y0, x1, y1)) in enumerate(zip(placements, boxes)):
        c0, c1 = max(0, int((x0 - west) / res) - 1), min(w, int((x1 - west) / res) + 2)
        r0, r1 = max(0, int((north - y1) / res) - 1), min(h, int((north - y0) / res) + 2)
        if c1 <= c0 or r1 <= r0:
            continue
        # pixel of this part of the tile -> image coordinates of the photograph
        ox, oy = p.origin
        place = np.array([[res, 0, west + (c0 + 0.5) * res - ox], [0, -res, north - (r0 + 0.5) * res - oy], [0, 0, 1]])
        to_uv = np.linalg.inv(p.matrix) @ place
        col, row = np.arange(c1 - c0), np.arange(r1 - r0)[:, None]
        u, v, d = (m[0] * col + m[1] * row + m[2] for m in to_uv)
        u, v = u / d, v / d
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        if not inside.any():
            continue
        image, clear = source(k)
        size = c1 - c0, r1 - r0
        piece = _draw(image, to_uv, size)
        cx, cy = p.centre
        far = np.hypot(west + (col + c0 + 0.5) * res - cx, north - (row + r0 + 0.5) * res - cy).astype(np.float32)
        across, down = p.size
        edge = np.minimum(np.minimum(u, 1 - u) * across, np.minimum(v, 1 - v) * down)
        share = np.clip(edge / EDGE, LEAST, 1).astype(np.float32)
        if clear is not None:
            q = np.clip(_draw(clear.astype(np.float32), to_uv, size), 0, 1)
            far += GLARE * (1 - q)
            share *= np.maximum(q, LEAST)
        s = slice(r0, r1), slice(c0, c1)
        was = best[s]
        now = np.where(inside, np.minimum(was, far), was)
        # the weights so far refer to the old smallest distance: bring them to the new one
        seen = inside & np.isfinite(was)
        change = np.ones_like(was)
        change[seen] = np.exp((now[seen] - was[seen]) / FEATHER)
        weight = np.zeros_like(was)
        weight[inside] = np.exp((now[inside] - far[inside]) / FEATHER) * share[inside]
        total[s] = total[s] * change[..., None] + weight[..., None] * piece
        weights[s] = weights[s] * change + weight
        owner[s][inside & (far < was)] = k
        best[s] = now
        count[s] += inside
    if not count.any():
        return None
    rgb = np.clip(total / np.maximum(weights, 1e-6)[..., None] + 0.5, 0, 255).astype(np.uint8)
    rgb[count == 0] = 0
    return np.concatenate([np.moveaxis(rgb, -1, 0), np.where(count > 0, 255, 0).astype(np.uint8)[None]]), count, owner
