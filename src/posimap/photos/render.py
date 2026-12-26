"""A mosaic from cameras solved in 3-D (``bundle``): tilted photographs, land above and seabed below the sea surface.

Each photograph is traced to the ground cell by cell (``rectify``). The photograph with the best view fills a place:
near the vertical, fine, free of glare. Exposures are evened out from what neighbouring photographs share, and the
seams are blended in bands of different width, broad for colour and narrow for detail.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window

from .camera import Camera
from .glare import to_linear, to_srgb
from .rectify import footprint, straighten

TILE = 1024
LEVELS = 5


class Surface:
    """Height of land and seabed as a smooth function of east and north, from scattered points."""

    def __init__(self, points: np.ndarray, cell: float = 4.0, smooth: float = 1.5, fallback: float = -4.0):
        P = points[np.isfinite(points).all(1)]
        if len(P) == 0:
            P = np.array([[0.0, 0.0, fallback]])
        self.cell = cell
        self.west, self.north = P[:, 0].min() - 10 * cell, P[:, 1].max() + 10 * cell
        c = ((P[:, 0] - self.west) / cell).astype(int)
        r = ((self.north - P[:, 1]) / cell).astype(int)
        shape = r.max() + 11, c.max() + 11
        key = r * shape[1] + c
        order = np.lexsort((P[:, 2], key))
        k, start, n = np.unique(key[order], return_index=True, return_counts=True)
        z, m = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        z.flat[k] = P[order, 2][start + n // 2]  # median of the cell
        m.flat[k] = np.minimum(n, 5)
        a, b = cv2.GaussianBlur(z * m, (0, 0), smooth), cv2.GaussianBlur(m, (0, 0), smooth)
        wide = 8 * smooth  # far from every point: a much broader mean, then the fallback
        c2, d2 = cv2.GaussianBlur(z * m, (0, 0), wide), cv2.GaussianBlur(m, (0, 0), wide)
        far = (c2 + 1e-4 * fallback) / (d2 + 1e-4)
        self.z = ((a + 0.02 * far) / (b + 0.02)).astype(np.float32)

    def __call__(self, east, north) -> np.ndarray:
        x = ((np.asarray(east) - self.west) / self.cell - 0.5).astype(np.float32)
        y = ((self.north - np.asarray(north)) / self.cell - 0.5).astype(np.float32)
        return cv2.remap(self.z, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)


def even_exposure(
    images: list[np.ndarray], cameras: list[Camera], surface, res: float = 1.0, max_view: float = 45.0
) -> np.ndarray:
    """Factor for red, green and blue of every photograph in linear light (N, 3), so that neighbours agree.

    Medians of the logarithmic ratios in the overlaps, solved by least squares; the mean factor is 1.
    """
    small = [straighten(cv2.resize(i, (768, round(768 * i.shape[0] / i.shape[1]))), c, res, surface, max_view=max_view)
             for i, c in zip(images, cameras)]  # fmt: skip
    n = len(small)
    logs = [np.log(to_linear(s.image) + 0.002) for s in small]
    rows, values = [], []
    for a in range(n):
        for b in range(a + 1, n):
            ta, tb = small[a].transform, small[b].transform
            dc, dr = round((tb.c - ta.c) / res), round((ta.f - tb.f) / res)
            ha, wa = small[a].valid.shape
            hb, wb = small[b].valid.shape
            r0, r1, c0, c1 = max(0, dr), min(ha, dr + hb), max(0, dc), min(wa, dc + wb)
            if r1 - r0 < 5 or c1 - c0 < 5:
                continue
            A, B = (slice(r0, r1), slice(c0, c1)), (slice(r0 - dr, r1 - dr), slice(c0 - dc, c1 - dc))
            both = small[a].valid[A] & small[b].valid[B]
            if both.sum() < 60:
                continue
            rows.append((a, b, np.sqrt(min(both.sum(), 2000))))
            values.append(np.median(logs[b][B][both] - logs[a][A][both], 0))
    if not rows:
        return np.ones((n, 3))
    M = np.zeros((len(rows), n))
    for k, (a, b, w) in enumerate(rows):
        M[k, a], M[k, b] = w, -w
    y = np.array(values) * np.array([w for *_, w in rows])[:, None]

    def fit(target, pull):  # the pull holds photographs near the mean and keeps long chains from drifting
        A = np.vstack([M, np.eye(n) * pull])
        return np.linalg.lstsq(A, np.vstack([target, np.zeros((n, target.shape[1]))]), rcond=None)[0]

    # exposure differs a lot between photographs, white balance little: colour is held fifty times tighter
    common = y.mean(1, keepdims=True)
    x = fit(common, 2.0) + fit(y - common, 100.0)
    return np.exp(x - x.mean(0))


def draw(
    source: Callable[[int], tuple[np.ndarray, np.ndarray | None]],
    cameras: list[Camera],
    out: str | Path,
    crs,
    res: float,
    surface=0.0,
    *,
    factors: np.ndarray | None = None,
    max_view: float = 45.0,
    log=lambda *_: None,
) -> dict:
    """Write the mosaic as RGBA GeoTIFF and return its size and how many photographs filled it.

    ``source(k)`` returns photograph k (RGB, any size) and its weight per pixel or None, for example from
    :func:`posimap.photos.glare.clean`.
    """
    boxes = np.array([footprint(c, 0.0, max_view + 5) for c in cameras])
    west, north = np.floor(boxes[:, 0].min() / res) * res, np.ceil(boxes[:, 3].max() / res) * res
    width, height = int(np.ceil((boxes[:, 2].max() - west) / res)), int(np.ceil((north - boxes[:, 1].min()) / res))
    margin = 2 ** (LEVELS + 2)
    options = dict(driver="GTiff", width=width, height=height, count=4, dtype="uint8", crs=crs, compress="deflate")
    options.update(transform=Affine(res, 0, west, 0, -res, north), predictor=2, bigtiff="if_safer")
    if min(width, height) >= 256:
        options.update(tiled=True, blockxsize=256, blockysize=256)
    held: dict[int, tuple] = {}
    used, filled = set(), 0

    def photo(k):
        if k not in held:
            if len(held) >= 12:
                held.pop(next(iter(held)))
            held[k] = source(k)
        return held[k]

    with rasterio.open(out, "w", **options) as dst:
        for r in range(0, height, TILE):
            for c in range(0, width, TILE):
                h, w = min(TILE, height - r), min(TILE, width - c)
                x0, y1 = west + (c - margin) * res, north - (r - margin) * res
                x1, y0 = x0 + (w + 2 * margin) * res, y1 - (h + 2 * margin) * res
                near = np.flatnonzero((boxes[:, 0] < x1) & (boxes[:, 2] > x0) & (boxes[:, 1] < y1) & (boxes[:, 3] > y0))
                layers = []
                for k in near:
                    image, weight = photo(int(k))
                    bounds = (x0, y0, x1, y1)
                    s = straighten(image, cameras[k], res, surface, bounds=bounds, max_view=max_view)
                    if not s.valid.any():
                        continue
                    q = s.weight
                    if weight is not None:
                        q = q * straighten(weight, cameras[k], res, surface, bounds=bounds, max_view=max_view).image
                    light = to_linear(s.image) * (1 if factors is None else factors[k].astype(np.float32))
                    layers.append((int(k), light, s.valid, cv2.GaussianBlur(q, (0, 0), max(1.0 / res, 1))))
                if not layers:
                    continue
                score = np.stack([np.where(v, q + 1e-6, 0) for _, _, v, q in layers])
                best, seen = score.argmax(0), score.max(0) > 0
                tile = _bands([(light, valid, (best == n) & seen) for n, (_, light, valid, _) in enumerate(layers)])
                inner = slice(margin, margin + h), slice(margin, margin + w)
                used |= {layers[n][0] for n in np.unique(best[seen])}
                rgba = np.dstack([to_srgb(tile), np.where(seen, 255, 0).astype(np.uint8)])[inner]
                rgba[rgba[..., 3] == 0] = 0
                filled += int((rgba[..., 3] > 0).sum())
                dst.write(np.moveaxis(rgba, -1, 0), window=Window(c, r, w, h))
            log(f"row {min(r + TILE, height)} of {height}")
    return dict(width=width, height=height, photographs=len(used), filled_ha=filled * res * res / 1e4)


def _bands(layers) -> np.ndarray:
    """Blend pictures with their shares, coarse differences over wide seams and fine detail over narrow ones."""
    total, weight = None, None
    for image, valid, share in layers:
        image = _extend(image, valid)
        g, m = [image], [share.astype(np.float32)]
        for _ in range(LEVELS):
            g.append(cv2.pyrDown(g[-1]))
            m.append(cv2.pyrDown(m[-1]))
        lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1]) for i in range(LEVELS)] + [g[-1]]
        if total is None:
            total, weight = [np.zeros_like(q) for q in lap], [np.zeros_like(q) for q in m]
        for i in range(LEVELS + 1):
            total[i] += lap[i] * m[i][..., None]
            weight[i] += m[i]
    out = None
    for i in range(LEVELS, -1, -1):
        band = total[i] / np.maximum(weight[i], 1e-6)[..., None]
        out = band if out is None else cv2.pyrUp(out, dstsize=band.shape[1::-1]) + band
    return out


def _extend(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Continue a picture smoothly beyond its edge, so that the edge itself is no detail."""
    from .glare import fill

    return image if valid.all() else fill(image, ~valid).astype(np.float32)
