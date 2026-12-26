"""Reading mosaics onto a metric grid and writing georeferenced results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from .classes import COLOURS

#: Ground size of a pixel at which all drone models work, in metres.
RES = 0.25


@dataclass
class Scene:
    """An RGB image on a north-up metric grid."""

    rgb: np.ndarray  # (H, W, 3) uint8
    valid: np.ndarray  # (H, W) bool, True where the mosaic holds a photograph
    transform: Affine
    crs: CRS | None

    @property
    def shape(self) -> tuple[int, int]:
        return self.valid.shape

    @property
    def res(self) -> float:
        return float(self.transform.a)

    def xy(self, col: float, row: float) -> tuple[float, float]:
        """Map coordinates of the centre of a pixel."""
        t = self.transform
        return t.a * (col + 0.5) + t.b * (row + 0.5) + t.c, t.d * (col + 0.5) + t.e * (row + 0.5) + t.f

    def colrow(self, x: float, y: float) -> tuple[float, float]:
        """Pixel coordinates (column, row) of a map position."""
        t = ~self.transform
        c, r = t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f
        return c - 0.5, r - 0.5


def utm_crs(lon: float, lat: float) -> CRS:
    """UTM zone (WGS 84) of a position."""
    zone = int((lon + 180) // 6) % 60 + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def _target_grid(src, src_crs, src_transform, res: float):
    w, s, e, n = rasterio.transform.array_bounds(src.height, src.width, src_transform)
    crs = src_crs
    if crs is not None and not crs.is_projected:
        crs = utm_crs((w + e) / 2, (s + n) / 2)
        w, s, e, n = transform_bounds(src_crs, crs, w, s, e, n)
    x0, y0 = np.floor(w / res) * res, np.ceil(n / res) * res
    width, height = int(np.ceil((e - x0) / res)), int(np.ceil((y0 - s) / res))
    return crs, Affine(res, 0, x0, 0, -res, y0), width, height


def open_mosaic(
    path: str | Path,
    res: float = RES,
    *,
    grid: tuple[Affine, int, int] | None = None,
    src_transform: Affine | None = None,
    src_crs: CRS | str | None = None,
) -> Scene:
    """Read an RGB(A) mosaic, area-averaged to ``res`` metres.

    A mosaic in geographic coordinates is warped to its UTM zone. ``grid`` fixes the output grid as
    (transform, width, height). ``src_transform`` and ``src_crs`` replace missing georeferencing.
    """
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"{path}: an RGB image is needed, found {src.count} band(s)")
        crs_in = CRS.from_user_input(src_crs) if src_crs else src.crs
        tr_in = src_transform or src.transform
        if tr_in.is_identity:
            raise ValueError(f"{path}: no georeferencing; add a world file or pass src_transform")
        if grid is None:
            crs, tr, w, h = _target_grid(src, crs_in, tr_in, res)
        else:
            crs, (tr, w, h) = crs_in, grid
        crs_warp = crs or CRS.from_epsg(32631)  # any metric system serves when none is known
        alpha = next((i + 1 for i, c in enumerate(src.colorinterp) if c == ColorInterp.alpha), None)
        with WarpedVRT(
            src,
            src_crs=crs_in or crs_warp,
            src_transform=tr_in,
            crs=crs_warp,
            transform=tr,
            width=w,
            height=h,
            resampling=Resampling.average,
        ) as vrt:
            rgb = np.moveaxis(vrt.read((1, 2, 3)), 0, -1)
            seen = vrt.read(alpha) > 127 if alpha else np.ones((h, w), bool)
    if rgb.dtype != np.uint8:
        hi = np.percentile(rgb[rgb.any(2)], 99.9) if rgb.any() else 1
        rgb = np.clip(rgb.astype(np.float32) * 255 / max(hi, 1), 0, 255).astype(np.uint8)
    valid = seen & (rgb.astype(np.uint16).sum(2) > 25)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) > 0
    return Scene(rgb, valid, tr, crs)


def write_geotiff(path, bands, transform, crs, *, names=None, nodata=None, tags=None, colours=False) -> None:
    """Write one (H, W) or several (N, H, W) bands as a compressed, tiled GeoTIFF."""
    a = np.asarray(bands)
    a = a[None] if a.ndim == 2 else a
    if a.dtype == bool:
        a = a.astype(np.uint8)
    n, h, w = a.shape
    opts = dict(driver="GTiff", height=h, width=w, count=n, dtype=a.dtype, crs=crs, transform=transform)
    opts.update(compress="deflate", predictor=2 if a.dtype.kind in "ui" else 3)
    if min(h, w) >= 256:
        opts.update(tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", nodata=nodata, **opts) as dst:
        dst.write(a)
        for i, name in enumerate(names or (), 1):
            dst.set_band_description(i, name)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
        if colours:
            dst.write_colormap(1, {0: (0, 0, 0, 0), **{k: (*v, 255) for k, v in COLOURS.items()}})
