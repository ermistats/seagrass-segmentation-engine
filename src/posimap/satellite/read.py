"""Windowed reading of cloud-optimised GeoTIFF bands over HTTP."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from .grid import Grid
from .stac import USER_AGENT, Asset, Scene

__all__ = ["read_dn", "read_reflectance", "read_scl", "prefetch"]

log = logging.getLogger(__name__)

_GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_INGESTED_BYTES_AT_OPEN": "65536",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_USERAGENT": USER_AGENT,
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "900",
    "GDAL_HTTP_LOW_SPEED_TIME": "60",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "GDAL_CACHEMAX": 64_000_000,
    "GDAL_NUM_THREADS": "1",
}


def _source(href: str, attempt: int = 0) -> str:
    """GDAL name of a file. GDAL keeps the incomplete bytes of a broken transfer under the name of the
    file, so a repeated attempt needs another name; the server ignores the added parameter."""
    if not href.startswith(("http://", "https://")):
        return href
    return f"/vsicurl/{href}" + (f"{'&' if '?' in href else '?'}attempt={attempt}" if attempt else "")


def read_dn(asset: Asset, grid: Grid, categorical: bool = False, tries: int = 5) -> np.ndarray:
    """Stored numbers of one file on ``grid``; 0 where the file has no data.

    Files in the CRS of the grid are read through an aligned window (nearest cell, so a 20 m value is
    repeated in its four 10 m cells). Files in another CRS and 60 m bands are resampled: bilinear, or
    nearest for classes. A failed transfer is repeated up to ``tries`` times.
    """
    for k in range(tries):
        try:
            return _read(_source(asset.href, k), grid, categorical)
        except rasterio.errors.RasterioIOError:
            if k == tries - 1 or not _source(asset.href).startswith("/vsicurl/"):
                raise
            log.warning("transfer of %s failed, attempt %d of %d", asset.href.rsplit("/", 2)[-1], k + 2, tries)
            time.sleep(2.0**k)
    raise RuntimeError("unreachable")


def _read(name: str, grid: Grid, categorical: bool) -> np.ndarray:
    with rasterio.Env(**_GDAL), rasterio.open(name) as src:
        aligned = src.crs.to_epsg() == grid.epsg and src.res[0] <= 2 * grid.res
        if aligned:
            win = from_bounds(*grid.bounds, transform=src.transform)
            return src.read(1, window=win, boundless=True, fill_value=0, out_shape=grid.shape,
                            resampling=Resampling.nearest)  # fmt: skip
        how = Resampling.nearest if categorical else Resampling.bilinear
        with WarpedVRT(src, crs=f"EPSG:{grid.epsg}", transform=grid.transform, width=grid.width,
                       height=grid.height, resampling=how, src_nodata=0, nodata=0) as vrt:  # fmt: skip
            return vrt.read(1)


def _cached(asset: Asset, grid: Grid, cache: Path | None, categorical: bool) -> np.ndarray:
    if cache is None:
        return read_dn(asset, grid, categorical)
    name = hashlib.sha1(f"{asset.href}|{grid.key}".encode()).hexdigest()[:20]
    path = Path(cache) / f"{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return z["dn"]
    dn = read_dn(asset, grid, categorical)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
    np.savez_compressed(tmp, dn=dn)
    tmp.replace(path)
    return dn


def _mosaic(tiles: Sequence[Scene], band: str, grid: Grid, cache: Path | None):
    """First valid value over the tiles of one overpass, as reflectance (classes stay integers)."""
    out = None
    for t in tiles:
        if band not in t.assets:
            continue
        a = t.assets[band]
        dn = _cached(a, grid, cache, band == "scl")
        if band == "scl":
            val = dn.astype(np.uint8)
            out = val if out is None else np.where(out == 0, val, out)
            if (out != 0).all():
                break
        else:
            val = np.where(dn == 0, np.nan, dn.astype(np.float32) * a.scale + a.offset).astype(np.float32)
            out = val if out is None else np.where(np.isnan(out), val, out)
            if not np.isnan(out).any():
                break
    if out is None:
        raise KeyError(f"band {band!r} is missing in {[t.id for t in tiles]}")
    return out


def read_reflectance(tiles: Sequence[Scene], band: str, grid: Grid, cache: Path | None = None) -> np.ndarray:
    """Surface reflectance of one overpass on ``grid`` (float32, NaN = no data).

    Values over dark water can be slightly negative after the atmospheric correction. They are kept.
    """
    return _mosaic(tiles, band, grid, cache)


def read_scl(tiles: Sequence[Scene], grid: Grid, cache: Path | None = None) -> np.ndarray:
    """Scene classification of one overpass on ``grid`` (uint8, 0 = no data)."""
    return _mosaic(tiles, "scl", grid, cache)


def prefetch(jobs: Sequence[tuple[Sequence[Scene], str]], grid: Grid, cache: Path, workers: int = 5) -> int:
    """Read ``(tiles, band)`` jobs in parallel into the cache. Returns the number of jobs."""
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(lambda j: _mosaic(j[0], j[1], grid, cache).shape, jobs):
            pass
    return len(jobs)
