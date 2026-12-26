"""Analysis grid: a north-up UTM raster aligned with the Sentinel-2 pixel lattice."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from affine import Affine
from pyproj import Transformer

__all__ = ["Grid", "utm_epsg", "lonlat_to_xy", "xy_to_lonlat"]


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the UTM zone that Sentinel-2 uses for a position.

    Follows the MGRS exceptions for south-west Norway (zone 32V) and Svalbard (31X to 37X).
    """
    if not (-180.0 <= lon <= 180.0 and -80.0 <= lat <= 84.0):
        raise ValueError(f"position outside the UTM domain: lon={lon}, lat={lat}")
    zone = min(int((lon + 180.0) // 6.0) + 1, 60)
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        zone = 32
    elif lat >= 72.0 and 0.0 <= lon < 42.0:
        zone = 31 if lon < 9 else 33 if lon < 21 else 35 if lon < 33 else 37
    return (32600 if lat >= 0 else 32700) + zone


def lonlat_to_xy(lon, lat, epsg: int):
    """Longitude and latitude (WGS 84) to easting and northing in ``epsg``."""
    return Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)


def xy_to_lonlat(x, y, epsg: int):
    """Easting and northing in ``epsg`` to longitude and latitude (WGS 84)."""
    return Transformer.from_crs(epsg, 4326, always_xy=True).transform(x, y)


@dataclass(frozen=True)
class Grid:
    """North-up raster grid.

    ``x0`` and ``y0`` are the easting of the left edge and the northing of the top edge. Edges are
    multiples of 20 m by default, so that 10 m and 20 m Sentinel-2 bands of the same UTM zone are
    read without resampling.
    """

    epsg: int
    x0: float
    y0: float
    width: int
    height: int
    res: float = 10.0

    @classmethod
    def from_bounds(cls, bounds, epsg: int, res: float = 10.0, margin: float = 0.0, snap: float = 20.0):
        """Smallest snapped grid that holds ``bounds = (xmin, ymin, xmax, ymax)`` plus ``margin`` metres."""
        xmin, ymin, xmax, ymax = bounds
        if not (xmax > xmin and ymax > ymin):
            raise ValueError(f"empty bounds: {bounds}")
        x0 = math.floor((xmin - margin) / snap) * snap
        y0 = math.ceil((ymax + margin) / snap) * snap
        x1 = math.ceil((xmax + margin) / snap) * snap
        y1 = math.floor((ymin - margin) / snap) * snap
        return cls(epsg, float(x0), float(y0), round((x1 - x0) / res), round((y0 - y1) / res), res)

    @classmethod
    def from_bbox(cls, bbox, epsg: int | None = None, res: float = 10.0, margin: float = 0.0):
        """Grid for ``bbox = (west, south, east, north)`` in degrees; the UTM zone of its centre by default."""
        w, s, e, n = bbox
        if not (e > w and n > s):
            raise ValueError(f"bbox must be (west, south, east, north): {bbox}")
        epsg = epsg or utm_epsg((w + e) / 2, (s + n) / 2)
        t = np.linspace(0.0, 1.0, 21)
        lon = np.concatenate([w + t * (e - w), w + t * (e - w), np.full(21, w), np.full(21, e)])
        lat = np.concatenate([np.full(21, s), np.full(21, n), s + t * (n - s), s + t * (n - s)])
        x, y = lonlat_to_xy(lon, lat, epsg)
        return cls.from_bounds((x.min(), y.min(), x.max(), y.max()), epsg, res, margin)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in metres."""
        return self.x0, self.y0 - self.height * self.res, self.x0 + self.width * self.res, self.y0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in degrees that holds the whole grid."""
        xmin, ymin, xmax, ymax = self.bounds
        t = np.linspace(0.0, 1.0, 21)
        x = np.concatenate([xmin + t * (xmax - xmin)] * 2 + [np.full(21, xmin), np.full(21, xmax)])
        y = np.concatenate([np.full(21, ymin), np.full(21, ymax)] + [ymin + t * (ymax - ymin)] * 2)
        lon, lat = xy_to_lonlat(x, y, self.epsg)
        return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())

    @property
    def key(self) -> str:
        """Short text that names the grid, used for cache files."""
        return f"{self.epsg}_{self.x0:.0f}_{self.y0:.0f}_{self.width}x{self.height}_{self.res:g}"

    def rowcol(self, x, y):
        """Row and column of the cells that hold the positions; may lie outside the grid."""
        col = np.floor((np.asarray(x, float) - self.x0) / self.res).astype(int)
        row = np.floor((self.y0 - np.asarray(y, float)) / self.res).astype(int)
        return row, col

    def contains(self, row, col):
        return (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)

    def centres(self):
        """Eastings (width) and northings (height) of the cell centres."""
        x = self.x0 + (np.arange(self.width) + 0.5) * self.res
        y = self.y0 - (np.arange(self.height) + 0.5) * self.res
        return x, y
