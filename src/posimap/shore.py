"""Water and land of a scene, and the distance from the shoreline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import rasterio.transform
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as reproject

from .raster import Scene


def polygons_mask(path: str | Path, scene: Scene) -> np.ndarray:
    """True inside the polygons of a GeoJSON file (longitude and latitude, or the CRS of the scene)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["features"] if data.get("type") == "FeatureCollection" else [data]
    geoms = [shape(f.get("geometry", f)) for f in items]
    crs = (data.get("crs") or {}).get("properties", {}).get("name", "EPSG:4326")
    if scene.crs is not None and scene.crs.to_string() != crs:
        t = Transformer.from_crs(crs, scene.crs, always_xy=True).transform
        geoms = [reproject(t, g) for g in geoms]
    h, w = scene.shape
    x0, y1, x1, y0 = rasterio.transform.array_bounds(h, w, scene.transform)
    frame = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)).buffer(50)
    mask = np.zeros((h, w), np.uint8)
    for g in geoms:
        g = g.intersection(frame)
        for p in getattr(g, "geoms", [g]):
            if p.is_empty or p.geom_type != "Polygon":
                continue
            rings = [
                np.round([scene.colrow(*q[:2]) for q in r.coords]).astype(np.int32) for r in (p.exterior, *p.interiors)
            ]
            cv2.fillPoly(mask, rings, 1)
    return mask > 0


def clean_land(
    land: np.ndarray, valid: np.ndarray, res: float, min_land: float = 40, min_water: float = 400
) -> np.ndarray:
    """Land mask without specks: patches below ``min_land`` m2 become water, ponds below ``min_water`` m2 land."""
    m = (land & valid).astype(np.uint8)
    for value, limit in ((1, min_land), (0, min_water)):
        part = ((m == value) & valid).astype(np.uint8)
        _, lab, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=4)
        small = stats[:, 4] * res * res < limit
        small[0] = False
        m[small[lab]] = 1 - value
    return (m > 0) & valid


def distance(land: np.ndarray, res: float) -> np.ndarray:
    """Metres from the nearest land pixel (infinite where the scene has no land)."""
    if not land.any():
        return np.full(land.shape, np.inf, np.float32)
    return cv2.distanceTransform((~land).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
