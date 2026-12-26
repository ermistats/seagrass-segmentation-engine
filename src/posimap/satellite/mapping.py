"""Canopy and visibility map of any coastal area from Sentinel-2."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry

from .composite import Composite, SceneStats, build_composite
from .features import feature_stack
from .grid import Grid, utm_epsg
from .model import SatelliteModel, load_model
from .stac import group_acquisitions, search_scenes

__all__ = ["MapResult", "map_area", "predict_composite", "write_geotiff"]

log = logging.getLogger(__name__)

#: Largest window in cells (about 50 x 50 km). Larger areas have to be split.
MAX_CELLS = 25_000_000


@dataclass
class MapResult:
    """Result of :func:`map_area`; rasters share ``grid`` and are NaN outside water."""

    grid: Grid
    canopy: np.ndarray  #: canopy share of the visible seabed, 0..1
    visible: np.ndarray  #: visible share of the seabed, 0..1
    count: np.ndarray  #: number of overpasses in the median
    scenes: list[SceneStats]
    path: Path | None = None

    def area_ha(self, visible_threshold: float = 0.5) -> dict[str, float]:
        """Water, visible seabed and canopy in hectares (canopy = sum of canopy share x visible share)."""
        cell = self.grid.res**2 / 1e4
        k = self.visible >= visible_threshold
        return {
            "water": float(np.isfinite(self.visible).sum() * cell), "visible": float(k.sum() * cell),
            "canopy": float(np.nansum(np.where(k, self.canopy * self.visible, 0.0)) * cell),
        }  # fmt: skip


def predict_composite(comp: Composite, model: SatelliteModel) -> tuple[np.ndarray, np.ndarray]:
    """Canopy share and visible share of every water cell of a composite."""
    feats = feature_stack(comp, model.features)
    ok = np.isfinite(feats[model.features[0]])
    canopy, visible = (np.full(comp.grid.shape, np.nan, np.float32) for _ in range(2))
    if ok.any():
        canopy[ok], visible[ok] = model.predict({k: v[ok] for k, v in feats.items()})
    return canopy, visible


def _geometry(area) -> tuple[BaseGeometry, bool]:
    """Shapely geometry in degrees, and whether it is more than a rectangle."""
    if isinstance(area, BaseGeometry):
        return area, True
    if isinstance(area, dict):
        return shape(area.get("geometry", area)), True
    w, s, e, n = (float(v) for v in area)
    if not (e > w and n > s):
        raise ValueError("bbox must be (west, south, east, north) in degrees")
    return box(w, s, e, n), False


def map_area(
    bbox_or_geometry: Sequence[float] | dict | BaseGeometry,
    start: str,
    end: str,
    out: str | Path | None = None,
    *,
    model: SatelliteModel | None = None,
    months: Iterable[int] | None = None,
    n_scenes: int = 8,
    max_glint: float = 0.015,
    max_cloud: float = 20.0,
    max_land_distance: float | None = None,
    mask_hidden: bool = True,
    margin: float = 1500.0,
    cache: str | Path | None = None,
    workers: int = 5,
) -> MapResult:
    """Map canopy share and visibility of an area and write them as GeoTIFF.

    Parameters
    ----------
    bbox_or_geometry
        ``(west, south, east, north)`` in degrees, or a shapely geometry or GeoJSON object in WGS 84.
    start, end
        First and last date (YYYY-MM-DD). ``months`` can restrict the period to a calm season.
    out
        Path of the GeoTIFF. Bands: canopy share, visible share, number of overpasses.
    n_scenes, max_glint, max_cloud
        Number of overpasses in the median, limit of the near infrared over water (90th percentile),
        and limit of the cloud cover of the tile in per cent.
    max_land_distance
        Leave out water farther than this from land, in metres.
    mask_hidden
        Set the canopy share to no data where the seabed is not visible.
    margin
        Extra border read around the area, in metres, for deep water and for the context features.
    cache
        Folder for the downloaded windows. Without it nothing is kept.
    """
    geom, clip = _geometry(bbox_or_geometry)
    w, s, e, n = geom.bounds
    epsg = utm_epsg((w + e) / 2, (s + n) / 2)
    target = Grid.from_bbox((w, s, e, n), epsg)
    grid = Grid.from_bounds(target.bounds, epsg, margin=margin)
    if grid.width * grid.height > MAX_CELLS:
        raise ValueError(f"the area is too large for one window ({grid.width} x {grid.height} cells), split it")
    model = model or load_model()
    scenes = search_scenes(grid.bbox, start, end, max_cloud=max_cloud, months=months)
    acquisitions = group_acquisitions(scenes, grid)
    log.info("%d scenes, %d overpasses", len(scenes), len(acquisitions))
    comp = build_composite(
        acquisitions, grid, bands=model.bands, n_scenes=n_scenes, max_glint=max_glint,
        cache=None if cache is None else Path(cache), workers=workers,
    )  # fmt: skip
    canopy, visible = predict_composite(comp, model)
    count = comp.count.copy()
    if max_land_distance is not None:
        far = comp.land_distance > max_land_distance
        canopy[far] = visible[far] = np.nan
    if mask_hidden:
        canopy[~(visible >= model.visible_threshold)] = np.nan
    if clip:
        g = transform_geom("EPSG:4326", f"EPSG:{epsg}", mapping(geom))
        outside = geometry_mask([g], grid.shape, grid.transform, all_touched=True)
        canopy[outside] = visible[outside] = np.nan
        count[outside] = 0
    r, c = round((grid.y0 - target.y0) / grid.res), round((target.x0 - grid.x0) / grid.res)
    cut = np.s_[r : r + target.height, c : c + target.width]
    res = MapResult(target, canopy[cut], visible[cut], count[cut], comp.scenes)
    if out is not None:
        res.path = write_geotiff(res, out, model)
    return res


def write_geotiff(res: MapResult, path: str | Path, model: SatelliteModel | None = None) -> Path:
    """Write a :class:`MapResult` with named bands; the overpasses and the model hash go into the tags."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = res.grid.shape
    prof = {
        "driver": "GTiff", "height": h, "width": w, "count": 3, "dtype": "float32", "nodata": np.nan,
        "crs": f"EPSG:{res.grid.epsg}", "transform": res.grid.transform, "compress": "deflate",
        "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256,
    }  # fmt: skip
    with rasterio.open(path, "w", **prof) as d:
        for i, (name, a) in enumerate(
            (("canopy_share", res.canopy), ("visible_share", res.visible), ("n_scenes", res.count)), 1
        ):
            d.write(a.astype(np.float32), i)
            d.set_band_description(i, name)
        tags = {"scenes": ",".join(s.id for s in res.scenes), "source": "Copernicus Sentinel-2 L2A"}
        if model is not None and model.info.get("sha256"):
            tags["model_sha256"] = model.info["sha256"]
        d.update_tags(**tags)
    return path
