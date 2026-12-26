"""Synthetic Sentinel-2 scenes on disk, so that the whole chain runs without a network."""

import numpy as np
import pytest
import rasterio

from posimap.satellite.grid import Grid
from posimap.satellite.stac import Asset, Scene

EPSG = 32635
TILE = Grid(EPSG, 500000.0, 4180000.0, 240, 200)


def seabed(grid=TILE):
    """Depth, canopy share and land of an invented coast: land in the west, a canopy patch pattern."""
    x, y = grid.centres()
    xx, yy = np.meshgrid(x, y)
    off = xx - 500400.0
    land = off < 0
    depth = np.clip(off / 40.0, 0.3, 60.0)
    canopy = ((np.sin(xx / 90.0) + np.cos(yy / 70.0)) > 0.2) & ~land
    return depth, canopy.astype(float), land


def reflectance(grid=TILE, seed=0, glint=0.0, haze=0.0):
    """Reflectance of the bands over the invented coast for one overpass."""
    rng = np.random.default_rng(seed)
    depth, canopy, land = seabed(grid)
    k = {"blue": 0.045, "green": 0.075, "red": 0.42}
    sand = {"blue": 0.10, "green": 0.14, "red": 0.16}
    plant = {"blue": 0.015, "green": 0.025, "red": 0.02}
    deep = {"blue": 0.012, "green": 0.006, "red": 0.002}
    waves = glint * rng.random(grid.shape)
    out = {}
    for b in k:
        bottom = canopy * plant[b] + (1 - canopy) * sand[b]
        w = deep[b] + (bottom - deep[b]) * np.exp(-2 * k[b] * depth)
        out[b] = np.where(land, 0.12, w + haze + 0.9 * waves) + rng.normal(0, 4e-4, grid.shape)
    out["nir"] = np.where(land, 0.25, 0.001 + haze / 2 + waves) + rng.normal(0, 2e-4, grid.shape)
    out["scl"] = np.where(land, 5, 6)
    return out


def write_band(path, a, grid, dtype="uint16"):
    prof = {"driver": "GTiff", "width": grid.width, "height": grid.height, "count": 1, "dtype": dtype,
            "crs": f"EPSG:{grid.epsg}", "transform": grid.transform, "nodata": 0}  # fmt: skip
    with rasterio.open(path, "w", **prof) as d:
        d.write(a.astype(dtype), 1)


def make_scene(folder, day, grid=TILE, cloud_box=None, **kw):
    r = reflectance(grid, **kw)
    scl = r.pop("scl")
    if cloud_box is not None:
        scl[cloud_box] = 9
        for b in r:
            r[b][cloud_box] = 0.6
    assets = {}
    for b, v in r.items():
        path = folder / f"{day}_{b}.tif"
        write_band(path, np.clip(np.round((v + 0.1) * 1e4), 1, 65535), grid)
        assets[b] = Asset(str(path), 1e-4, -0.1, 10.0, grid.bounds)
    path = folder / f"{day}_scl.tif"
    write_band(path, scl, grid, "uint8")
    assets["scl"] = Asset(str(path), 1.0, 0.0, 20.0, grid.bounds)
    return Scene(f"S2X_{day}", f"{day}T09:00:00Z", grid.epsg, 1.0, 40.0, "05.11", "test", day, assets)


@pytest.fixture(scope="session")
def scenes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scenes")
    return [
        make_scene(folder, "2025-10-01", seed=1, glint=0.002, haze=0.004),
        make_scene(folder, "2025-10-11", seed=2, glint=0.004, haze=0.010, cloud_box=np.s_[20:60, 120:170]),
        make_scene(folder, "2025-10-21", seed=3, glint=0.001, haze=0.000),
        make_scene(folder, "2025-07-01", seed=4, glint=0.120, haze=0.002),
    ]
