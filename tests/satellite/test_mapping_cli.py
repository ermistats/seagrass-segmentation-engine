import argparse
import json

import numpy as np
import pytest
import rasterio
from shapely.geometry import Polygon

from posimap.satellite import cli, composite, mapping
from posimap.satellite.features import FEATURE_SETS, feature_stack
from posimap.satellite.grid import Grid, xy_to_lonlat
from posimap.satellite.model import LinearShare, SatelliteModel, load_model

from .conftest import TILE, seabed


@pytest.fixture(scope="module")
def model(scenes):
    """Linear model trained on the northern half of the invented coast."""
    comp = composite.build_composite([(s,) for s in scenes[:3]], TILE, n_scenes=3)
    names = FEATURE_SETS["context"]
    f = feature_stack(comp, names)
    depth, canopy, _ = seabed()
    k = comp.water.copy()
    k[100:] = False
    X = np.stack([f[n] for n in names], -1)
    see = LinearShare().fit(X[k], (depth[k] < 14).astype(float))
    k &= depth < 14
    return SatelliteModel(LinearShare().fit(X[k], canopy[k]), see, names, names, info={"sha256": "abc"})


@pytest.fixture
def offline(monkeypatch, scenes):
    monkeypatch.setattr(mapping, "search_scenes", lambda *a, **k: list(scenes))


def corner(x, y):
    return xy_to_lonlat(x, y, TILE.epsg)


def area():
    w, s = corner(TILE.x0 + 450, TILE.y0 - 1900)
    e, n = corner(TILE.x0 + 1500, TILE.y0 - 1050)
    return w, s, e, n


def test_map_area_end_to_end(offline, model, tmp_path):
    res = mapping.map_area(area(), "2025-01-01", "2025-12-31", tmp_path / "m.tif", model=model, margin=300)
    with rasterio.open(tmp_path / "m.tif") as d:
        assert d.descriptions == ("canopy_share", "visible_share", "n_scenes")
        assert d.crs.to_epsg() == 32635 and d.shape == res.grid.shape and np.isnan(d.nodata)
        assert d.tags()["model_sha256"] == "abc" and "2025-07-01" not in d.tags()["scenes"]
        share = d.read(1)
    depth, canopy, _ = seabed(res.grid)
    k = np.isfinite(share) & (depth < 10)
    assert k.sum() > 1000
    assert ((share[k] > 0.5) == (canopy[k] == 1)).mean() > 0.95
    assert np.isnan(share[depth > 22]).all() and np.isfinite(res.visible[depth > 22]).all()
    a = res.area_ha()
    assert 0 < a["canopy"] < a["visible"] < a["water"]


def test_polygon_and_distance_limit(offline, model):
    w, s, e, n = area()
    tri = Polygon([(w, s), (e, s), (w, n)])
    res = mapping.map_area(tri, "2025-01-01", "2025-12-31", model=model, margin=300, max_land_distance=400)
    assert np.isnan(res.visible[5, -5:]).all() and np.isfinite(res.visible).any()
    x, _ = res.grid.centres()
    assert np.isnan(res.visible[:, x > 500400 + 420]).all()


def test_bad_requests(offline, model, monkeypatch):
    with pytest.raises(ValueError, match="too large"):
        mapping.map_area((20.0, 36.0, 23.0, 39.0), "2025-01-01", "2025-12-31", model=model)
    with pytest.raises(ValueError, match="west, south"):
        mapping.map_area((23.0, 36.0, 20.0, 39.0), "2025-01-01", "2025-12-31", model=model)
    monkeypatch.setattr(mapping, "search_scenes", lambda *a, **k: [])
    with pytest.raises(ValueError, match="no Sentinel-2"):
        mapping.map_area(area(), "2025-01-01", "2025-12-31", model=model)


def parser():
    p = argparse.ArgumentParser(prog="posimap")
    cli.register(p.add_subparsers(dest="command", required=True))
    return p


def test_command_line_map(offline, model, tmp_path, capsys):
    model.save(tmp_path / "model")
    args = parser().parse_args(
        ["satellite", "map", "--bbox", *map(str, area()), "--start", "2025-01-01", "--end", "2025-12-31",
         "--months", "9-12", "--margin", "300", "--out", str(tmp_path / "o.tif"), "--model", str(tmp_path / "model")]
    )  # fmt: skip
    assert args.run(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hectares"]["canopy"] > 0 and (tmp_path / "o.tif").exists()


def test_month_lists():
    assert cli._months("9-12") == [9, 10, 11, 12] and cli._months("11-2") == [1, 2, 11, 12]
    with pytest.raises(argparse.ArgumentTypeError):
        cli._months("13")


def test_shipped_model_loads_and_predicts():
    m = load_model()
    n = 5
    canopy, visible = m.predict({k: np.zeros(n, np.float32) for k in m.features})
    assert canopy.shape == visible.shape == (n,)
    assert ((0 <= canopy) & (canopy <= 1)).all() and ((0 <= visible) & (visible <= 1)).all()
    assert 0 < m.threshold < 1 and len(m.info["sha256"]) == 64


@pytest.mark.network
def test_real_scene_has_the_expected_reflectance():
    """Deep water west of Samos: near zero in the near infrared after the offset."""
    from posimap.satellite.read import read_reflectance, read_scl
    from posimap.satellite.stac import group_acquisitions, search_scenes

    g = Grid(32635, 496000.0, 4185000.0, 60, 60)
    s = search_scenes(g.bbox, "2026-10-05", "2026-10-05")
    a = group_acquisitions(s, g)[0]
    assert (read_scl(a, g) == 6).mean() > 0.9
    assert abs(np.nanmedian(read_reflectance(a, "nir", g))) < 0.02
