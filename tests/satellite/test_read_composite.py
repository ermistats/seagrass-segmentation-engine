import warnings

import numpy as np
import pytest

from posimap.satellite import composite as co
from posimap.satellite.grid import Grid
from posimap.satellite.read import read_reflectance, read_scl
from posimap.satellite.stac import Asset

from .conftest import TILE, make_scene, reflectance, seabed, write_band


def test_window_is_exact_and_outside_is_nan(scenes):
    g = Grid(TILE.epsg, TILE.x0 - 50, TILE.y0 - 100, 40, 30)
    a = read_reflectance([scenes[0]], "green", g)
    truth = reflectance(seed=1, glint=0.002, haze=0.004)["green"]
    assert np.isnan(a[:, :5]).all()
    np.testing.assert_allclose(a[:, 5:], truth[10:40, :35], atol=6e-5)


def test_coarse_band_is_repeated(tmp_path):
    half = Grid(TILE.epsg, TILE.x0, TILE.y0, 10, 10, 20.0)
    write_band(tmp_path / "b.tif", np.arange(1, 101).reshape(10, 10), half)
    s = make_scene(tmp_path, "2025-01-01")
    s.assets["rededge1"] = Asset(str(tmp_path / "b.tif"), 1.0, 0.0, 20.0)
    a = read_reflectance([s], "rededge1", Grid(TILE.epsg, TILE.x0 + 20, TILE.y0, 4, 4))
    np.testing.assert_array_equal(a, [[2, 2, 3, 3]] * 2 + [[12, 12, 13, 13]] * 2)


def test_other_zone_is_warped(scenes):
    from posimap.satellite.grid import lonlat_to_xy, xy_to_lonlat

    x, y = TILE.x0 + 1500, TILE.y0 - 1000
    lon, lat = xy_to_lonlat(x, y, TILE.epsg)
    x2, y2 = lonlat_to_xy(lon, lat, 32636)
    g = Grid.from_bounds((x2 - 100, y2 - 100, x2 + 100, y2 + 100), 32636)
    a = read_reflectance([scenes[2]], "nir", g)
    assert np.isfinite(a).all() and abs(np.median(a) - 0.0015) < 1e-3
    assert set(np.unique(read_scl([scenes[2]], g))) == {6}


def test_second_tile_fills_gaps(tmp_path):
    left = Grid(TILE.epsg, TILE.x0, TILE.y0, 100, 50)
    right = Grid(TILE.epsg, TILE.x0 + 800, TILE.y0, 100, 50)
    (tmp_path / "l").mkdir()
    (tmp_path / "r").mkdir()
    s = [make_scene(tmp_path / "l", "2025-01-01", left), make_scene(tmp_path / "r", "2025-01-01", right)]
    g = Grid(TILE.epsg, TILE.x0, TILE.y0, 180, 50)
    assert np.isfinite(read_reflectance(s, "blue", g)).all()
    assert np.isnan(read_reflectance(s[:1], "blue", g)[:, 100:]).all()


def test_cache_gives_the_same_values(scenes, tmp_path):
    a = read_reflectance([scenes[0]], "blue", TILE)
    for _ in range(2):
        np.testing.assert_array_equal(a, read_reflectance([scenes[0]], "blue", TILE, tmp_path))
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_failed_transfer_is_repeated(monkeypatch):
    from posimap.satellite import read

    calls = []

    def flaky(name, grid, categorical):
        calls.append(name)
        if len(calls) < 3:
            raise read.rasterio.errors.RasterioIOError("broken")
        return np.ones(grid.shape, np.uint16)

    monkeypatch.setattr(read, "_read", flaky)
    monkeypatch.setattr(read.time, "sleep", lambda s: None)
    assert read.read_dn(Asset("https://example.org/a.tif", 1e-4, 0.0, 10.0), TILE).all()
    assert calls[0] == "/vsicurl/https://example.org/a.tif" and len(set(calls)) == 3
    calls.clear()
    with pytest.raises(read.rasterio.errors.RasterioIOError):
        read.read_dn(Asset("missing.tif", 1e-4, 0.0, 10.0), TILE)
    assert len(calls) == 1


def test_deglint_recovers_the_clean_band():
    rng = np.random.default_rng(0)
    g = rng.gamma(2.0, 0.004, (200, 200))
    clean = 0.01 + rng.normal(0, 2e-4, g.shape)
    nir = 0.002 + g
    out, b = co.deglint((clean + 0.8 * g).astype(np.float32), nir.astype(np.float32), np.ones(g.shape, bool))
    assert b == pytest.approx(0.8, abs=0.05)
    assert out.std() < 0.35 * (0.8 * g).std()


def test_deglint_leaves_calm_water_alone():
    rng = np.random.default_rng(1)
    band, nir = rng.normal(0.01, 1e-3, (2, 100, 100)).astype(np.float32)
    out, b = co.deglint(band, nir, np.ones(band.shape, bool))
    assert b == 0.0 and np.array_equal(out, band)


def test_deglint_does_not_darken_the_shore():
    """A bright near infrared outside the deep-water range is corrected no more than its upper limit."""
    rng = np.random.default_rng(2)
    nir = rng.uniform(0.0, 0.01, (100, 100)).astype(np.float32)
    band = (0.02 + 0.9 * nir).astype(np.float32)
    deep = np.ones(nir.shape, bool)
    deep[:, :5] = False
    nir[:, :5] = 0.2
    out, _ = co.deglint(band, nir, deep)
    assert out[:, :5].min() > 0.01


def test_median_ignores_missing_values():
    s = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan], [2.0, np.nan]], np.float32)[:, :, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m, _ = co._median(s)
    assert m[0, 0] == 2.0 and np.isnan(m[1, 0])


def test_glinty_and_cloudy_scenes_are_ranked(scenes):
    st = [co.screen([s], TILE) for s in scenes]
    assert np.argmax([s.glint for s in st]) == 3
    assert 3 not in co.select(st, n=8, min_scenes=1)
    assert co.select(st, n=2, min_scenes=1) == [0, 2]
    assert st[1].clear < 0.99


def test_shortlist_prefers_clear_tiles_and_a_moderate_sun(scenes):
    from dataclasses import replace

    a = [(replace(scenes[0], cloud=c, sun_elevation=s),) for c, s in ((1, 68), (9, 37), (0, 40), (2, 20))]
    assert co.shortlist(a, 3) == [2, 3, 0] and len(co.shortlist(a, 9)) == 4


def test_select_relaxes_the_limit_with_a_warning(scenes, caplog):
    st = [co.screen([s], TILE) for s in scenes]
    assert len(co.select(st, max_glint=-1.0, min_scenes=3)) == 3
    assert "glint limit" in caplog.text


def test_composite_removes_haze_glint_and_cloud(scenes):
    comp = co.build_composite([(s,) for s in scenes[:3]], TILE, n_scenes=3)
    depth, canopy, land = seabed()
    assert (comp.water == ~land).mean() > 0.999
    far = comp.water & (depth > 35)
    assert abs(np.nanmedian(comp.bands["green"][far])) < 5e-4
    k = comp.water & (depth < 6)
    sand, plant = k & (canopy == 0), k & (canopy == 1)
    expected = (0.14 - 0.006) * np.exp(-0.15 * depth)
    assert np.nanmedian(np.abs(comp.bands["green"] - expected)[sand]) < 2e-3
    assert np.nanmedian(comp.bands["green"][plant]) < 0.4 * np.nanmedian(comp.bands["green"][sand])
    assert comp.count[40, 140] == 2 and comp.count[150, 140] == 3
    assert np.isnan(comp.bands["green"][land]).all()


def test_no_water_is_an_error():
    with pytest.raises(ValueError, match="no water"):
        co.deep_water(np.zeros((9, 9), bool), np.zeros((9, 9)), np.zeros((9, 9)))


def test_boats_are_not_land():
    water = np.full((40, 40), 5)
    water[10, 10:12] = 0
    water[:, :6] = 0
    w, d = co.land_water(water, np.full((40, 40), 5))
    assert w[10, 10] and not w[10, 3] and d[10, 10] == 5


def test_adjacency_flattens_deep_water_and_keeps_the_seabed():
    """Bright land lowers the water within 1 km; the correction restores it but keeps bright sand."""
    rng = np.random.default_rng(4)
    h, w = 300, 400
    land = np.zeros((h, w), bool)
    land[:150, :120] = True
    land[150:, :60] = True
    truth = np.where(land, 0.25, 0.010) + rng.normal(0, 3e-4, (h, w))
    dist = co.ndimage.distance_transform_edt(~land) * 10
    sand = ~land & (dist < 400) & (np.arange(h)[:, None] % 60 < 15)
    truth[sand] += 0.03
    mean = co.local_mean(truth, 100)
    band = np.where(land, truth, truth - 0.10 * (mean - 0.010)).astype(np.float32)
    deep = dist > 1500
    out, q = co.adjacency(band, ~land, dist, deep)
    assert q == pytest.approx(-0.10, abs=0.025)
    near = ~land & ~sand & (dist > 100) & (dist < 500)
    assert abs(np.median(band[near]) - 0.010) > 0.006
    assert abs(np.median(out[near]) - 0.010) < 0.0025
    assert np.median(out[sand]) - np.median(out[near]) == pytest.approx(0.03, abs=0.003)
