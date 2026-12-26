import json

import numpy as np
import pytest
import rasterio
from affine import Affine

from posimap import adapt, metrics, post, shore
from posimap.classes import CANOPY, HIDDEN, LAND, SAND
from posimap.engine import combine, outlines
from posimap.gbt import LEVEL, centre_levels, class_weights, colour_jitter
from posimap.labels import Discs, sample, spatial_folds
from posimap.raster import Scene, open_mosaic, utm_crs, write_geotiff


def scene(h=200, w=300, crs="EPSG:32635"):
    rgb = np.full((h, w, 3), 90, np.uint8)
    return Scene(
        rgb, np.ones((h, w), bool), Affine(0.25, 0, 500000, 0, -0.25, 4180000), rasterio.crs.CRS.from_string(crs)
    )


def test_mosaic_is_averaged_onto_the_grid(tmp_path):
    fine = np.zeros((3, 400, 400), np.uint8) + 100
    fine[:, :, ::2] = 200
    write_geotiff(tmp_path / "m.tif", fine, Affine(0.05, 0, 500000, 0, -0.05, 4180000), "EPSG:32635")
    s = open_mosaic(tmp_path / "m.tif")
    assert s.shape == (80, 80) and s.res == 0.25
    assert abs(float(s.rgb[5:-5, 5:-5].mean()) - 150) < 11  # five columns: two or three of them bright
    assert not s.valid[0].any() and s.valid[5:-5, 5:-5].all()


def test_geographic_mosaic_goes_to_utm(tmp_path):
    a = np.full((3, 300, 300), 120, np.uint8)
    write_geotiff(tmp_path / "g.tif", a, Affine(1e-6, 0, 21.0106, 0, -1e-6, 38.5423), "EPSG:4326")
    s = open_mosaic(tmp_path / "g.tif")
    assert s.crs == utm_crs(21.01, 38.54) and s.crs.to_epsg() == 32634
    assert 95 < s.shape[1] * s.res * 1e0 / 0.2612 < 110  # 300 x 1e-6 degrees of longitude are 26 m


def test_missing_georeference_is_refused(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((50, 50, 3), np.uint8))
    with pytest.raises(ValueError, match="georeferenc"):
        open_mosaic(tmp_path / "a.png")


def test_pixel_and_map_coordinates_invert():
    s = scene()
    assert np.allclose(s.colrow(*s.xy(17, 42)), (17, 42))


def test_labels_round_trip_and_sampling(tmp_path):
    s = scene()
    d = Discs([[50, 60, 8, 1], [200, 100, 20, 2]])
    d.to_csv(tmp_path / "l.csv", s)
    assert np.allclose(Discs.from_csv(tmp_path / "l.csv", s).data, d.data, atol=0.05)
    y, g = d.rasterise(s.valid)
    i = sample(y, g, cap=100)
    assert np.bincount(g.ravel()[i])[1:].tolist() == [100, 100]
    assert set(y.ravel()[i]) == {1, 2}


def test_folds_never_split_a_disc():
    y, g = Discs([[c, r, 9, 1] for c in range(20, 300, 40) for r in range(20, 200, 40)]).rasterise(
        np.ones((200, 300), bool)
    )
    i = sample(y, g)
    f = spatial_folds(g, i, block=50)
    assert all(len(np.unique(f[g.ravel()[i] == k])) == 1 for k in np.unique(g.ravel()[i]))
    assert len(np.unique(f)) == 5


def test_sieve_removes_specks_and_keeps_patches():
    c = np.full((120, 120), SAND, np.uint8)
    c[10:14, 10:14] = CANOPY  # 1 m2
    c[50:80, 50:80] = CANOPY
    out = post.sieve(c, np.ones(c.shape, bool))
    assert out[12, 12] == SAND and out[65, 65] == CANOPY


def test_offshore_islands_are_withdrawn_unless_labelled():
    c = np.full((800, 400), HIDDEN, np.uint8)
    c[:200] = SAND  # the coastal zone
    c[195:260, 100:120] = CANOPY  # joined to it
    c[600:660, 200:260] = SAND  # 225 m2, cut off, 100 m from land
    water = np.ones(c.shape, bool)
    d = np.repeat(np.arange(800, dtype=np.float32)[:, None], 400, 1) * 0.25
    out = post.withdraw_offshore(c, water, d, 0.25)
    assert (out[590:670, 190:270] == HIDDEN).all() and (out[:580] == c[:580]).all()
    mark = np.zeros(c.shape, bool)
    mark[630, 230] = True
    assert (post.withdraw_offshore(c, water, d, 0.25, keep=mark) == c).all()


def test_area_bounds_contain_hidden_water():
    c = np.array([[CANOPY, SAND], [HIDDEN, LAND]], np.uint8)
    a = post.areas(c, res=100)
    assert (a["canopy_lower_ha"], a["canopy_upper_ha"], a["canopy_share_of_visible"]) == (1.0, 2.0, 0.5)


def test_scores_and_interval():
    y, p, g = np.repeat([1, 2], 500), np.repeat([1, 2, 2, 1], [400, 100, 450, 50]), np.arange(1000) // 20
    s = metrics.scores(metrics.confusion(y, p))
    assert s["agreement"] == 0.85 and round(s["canopy_precision"], 3) == 0.889 and s["canopy_recall"] == 0.8
    lo, hi = metrics.grouped_interval(y, p, g, "agreement")
    assert lo < 0.85 < hi and hi - lo > 0.1  # discs, not pixels, are drawn


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (20000, 5))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1) + 1
    sharp = metrics.temper(p, 1 / 2.5)
    assert abs(metrics.fit_temperature(sharp, y) - 2.5) < 0.15
    assert metrics.calibration_error(metrics.temper(sharp, 2.5), y) < metrics.calibration_error(sharp, y) / 3


def test_jitter_and_centring_only_touch_what_they_should():
    X = np.random.default_rng(0).normal(0, 1, (400, len(LEVEL))).astype(np.float32)
    J = colour_jitter(X, np.random.default_rng(1), common=0.2, band=0.0, contrast=0.0)
    ratio = [3, 4]  # GB and RG at the finest scale: a common gain cancels
    assert np.allclose(J[:, ratio], X[:, ratio], atol=1e-6) and not np.allclose(J[:, 0], X[:, 0])
    Z = centre_levels(X + 3)
    assert np.allclose(np.median(Z[:, LEVEL], 0), 0, atol=1e-6) and np.allclose(Z[:, ~LEVEL], X[:, ~LEVEL] + 3)
    w = class_weights(np.repeat([1, 2], [900, 100]))
    assert np.isclose(w[-1] / w[0], 3) and np.isclose(w.mean(), 1)


def test_combine_is_a_normalised_product():
    a, b = np.array([[0.8, 0.1, 0.1]]), np.array([[0.2, 0.7, 0.1]])
    c = combine([a, b], [1, 1])
    e = np.sqrt(a * b)
    assert np.allclose(c, e / e.sum(), atol=1e-6)


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 6, n)
    X = rng.normal(0, 1, (n, 6)) + np.eye(5, 6)[y - 1] * 3
    p = np.full((n, 5), 0.05)
    wrong = np.where(y == 1, 2, y)  # the base model calls class 1 class 2
    p[np.arange(n), wrong - 1] = 0.8
    return X, y, p


def test_correction_without_evidence_is_the_base_model():
    X, y, p = _toy()
    c = adapt.fit(p[:0], X[:0], y[:0], y[:0], X)
    assert np.allclose(c.apply(p, X), p, atol=1e-4)


def test_correction_learns_from_spots():
    X, y, p = _toy()
    s = slice(0, 200)
    c = adapt.fit(p[s], X[s], y[s], np.arange(200) // 10 + 10 * y[s], X)
    before, after = (p.argmax(1) + 1 == y)[200:].mean(), (c.apply(p, X).argmax(1) + 1 == y)[200:].mean()
    assert after > before + 0.1


def test_suggestions_are_uncertain_and_apart():
    p = np.zeros((400, 400, 5), np.float32)
    p[..., 0] = 1
    p[:, 200:] = 0.2
    q = adapt.suggest(p, np.ones((400, 400), bool), 5)
    assert (q[:, 0] >= 200).all()
    assert min(np.hypot(*(a - b)) for i, a in enumerate(q) for b in q[:i]) > 40


def test_land_polygon_and_distance(tmp_path):
    s = scene()
    x0, y0 = s.transform.c, s.transform.f
    ring = [[x0, y0], [x0 + 25, y0], [x0 + 25, y0 - 50], [x0, y0 - 50], [x0, y0]]
    f = tmp_path / "land.geojson"
    f.write_text(json.dumps({"type": "Polygon", "coordinates": [ring],
                             "crs": {"type": "name", "properties": {"name": "EPSG:32635"}}}))  # fmt: skip
    land = shore.polygons_mask(f, s)
    assert land[:, :99].all() and not land[:, 102:].any()
    assert abs(shore.distance(land, 0.25)[100, 200] - 25) < 0.6


def test_clean_land_drops_specks_and_ponds():
    m = np.zeros((200, 200), bool)
    m[:100] = True
    m[40:50, 40:50] = False  # 6 m2 of "water" inside the land
    m[150:155, 150:155] = True  # 1.6 m2 of "land" in the sea
    out = shore.clean_land(m, np.ones_like(m), 0.25)
    assert out[:100].all() and not out[100:].any()


def test_outlines_have_area_and_holes():
    m = np.zeros((200, 300), bool)
    m[20:100, 20:100] = True
    m[40:60, 40:60] = False
    g = outlines(m, scene())
    assert len(g["features"]) == 1 and len(g["features"][0]["geometry"]["coordinates"]) == 2
    assert abs(g["features"][0]["properties"]["area_m2"] - 375) < 25
    lon, lat = g["features"][0]["geometry"]["coordinates"][0][0]
    assert 26.9 < lon < 27.1 and 37.7 < lat < 37.8


def test_documents_show_the_result_files():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).parents[1]
    r = subprocess.run([sys.executable, "scripts/update_docs.py", "--check"], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
