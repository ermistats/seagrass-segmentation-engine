"""The shipped model on a small synthetic bay, through the command line."""

import hashlib
import json
from importlib.util import find_spec

import cv2
import numpy as np
import pytest
import rasterio
from affine import Affine

from posimap.cli import main
from posimap.engine import WEIGHTS
from posimap.raster import write_geotiff

needs_torch = pytest.mark.skipif(not (find_spec("torch") and find_spec("torchvision")), reason="needs PyTorch")


def test_weights_are_the_recorded_ones():
    s = json.loads((WEIGHTS / "settings.json").read_text())
    for name, digest in s["sha256"].items():
        data = (WEIGHTS / name).read_bytes()
        if name.endswith(".txt"):
            data = data.replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name


@pytest.fixture(scope="module")
def bay(tmp_path_factory):
    """Bright sand with dark, tufted beds; bare ground along the upper edge."""
    h, w = 480, 640
    rng = np.random.default_rng(0)
    sand = (
        np.array([95, 175, 170])
        + 6 * cv2.GaussianBlur(rng.normal(size=(h, w, 1)).astype(np.float32), (0, 0), 3)[..., None]
    )
    beds = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 22)
    beds = beds > np.percentile(beds, 60)
    bed = np.array([22, 70, 78]) + rng.normal(0, 9, (h, w, 1))
    img = np.where(beds[..., None], bed, sand)
    img[:60] = np.array([190, 180, 165]) + rng.normal(0, 14, (60, w, 1))
    f = tmp_path_factory.mktemp("bay") / "bay.tif"
    img = np.clip(img, 0, 255).astype(np.uint8)
    write_geotiff(f, np.moveaxis(img, -1, 0), Affine(0.25, 0, 5e5, 0, -0.25, 4.18e6), "EPSG:32635")
    x0, y0 = 5e5, 4.18e6
    land = f.with_name("land.geojson")
    ring = [[x0, y0], [x0 + w / 4, y0], [x0 + w / 4, y0 - 15], [x0, y0 - 15], [x0, y0]]
    crs = {"type": "name", "properties": {"name": "EPSG:32635"}}
    land.write_text(json.dumps({"type": "Polygon", "coordinates": [ring], "crs": crs}))
    return f, land, beds


@pytest.mark.parametrize("model", ["trees", pytest.param("auto", marks=needs_torch)])
def test_map_from_the_command_line(bay, tmp_path, capsys, model):
    f, land, beds = bay
    assert main(["map", str(f), "--land", str(land), "--model", model, "-o", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    with rasterio.open(out["files"]["classes"]) as d:
        c = d.read(1)
    water = np.zeros(beds.shape, bool)
    water[70:-10, 10:-10] = True
    assert (c[:55, 5:-5] == 6).mean() > 0.95
    if model == "trees":  # random blobs are no seabed to the network, so only the mechanics are tested there
        assert ((c == 1) == beds)[water].mean() > 0.8
    assert out["areas"]["canopy_lower_ha"] <= out["areas"]["canopy_upper_ha"]
    outlines = json.loads(open(out["files"]["canopy"]).read())["features"]
    area = sum(q["properties"]["area_m2"] for q in outlines) / 1e4
    assert abs(area - out["areas"]["canopy_ha"]) < 0.15 * out["areas"]["canopy_ha"]


@needs_torch
def test_stored_result_and_experts(bay, tmp_path):
    from posimap import Engine

    f, land, _ = bay
    a = Engine.open(f, land=land, cache=tmp_path)
    b = Engine.open(f, land=land, cache=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert (a.result()["cls"] == b.result()["cls"]).mean() > 0.9999
    assert set(a.experts) == {"trees", "network"} and set(a.seconds) >= {"mosaic", "network", "predictors", "trees"}
    js = a.disagreement()
    assert 0 <= js.min() and js.max() <= 1 and (js[~a.water] == 0).all()
    assert a.opinion("trees").shape == a.water.shape


def test_engine_describes_itself(capsys):
    assert main(["engine"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["trees"]["predictors"] == 35 and abs(d["trees"]["exponent"] + d["network"]["exponent"] - 1) < 1e-9


def test_errors_are_messages(tmp_path, capsys):
    assert main(["map", str(tmp_path / "none.tif")]) == 2
    assert "posimap:" in capsys.readouterr().err
