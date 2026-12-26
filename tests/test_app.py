"""The web page's server, on a small synthetic scene without the shipped models."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import rasterio
from affine import Affine

from posimap import features
from posimap.app.server import make_server
from posimap.engine import Engine
from posimap.raster import Scene


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    h, w = 240, 320
    rng = np.random.default_rng(0)
    rgb = np.where(np.arange(w)[None, :, None] < w // 2, [40, 80, 90], [90, 160, 170]) + rng.integers(0, 12, (h, w, 3))
    crs = rasterio.crs.CRS.from_epsg(32635)
    scene = Scene(rgb.astype(np.uint8), np.ones((h, w), bool), Affine(0.25, 0, 5e5, 0, -0.25, 4.18e6), crs)
    land = np.zeros((h, w), bool)
    land[:30] = True
    water = ~land
    n = int(water.sum())
    experts = {"trees": np.tile(np.float32([0.4, 0.3, 0.1, 0.1, 0.1]), (n, 1)),
               "network": np.tile(np.float32([0.3, 0.4, 0.1, 0.1, 0.1]), (n, 1))}  # fmt: skip
    m = Engine(scene, water, land, experts, features.table(scene.rgb, water))

    def broken(log):
        log("mosaic")
        raise ValueError("not a mosaic")

    s = make_server({"toy": lambda log: m, "broken": broken}, str(tmp_path_factory.mktemp("out")))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    ready(url, 0)
    yield url
    s.shutdown()
    s.server_close()


def call(url, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(url, data, {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(r, timeout=30) as f:
        return f.headers["Content-Type"], f.read()


def ready(url, scene):
    for _ in range(200):
        if json.loads(call(f"{url}/api/open?scene={scene}", {})[1])["ready"]:
            return
        time.sleep(0.05)
    raise TimeoutError


def test_page_and_layers(url):
    assert b"<canvas" in call(url + "/")[1]
    assert json.loads(call(url + "/api/scenes")[1]) == {"scenes": ["toy", "broken"]}
    assert call(url + "/api/photo.jpg")[0] == "image/jpeg"
    for layer in ("classes", "confidence", "trees", "network", "disagreement"):
        assert call(f"{url}/api/layer/{layer}.png")[0] == "image/png"
    info = json.loads(call(url + "/api/info")[1])
    assert (info["width"], info["height"], info["res"]) == (320, 240, 0.25)
    assert info["experts"] == ["trees", "network"]


def test_a_mosaic_that_cannot_be_opened_is_reported(url):
    with pytest.raises(urllib.error.HTTPError) as e:
        ready(url, 1)
    assert e.value.code == 400 and b"not a mosaic" in e.value.read()


def test_labels_change_the_map_and_can_be_removed(url):
    discs = [[40, 80, 8, 1], [60, 200, 8, 1], [250, 90, 8, 2], [280, 200, 8, 2]]
    a = json.loads(call(url + "/api/labels", {"discs": discs})[1])["areas"]["all"]
    assert a["canopy_ha"] > 0.12 and a["sand_ha"] > 0.12  # each half of the water is 0.21 ha
    assert len(json.loads(call(url + "/api/suggest", {"n": 3})[1])["places"]) <= 3
    files = json.loads(call(url + "/api/export", {})[1])["files"]
    assert len(files) == 5
    with rasterio.open(next(f for f in files if f.endswith("_classes.tif"))) as d:
        c = d.read(1)
        assert d.crs.to_epsg() == 32635 and (c[:28] == 6).all() and (c[100:, 20:120] == 1).mean() > 0.9
    json.loads(call(url + "/api/labels", {"discs": []})[1])


def test_bad_requests_are_refused(url):
    for path, body, head, code in (
        ("/api/labels", {"wrong": 1}, {}, 400),
        ("/api/nothing", {}, {}, 404),
        ("/api/info?scene=1", None, {}, 409),
        ("/api/info?scene=7", None, {}, 400),
        ("/api/layer/other.png", None, {}, 400),
        ("/api/export", {}, {"Origin": "http://elsewhere.example"}, 403),
        ("/api/info", None, {"Host": "elsewhere.example"}, 403),
        ("/../server.py", None, {}, 404),
    ):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(url + path, body, **head)
        assert e.value.code == code
