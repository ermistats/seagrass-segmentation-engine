"""The recognition engine: from the pixels of a mosaic to calibrated class probabilities and a map.

Stages, each a function of its own module:

1. ``raster``    mosaic of any resolution and CRS -> 0.25 m metric grid
2. ``net``       expert 1, a U-Net: shape and setting of a patch; also finds the shoreline
3. ``features``  35 predictors: logarithmic colour, local contrast, texture
4. ``gbt``       expert 2, boosted trees on the predictors: measured colour and texture of a pixel
5. ``combine``   product of the two experts, then a temperature: calibrated probabilities
6. ``adapt``     optional: maximum a posteriori correction from labelled spots
7. ``post``      smoothing, sieve, areas with bounds
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from affine import Affine
from rasterio.crs import CRS

from . import __version__, adapt, features, metrics, post, shore
from .classes import CLASSES, HIDDEN, LAND, WATER_CLASSES
from .gbt import TreeModel, centre_levels
from .labels import Discs, sample
from .raster import Scene, open_mosaic, write_geotiff

WEIGHTS = Path(__file__).parent / "weights"
K = len(WATER_CLASSES)


@dataclass
class Settings:
    """How the experts are combined; written by the benchmark, read from ``weights/settings.json``."""

    net_weight: float = 0.5  # exponent of the network in the product with the trees
    temperature: float = 1.0
    centre: bool = False  # tree predictors of absolute colour are taken relative to the scene
    withdraw_offshore: bool = True  # see post.withdraw_offshore

    @classmethod
    def load(cls, folder: Path = WEIGHTS) -> Settings:
        f = folder / "settings.json"
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in json.loads(f.read_text()).items() if k in known}) if f.exists() else cls()


@dataclass
class Engine:
    """One scene and everything the engine knows about it.

    Tables have one row per water pixel (flat pixel numbers in ``index``); images have the shape of the scene.
    Keeping both makes a correction immediate: the experts run once, only the last stages run again.
    """

    scene: Scene
    water: np.ndarray
    land: np.ndarray
    experts: dict[str, np.ndarray]  # "trees" and/or "network": tables (N, 5) of class probabilities
    X: np.ndarray  # table (N, 35) of predictors
    settings: Settings = field(default_factory=Settings)
    seconds: dict[str, float] = field(default_factory=dict)  # time spent in each stage

    def __post_init__(self):
        self.index = np.flatnonzero(self.water)
        w = {"trees": 1 - self.settings.net_weight, "network": self.settings.net_weight}
        parts = [(p, w[n] if len(self.experts) == 2 else 1.0) for n, p in self.experts.items()]
        self.base = self.image(metrics.temper(combine(*zip(*parts)), self.settings.temperature))
        self.prob = self.base  # after a correction: the corrected probabilities
        self.labelled = None  # pixels of the labels in use

    def image(self, table: np.ndarray) -> np.ndarray:
        """A table of the water pixels as an image, zero elsewhere."""
        out = np.zeros((self.water.size, *table.shape[1:]), np.float32)
        out[self.index] = table
        return out.reshape(*self.water.shape, *table.shape[1:])

    @classmethod
    def open(
        cls, path, *, land=None, model: str = "auto", folder: Path = WEIGHTS, cache=None, log=lambda *_: None, **kw
    ) -> Engine:
        """Read a mosaic and run both experts.

        ``model`` is auto, trees or net. ``land`` is a GeoJSON file; without it the network finds the shoreline.
        ``cache`` is a folder that keeps the experts' output, so that the same mosaic opens at once next time.
        ``kw`` goes to :func:`posimap.raster.open_mosaic`.
        """
        use_net = model in ("auto", "net") and _has_torch() and (folder / "net.pt").exists()
        if model == "net" and not use_net:
            raise RuntimeError("the network needs PyTorch: pip install 'posimap[net]'")
        settings = Settings.load(folder)
        stored = _cache_file(cache, path, land, folder, model, use_net, kw) if cache else None
        if stored and stored.exists():
            log("reading the stored result")
            return cls._restore(stored, settings)

        seconds, t = {}, time.perf_counter()

        def done(stage):
            nonlocal t
            seconds[stage], t = round(time.perf_counter() - t, 2), time.perf_counter()

        log("mosaic")
        scene = open_mosaic(path, **kw)
        done("mosaic")
        net = None
        if use_net:
            from .net_process import predict_isolated

            log("network")
            net = predict_isolated(folder / "net.pt", scene.rgb)
            done("network")
        if land is not None:
            ground = shore.polygons_mask(land, scene)
        elif net is not None:
            ground = shore.clean_land(net.argmax(2) + 1 == LAND, scene.valid, scene.res)
        else:
            ground = np.zeros(scene.shape, bool)
            log("no land mask: pass --land, or install the network, which finds the shoreline itself")
        water = scene.valid & ~ground
        log("predictors")
        index = np.flatnonzero(water)
        X = features.table(scene.rgb, water, index)
        done("predictors")
        experts = {}
        if model != "net":
            log("trees")
            experts["trees"] = TreeModel.load(folder / "trees.txt").predict(centre_levels(X) if settings.centre else X)
            done("trees")
        if net is not None:
            q = net.reshape(-1, net.shape[2])[index][:, :K]
            experts["network"] = q / np.maximum(q.sum(1, keepdims=True), 1e-6)
        out = cls(scene, water, ground & scene.valid, experts, X, settings, seconds)
        done("combination")
        if stored:
            out._store(stored)
        return out

    def _store(self, file: Path) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        s = self.scene
        meta = dict(transform=list(s.transform)[:6], crs=s.crs.to_wkt() if s.crs else None, seconds=self.seconds)
        tables = {f"expert_{n}": np.round(p * 65535).astype(np.uint16) for n, p in self.experts.items()}
        part = file.with_suffix(".part.npz")
        np.savez_compressed(
            part, rgb=s.rgb, valid=s.valid, water=self.water, land=self.land, meta=json.dumps(meta), **tables
        )
        part.replace(file)

    @classmethod
    def _restore(cls, file: Path, settings: Settings) -> Engine:
        with np.load(file) as z:
            m = json.loads(str(z["meta"]))
            crs = CRS.from_wkt(m["crs"]) if m["crs"] else None
            scene = Scene(z["rgb"], z["valid"], Affine(*m["transform"]), crs)
            experts = {n[7:]: z[n].astype(np.float32) / 65535 for n in z.files if n.startswith("expert_")}
            water, land = z["water"], z["land"]
        return cls(scene, water, land, experts, features.table(scene.rgb, water), settings, m["seconds"])

    def opinion(self, expert: str) -> np.ndarray:
        """Class map of one expert alone, cleaned like the final map."""
        return post.classify(self.image(self.experts[expert]), self.water, self.land)[0]

    def disagreement(self) -> np.ndarray:
        """Jensen-Shannon divergence of the two experts, 0 (same view) to 1 (opposite certainty)."""
        if len(self.experts) < 2:
            return np.zeros(self.water.shape, np.float32)
        a, b = (np.clip(p, 1e-6, 1) for p in self.experts.values())
        m = (a + b) / 2
        return self.image((a * np.log2(a / m) + b * np.log2(b / m)).sum(1) / 2)

    def correct(self, discs: Discs) -> None:
        """Refit the map to labelled discs (none: back to the shipped models)."""
        y, g = discs.rasterise(self.water)
        i = sample(y, g)
        self.labelled = y > 0
        if not len(i):
            self.prob = self.base
            return
        pos = np.searchsorted(self.index, i)
        flat = self.base.reshape(-1, self.base.shape[2])
        back = self.X[np.random.default_rng(0).integers(0, len(self.X), 20_000)]
        c = adapt.fit(flat[i], self.X[pos], y.ravel()[i], g.ravel()[i], back)
        self.prob = self.image(c.apply(flat[self.index], self.X))

    def suggest(self, n: int = 10, discs: Discs | None = None) -> np.ndarray:
        return adapt.suggest(self.prob, self.water, n, taken=None if discs is None else discs.data[:, :2])

    def result(self) -> dict:
        cls, conf = post.classify(self.prob, self.water, self.land)
        d = shore.distance(self.land, self.scene.res)
        if self.settings.withdraw_offshore:
            seen = cls
            cls = post.withdraw_offshore(cls, self.water, d, self.scene.res, self.labelled)
            conf = np.where(cls != seen, self.prob[..., HIDDEN - 1], conf).astype(np.float32)
        rep = {"all": post.areas(cls, self.scene.res)}
        if self.land.any():
            for lo, hi in ((0, 10), (10, 50), (50, 150), (10, 150)):
                rep[f"{lo}-{hi} m from shore"] = post.areas(cls, self.scene.res, (d >= lo) & (d < hi))
        return dict(cls=cls, conf=conf, distance=d, areas=rep)

    def write(self, folder: str | Path, stem: str = "map") -> dict[str, Path]:
        """Class map, probabilities, canopy outlines and a report, all georeferenced."""
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        r, s = self.result(), self.scene
        f = {}
        f["classes"] = out / f"{stem}_classes.tif"
        f["probability"] = out / f"{stem}_probability.tif"
        f["canopy"] = out / f"{stem}_canopy.geojson"
        f["report"] = out / f"{stem}_report.json"
        codes = "; ".join(f"{k} {v}" for k, v in CLASSES.items())
        write_geotiff(f["classes"], r["cls"], s.transform, s.crs, names=["class"], nodata=0, colours=True,
                      tags=dict(classes=codes, software=f"posimap {__version__}"))  # fmt: skip
        p = np.moveaxis(np.round(self.prob * 255).astype(np.uint8), -1, 0)
        write_geotiff(f["probability"], p, s.transform, s.crs, names=[CLASSES[c] for c in WATER_CLASSES],
                      tags=dict(scale="value / 255"))  # fmt: skip
        f["canopy"].write_text(json.dumps(outlines(r["cls"] == 1, s)))
        f["report"].write_text(json.dumps(dict(software=f"posimap {__version__}", resolution_m=s.res,
            crs=s.crs.to_string() if s.crs else None, areas=r["areas"],
            mean_confidence=float(r["conf"][self.water].mean()), experts=list(self.experts),
            seconds=self.seconds), indent=1))  # fmt: skip
        return f


def combine(parts: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted geometric mean of probability tables (a product of experts), normalised by row."""
    w = np.asarray(weights, float) / np.sum(weights)
    z = sum(a * np.log(np.clip(p, 1e-4, 1)) for a, p in zip(w, parts))
    z = np.exp(z - z.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True)).astype(np.float32)


def outlines(mask: np.ndarray, scene: Scene, min_area: float = 4.0) -> dict:
    """Outlines of a mask as GeoJSON in longitude and latitude, with the area of each patch in m2."""
    from pyproj import Transformer

    t = Transformer.from_crs(scene.crs, "EPSG:4326", always_xy=True) if scene.crs else None
    found, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    def ring(c):
        c = cv2.approxPolyDP(c, 0.7, True)[:, 0].astype(float)
        if len(c) < 3:
            return None
        xy = [scene.xy(*q) for q in c]
        ll = [list(t.transform(*q)) if t else list(q) for q in xy]
        ll = [[round(a, 7), round(b, 7)] for a, b in ll]
        return ll + ll[:1]

    feats, a = [], scene.res**2
    for i, c in enumerate(found):
        if tree[0][i][3] >= 0 or cv2.contourArea(c) * a < min_area or (outer := ring(c)) is None:
            continue
        holes, k, size = [], tree[0][i][2], cv2.contourArea(c)
        while k >= 0:
            if cv2.contourArea(found[k]) * a >= min_area and (r := ring(found[k])):
                holes.append(r)
                size -= cv2.contourArea(found[k])
            k = tree[0][k][0]
        geom = {"type": "Polygon", "coordinates": [outer, *holes]}
        feats.append({"type": "Feature", "properties": {"area_m2": round(size * a, 1)}, "geometry": geom})
    return {"type": "FeatureCollection", "features": feats}


def _has_torch() -> bool:
    from importlib.util import find_spec

    return find_spec("torch") is not None and find_spec("torchvision") is not None


def _cache_file(cache, path, land, folder, model, use_net, options) -> Path:
    """Name of a stored result: changes with the mosaic, the land file, the weights and the options."""
    key = [__version__, model, use_net, sorted((k, str(v)) for k, v in options.items())]
    for f in (path, land, folder / "trees.txt", folder / "net.pt"):
        q = Path(f) if f else None
        key.append([str(q.resolve()), q.stat().st_size, q.stat().st_mtime_ns] if q and q.exists() else None)
    return Path(cache) / f"{Path(path).stem}-{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]}.npz"


def describe(folder: Path = WEIGHTS) -> dict:
    """Parts, settings and checksums of the engine that is installed."""
    s = json.loads((folder / "settings.json").read_text())
    trees = TreeModel.load(folder / "trees.txt").booster
    torch = _has_torch()
    return dict(
        version=__version__,
        resolution_m=0.25,
        classes=[CLASSES[c] for c in WATER_CLASSES],
        trees=dict(trees=trees.num_trees(), predictors=trees.num_feature(), exponent=round(1 - s["net_weight"], 3)),
        network=dict(
            architecture="ResNet-18 U-Net", parameters_million=13.1, exponent=s["net_weight"], available=torch
        ),
        temperature=s["temperature"],
        trained_on=dict(flights=s["trained_on"], discs=s["discs"]),
        sha256=s["sha256"],
    )
