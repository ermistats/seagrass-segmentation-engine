"""Command line: ``posimap mosaic | map | app | engine | train | satellite``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__


def _open(a, mosaic, log, cache=None):
    from .engine import Engine

    return Engine.open(mosaic, land=a.land, model=a.model, src_crs=a.crs, cache=cache, log=log)


def _map(a) -> int:
    from .labels import Discs

    t0, out = time.time(), []
    if a.labels and len(a.mosaic) > 1:
        raise ValueError("--labels belongs to one mosaic")
    for f in a.mosaic:
        e = _open(a, f, lambda s, f=f: print(f"[{time.time() - t0:5.1f} s] {Path(f).stem}: {s}", file=sys.stderr))
        if a.labels:
            e.correct(Discs.from_csv(a.labels, e.scene))
        files = e.write(a.out, Path(f).stem)
        out.append(dict(mosaic=f, files={k: str(v) for k, v in files.items()}, areas=e.result()["areas"]["all"]))
    print(json.dumps(out[0] if len(out) == 1 else out, indent=1))
    return 0


def _app(a) -> int:
    from .app.server import serve

    names = [Path(f).stem for f in a.mosaic]
    if len(set(names)) < len(names):
        raise ValueError("two mosaics have the same name")
    for f in a.mosaic:
        if not Path(f).exists():
            raise FileNotFoundError(f"{f}: no such file")
    cache = Path(a.out) / "engine_cache"
    sources = {n: (lambda log, f=f: _open(a, f, log, cache)) for n, f in zip(names, a.mosaic)}
    return serve(sources, a.out, a.port, not a.no_browser)


def _engine(a) -> int:
    from .engine import describe

    print(json.dumps(describe(), indent=1))
    return 0


def _train(a) -> int:
    import numpy as np

    from . import features
    from .gbt import TreeModel
    from .labels import Discs, sample
    from .raster import open_mosaic
    from .shore import polygons_mask

    X, y = [], []
    for mosaic, labels, *land in a.scene:
        s = open_mosaic(mosaic, src_crs=a.crs)
        water = s.valid & ~polygons_mask(land[0], s) if land else s.valid
        c, g = Discs.from_csv(labels, s).rasterise(water)
        i = sample(c, g)
        X.append(features.table(s.rgb, water, i))
        y.append(c.ravel()[i])
        print(f"{mosaic}: {len(np.unique(g)) - 1} discs, {len(i)} pixels", file=sys.stderr)
    TreeModel.fit(np.concatenate(X), np.concatenate(y), augment=a.augment).save(a.out)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="posimap", description="Nearshore seagrass canopy maps from drone mosaics and Sentinel-2."
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def drone(q):
        q.add_argument("mosaic", nargs="+", help="georeferenced RGB mosaics (GeoTIFF, or JPEG with a world file)")
        q.add_argument("--land", help="GeoJSON polygons of the land; by default the network finds the shoreline")
        q.add_argument("--model", choices=("auto", "trees", "net"), default="auto")
        q.add_argument("--crs", help="CRS of a mosaic that carries none, for example EPSG:32635")
        q.add_argument("-o", "--out", default="posimap_out", help="output folder (default: %(default)s)")

    q = sub.add_parser("map", help="run the engine on one or several mosaics")
    drone(q)
    q.add_argument("--labels", help="CSV of labelled spots: easting, northing, radius_m, class")
    q.set_defaults(run=_map)

    q = sub.add_parser("app", help="look at the maps in the browser, correct them with clicks, export them")
    drone(q)
    q.add_argument("--port", type=int, default=8765)
    q.add_argument("--no-browser", action="store_true")
    q.set_defaults(run=_app)

    q = sub.add_parser("engine", help="parts, settings and checksums of the installed engine")
    q.set_defaults(run=_engine)

    q = sub.add_parser("train", help="train the tree model on your own labelled mosaics")
    q.add_argument(
        "--scene",
        nargs="+",
        action="append",
        required=True,
        metavar="FILE",
        help="mosaic labels.csv [land.geojson]; repeatable",
    )
    q.add_argument("--augment", type=int, default=2, help="colour-jittered copies of the training rows")
    q.add_argument("--crs")
    q.add_argument("-o", "--out", default="trees.txt")
    q.set_defaults(run=_train)

    from .photos.mosaic import register as register_mosaic

    register_mosaic(sub)

    try:
        from .satellite import register

        register(sub)
    except ImportError:  # the satellite part is optional
        pass
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.run(a) or 0
    except (ValueError, RuntimeError, OSError) as e:
        print(f"posimap: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
