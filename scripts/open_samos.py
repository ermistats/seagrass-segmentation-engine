"""Opens the six Samos flights in the web page.

usage: open_samos.py [--unseen] [--port 8765] [--no-browser]

With --unseen every flight is mapped by the engine that was trained on the other site only (the engines of the
benchmark, level "new site"); without it, by the engine that ships with the package. Needs the original mosaics, see
prepare_samos.py.
"""

import argparse
import json
import shutil
from pathlib import Path

from posimap import Engine
from posimap.app.server import serve
from posimap.engine import WEIGHTS
from prepare_samos import FLIGHTS, mosaic_path
from samos import RUNS


def unseen_folder(site: str) -> Path:
    """Weights trained without ``site``, laid out like the shipped ones."""
    out = RUNS / "unseen" / site
    if not (out / "settings.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RUNS / "net" / f"r18_not_{site}" / "net.pt", out / "net.pt")
        shutil.copyfile(RUNS / "heldout" / f"trees_not_{site}.txt", out / "trees.txt")
        r = json.loads(Path("benchmarks/drone/results.json").read_text())
        s = r["levels"]["new site"]["chosen at the other site"][site]
        (out / "settings.json").write_text(json.dumps(dict(s, centre=True)))
    return out


def source(name: str, unseen: bool):
    site = FLIGHTS[name][1]
    folder = unseen_folder(site) if unseen else WEIGHTS
    options = dict(folder=folder, cache=RUNS / "engine_cache", src_crs="EPSG:32635")
    return lambda log: Engine.open(mosaic_path(name), log=log, **options)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unseen", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    sources = {f"{n[:4].title()} {n[4]}": source(n, a.unseen) for n in FLIGHTS}
    return serve(sources, "runs/samos_out", a.port, not a.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
