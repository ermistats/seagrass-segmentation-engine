"""Access to the prepared Samos flights and to their cached predictor tables."""

import json
from functools import cache
from pathlib import Path

import numpy as np

from posimap import features
from posimap.labels import Discs, sample, spatial_folds

DATA, RUNS = Path("data/samos"), Path("runs")
FLIGHTS = ("west1", "west2", "west3", "east1", "east2", "east3")
SITE = {f: f[:4] for f in FLIGHTS}


@cache
def flight(name):
    z = np.load(DATA / f"{name}.npz")
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def table(name):
    """Labelled pixels of a flight: predictors X, class y, disc g, fold (50 m blocks), flat pixel numbers."""
    f = RUNS / "tables" / f"{name}.npz"
    if not f.exists():
        d = flight(name)
        water = d["water"] & d["valid"]
        y, g = Discs(d["discs"]).rasterise(water)
        i = sample(y, g)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, X=features.table(d["rgb"], water, i), y=y.ravel()[i], g=g.ravel()[i], i=i,
                 fold=spatial_folds(g, i, 200))  # fmt: skip
    z = np.load(f)
    return {k: z[k] for k in z.files}


def splits(level):
    """(held-out flight, training flights) of a test level."""
    for f in FLIGHTS:
        if level == "flight":
            yield f, [k for k in FLIGHTS if k != f]
        elif level == "site":
            yield f, [k for k in FLIGHTS if SITE[k] != SITE[f]]
