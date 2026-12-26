"""What a few labels add on scenes the model never saw -> benchmarks/drone/adapt.json.

The discs of a held-out flight (level "new site") are split at random into a pool and a test half, eight times.
Labels come from the pool only, and every method is scored on the same test half:
  none       the combined model as it is
  random     correction of the combined model, k discs drawn at random
  suggested  the same, k discs picked as the program suggests places: uncertain and spread out
  scratch    a tree model trained on k random discs alone (three splits)
Needs runs/heldout/site.npz from benchmark_drone.py.
"""

import json
from pathlib import Path

import numpy as np

from posimap import adapt, features
from posimap.gbt import TreeModel
from posimap.metrics import confusion, scores
from samos import FLIGHTS, RUNS, flight, table

SIZES, REPS = (10, 20, 40, 80), 8


def background(f):
    p = RUNS / "tables" / f"{f}_water.npy"
    if not p.exists():
        d = flight(f)
        w = d["water"] & d["valid"]
        i = np.random.default_rng(0).choice(np.flatnonzero(w), 20_000, replace=False)
        np.save(p, features.table(d["rgb"], w, i))
    return np.load(p)


def ranking(p0, t, width, pool, n, reach=240):
    """The pool in the order of adapt.suggest: greedy by entropy, damped around places already taken."""
    e = -(p0 * np.log(np.clip(p0, 1e-6, 1))).sum(1)
    score = np.array([e[t["g"] == g].mean() for g in pool])
    xy = np.array([[(t["i"][t["g"] == g] % width).mean(), (t["i"][t["g"] == g] // width).mean()] for g in pool])
    out = []
    for _ in range(min(n, len(pool))):
        j = int(score.argmax())
        out.append(pool[j])
        score = score * (1 - np.exp(-((xy - xy[j]) ** 2).sum(1) / (2 * (reach / 2) ** 2)))
        score[j] = -1
    return np.array(out)


def main():
    base, out = np.load(RUNS / "heldout" / "site.npz"), []
    for f in FLIGHTS:
        t, p0, b, width = table(f), base[f], background(f), flight(f)["water"].shape[1]
        for r in range(REPS):
            u = np.random.default_rng(r).permutation(np.unique(t["g"]))
            pool, test = u[: len(u) // 2], np.isin(t["g"], u[len(u) // 2 :])
            order = {"random": pool, "suggested": ranking(p0, t, width, pool, max(SIZES))}
            tries = {("none", 0): p0[test]}
            for k in SIZES:
                for how, o in order.items():
                    s = np.isin(t["g"], o[:k])
                    c = adapt.fit(p0[s], t["X"][s], t["y"][s], t["g"][s], b)
                    tries[how, k] = c.apply(p0[test], t["X"][test])
                if r < 3:
                    s = np.isin(t["g"], pool[:k])
                    tries["scratch", k] = TreeModel.fit(t["X"][s], t["y"][s], threads=4).predict(t["X"][test], 4)
            for (how, k), p in tries.items():
                out.append((how, k, r, confusion(t["y"][test], p.argmax(1) + 1)))
    rows = []
    for how, k in [("none", 0)] + [(h, k) for h in ("random", "suggested", "scratch") for k in SIZES]:
        by = [sum(c for h, n, q, c in out if (h, n, q) == (how, k, r)) for r in range(REPS)]
        s, a = scores(sum(by)), [scores(c)["agreement"] for c in by if not np.isscalar(c)]
        rows.append(dict(how=how, discs=k, agreement=s["agreement"], canopy_f1=s["canopy_f1"], splits=[min(a), max(a)]))
        span = f"({100 * min(a):.1f}-{100 * max(a):.1f})"
        print(f"{how:10s} {k:3d} {100 * s['agreement']:.1f} {span} F1 {s['canopy_f1']:.3f}", flush=True)
    Path("benchmarks/drone/adapt.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
