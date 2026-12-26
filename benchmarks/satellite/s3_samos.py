"""Step 3. Nested evaluation on Samos: leave one site out, leave one flight out, 150 m blocks."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from config import FLIGHTS, WORK

from posimap.satellite.features import FEATURE_SETS
from posimap.satellite.model import Blend, BoostedShare, LinearShare, MeanShare
from posimap.satellite.validate import (
    binary_metrics,
    block_splits,
    blocks,
    bootstrap,
    holdout_splits,
    share_metrics,
)  # fmt: skip

CANDIDATES = {
    "mean": ("mean", "spectral", False),
    "lin_spectral": ("linear", "spectral", False),
    "lin_shore": ("linear", "shore", False),
    "lin_ratio": ("linear", "ratio", False),
    "gbm_spectral": ("gbm", "spectral", False),
    "gbm_shore": ("gbm", "shore", False),
    "gbm_extra": ("gbm", "extra", False),
    "gbm_ratio": ("gbm", "ratio", False),
    "gbm_all": ("gbm", "all", False),
    "gbm_shore_aug": ("gbm", "shore", True),
    "gbm_ratio_aug": ("gbm", "ratio", True),
    "blend_shore_aug": ("blend", "shore", True),
    "blend_ratio": ("blend", "ratio", False),
    "blend_ratio_aug": ("blend", "ratio", True),
    "blend_all": ("blend", "all", False),
}
GAP = 50.0
_T = {}


def table():
    if not _T:
        with np.load(WORK / os.environ.get("POSIMAP_TABLE", "table.npz"), allow_pickle=False) as z:
            _T.update({k: z[k] for k in z.files})
        _T["index"] = {n: i for i, n in enumerate(_T["names"])}
        _T["xy"] = np.stack([_T["x"], _T["y"]], 1)
    return _T


def target(role):
    """Rows and values of a target: canopy share where it exists, visible share everywhere."""
    t = table()
    rows = np.flatnonzero(np.isfinite(t["canopy"])) if role == "canopy" else np.arange(len(t["row"]))
    return rows, t[role][rows]


def make(name, seeds=3):
    kind, feats, aug = CANDIDATES[name]
    one = {"num_threads": 1}
    model = {
        "mean": MeanShare, "linear": LinearShare,
        "gbm": lambda: BoostedShare(n_seeds=seeds, params=one),
        "blend": lambda: Blend([LinearShare(), BoostedShare(n_seeds=seeds, params=one)]),
    }[kind]()  # fmt: skip
    return model, FEATURE_SETS[feats], aug


def fit(name, rows, y, seeds=3):
    t = table()
    model, feats, aug = make(name, seeds)
    cols = [t["index"][f] for f in feats]
    if aug:
        X = np.concatenate([a[np.ix_(rows, cols)] for a in t["aug"]])
        return model.fit(X, np.tile(y, len(t["aug"]))), cols
    return model.fit(t["X"][np.ix_(rows, cols)], y), cols


def run(job):
    """Fit one candidate on ``train`` rows and predict ``test`` rows of a target."""
    role, name, train, test, seeds = job
    rows, y = target(role)
    model, cols = fit(name, rows[train], y[train], seeds)
    return model.predict(table()["X"][np.ix_(rows[test], cols)])


def flight_splits(role, allowed):
    """Leave-one-flight-out splits inside the cells of ``allowed`` (a mask over the target rows)."""
    t = table()
    rows, _ = target(role)
    k = np.flatnonzero(allowed)
    r = rows[k]
    for f, tr, te in holdout_splits(t["xy"][r], t["flight"][r], t["covered_by"][r], GAP):
        if tr.any() and te.any():
            yield f, k[tr], k[te]


def outer_splits(role, level):
    t = table()
    rows, _ = target(role)
    xy = t["xy"][rows]
    if level == "site":
        for g, tr, te in holdout_splits(xy, t["site"][rows]):
            yield ("west", "east")[g], tr, te
    elif level == "flight":
        for g, tr, te in holdout_splits(xy, t["flight"][rows], t["covered_by"][rows], GAP):
            yield list(FLIGHTS.values())[g][0], tr, te
    else:
        for g, tr, te in block_splits(xy, 150.0, 5):
            yield f"fold {g + 1}", tr, te


def select_and_predict(role, level, ex):
    """Nested selection for every outer fold; also the outer predictions of every candidate."""
    rows, y = target(role)
    oof = {n: np.full(len(y), np.nan) for n in (*CANDIDATES, "selected")}
    folds, jobs, keys = [], [], []
    for name, tr, te in outer_splits(role, level):
        inner = list(flight_splits(role, tr))
        folds.append((name, tr, te, inner))
        for c in CANDIDATES:
            for i, (_, a, b) in enumerate(inner):
                jobs.append((role, c, a, b, 1))
                keys.append((name, c, i))
            jobs.append((role, c, np.flatnonzero(tr), np.flatnonzero(te), 3))
            keys.append((name, c, None))
    res = dict(zip(keys, ex.map(run, jobs, chunksize=1)))
    report = []
    for name, tr, te, inner in folds:
        score = {
            c: float(np.mean([np.sqrt(np.mean((res[name, c, i] - y[b]) ** 2)) for i, (_, _, b) in enumerate(inner)]))
            for c in CANDIDATES
        }
        best = min(score, key=score.get)
        for c in CANDIDATES:
            oof[c][te] = res[name, c, None]
        oof["selected"][te] = oof[best][te]
        report.append({"fold": name, "train_cells": int(tr.sum()), "test_cells": int(te.sum()), "selected": best,
                       "inner_rmse": {k: round(v, 4) for k, v in score.items()}})  # fmt: skip
    return oof, report


def evaluate(role, y, p, groups=None, visible=None):
    """Metrics of one set of cells; with ``groups`` also intervals."""

    def fn(i):
        out = {**binary_metrics(y[i] > 0.5, p[i] > 0.5), **share_metrics(y[i], p[i])}
        if visible is not None:
            out["area_true_ha"] = float((y[i] * visible[i]).sum() * 0.01)
            out["area_predicted_ha"] = float((p[i] * visible[i]).sum() * 0.01)
        return out

    m = fn(np.arange(len(y)))
    if groups is None:
        return m
    ci = bootstrap(fn, groups)
    return {k: {"value": v, "ci95": list(ci[k])} if k not in ("n", "positive") else v for k, v in m.items()}


def show(name, m):
    keys = ("balanced_accuracy", "accuracy", "f1", "r2", "spearman", "rmse", "bias")
    print(f"      {name:18s}", "  ".join(f"{k} {m[k]:.3f}" for k in keys), flush=True)


def main():
    t0 = time.time()
    out, keep = {}, {}
    with ProcessPoolExecutor(5) as ex:
        for role in ("canopy", "visible"):
            rows, y = target(role)
            t = table()
            g = blocks(t["x"][rows], t["y"][rows], 150.0)
            vis = t["visible"][rows] if role == "canopy" else None
            out[role] = {}
            for level in ("site", "flight", "block"):
                oof, rep = select_and_predict(role, level, ex)
                res = {"folds": rep, "pooled": evaluate(role, y, oof["selected"], g, vis), "per_fold": {}}
                fl = np.array([f for f, *_ in outer_splits(role, level)])
                for name, _, te in outer_splits(role, level):
                    res["per_fold"][name] = evaluate(
                        role, y[te], oof["selected"][te], g[te] if level != "block" else None,
                        None if vis is None else vis[te])  # fmt: skip
                res["candidates"] = {c: evaluate(role, y, oof[c]) for c in CANDIDATES}
                out[role][level] = res
                keep.update({f"{role}_{level}_{c}": v.astype(np.float32) for c, v in oof.items()})
                m = res["pooled"]
                print(f"{role:8s}{level:7s} folds {list(fl)} selected {[r['selected'] for r in rep]}")
                show("selected", {k: v["value"] if isinstance(v, dict) else v for k, v in m.items()})
                print("      interval of BA", np.round(m["balanced_accuracy"]["ci95"], 3), f"{time.time() - t0:.0f} s")
                for c, v in res["candidates"].items():
                    show(c, v)
    (WORK / "samos.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(WORK / "oof.npz", **keep)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
