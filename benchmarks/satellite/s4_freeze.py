"""Step 4. Freeze the model: choose the recipe that transfers best between the two sites (protocol,
change 5), fit it on all cells, set the point threshold and save it."""

import json

import numpy as np
from config import FLIGHTS, HERE, WEIGHTS, WORK
from s3_samos import CANDIDATES, fit, outer_splits, table, target

from posimap.satellite.features import FEATURE_SETS
from posimap.satellite.model import SatelliteModel
from posimap.satellite.validate import best_threshold

if __name__ == "__main__":
    t = table()
    with np.load(WORK / "oof.npz") as z:
        oof = {k: z[k] for k in z.files}
    models, chosen, scores = {}, {}, {}
    for role in ("canopy", "visible"):
        rows, y = target(role)
        folds = [te for _, _, te in outer_splits(role, "site")]
        s = {
            c: float(np.mean([np.sqrt(np.mean((oof[f"{role}_site_{c}"][k] - y[k]) ** 2)) for k in folds]))
            for c in CANDIDATES
        }
        chosen[role] = min(s, key=s.get)
        scores[role] = {k: round(v, 4) for k, v in s.items()}
        models[role], _ = fit(chosen[role], rows, y)

    rows, m = target("canopy")
    p = oof[f"canopy_flight_{chosen['canopy']}"]
    v = oof[f"visible_flight_{chosen['visible']}"][rows]
    n = t["n_visible"][rows].astype(float)
    k = v >= 0.5
    thr = best_threshold(
        np.r_[np.ones(k.sum()), np.zeros(k.sum())], np.r_[p[k], p[k]], np.r_[(n * m)[k], (n * (1 - m))[k]]
    )
    info = {
        "sensor": "Sentinel-2 L2A, collection sentinel-2-c1-l2a, median of 8 calm overpasses, September to December",
        "labels": "drone class maps of six flights on Samos, November 2026",
        "flights": [a for a, _ in FLIGHTS.values()],
        "cells": {"canopy": len(rows), "visible": len(t["row"])},
        "candidate": chosen, "selection_rmse": scores,
    }  # fmt: skip
    sat = SatelliteModel(
        models["canopy"], models["visible"], FEATURE_SETS[CANDIDATES[chosen["canopy"]][1]],
        FEATURE_SETS[CANDIDATES[chosen["visible"]][1]], round(thr, 3), 0.5, info,
    )  # fmt: skip
    sha = sat.save(WEIGHTS)
    out = {"sha256": sha, "threshold": sat.threshold, "candidate": chosen, "selection_rmse": scores}
    (WORK / "frozen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), HERE)
