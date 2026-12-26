"""Step 10. Exploratory: done after the field points had been used once. The shipped model is not changed.

(a) every candidate of the Samos list, fitted on all of Samos, on the same field cells;
(b) the shipped model with the mean share of 3 x 3 cells, as a test of the position of the points;
(c) the field cells within 30 m and beyond 30 m from land;
(d) an intercept and a slope from 20 field cells of the same area, scored on the others.
"""

import json

import numpy as np
from config import WORK
from s3_samos import CANDIDATES, fit, target
from s5_fetch_external import RECORDS, window_composite, windows
from s6_external import auc
from scipy import ndimage

from posimap.satellite.features import FEATURE_SETS, feature_stack
from posimap.satellite.mapping import predict_composite
from posimap.satellite.model import MeanShare, SatelliteModel, load_model
from posimap.satellite.validate import binary_metrics


def scores(truth, p, area, thr):
    out = {}
    for a in (*RECORDS, "pooled"):
        k = np.ones(len(truth), bool) if a == "pooled" else area == a
        m = binary_metrics(truth[k], p[k] >= thr)
        out[a] = {"n": m["n"], "balanced_accuracy": m["balanced_accuracy"], "roc_auc": auc(truth[k], p[k])}
    return out


if __name__ == "__main__":
    model = load_model()
    with np.load(WORK / "external_cells.npz") as z:
        t = {k: z[k] for k in z.files}
    names = tuple(dict.fromkeys(FEATURE_SETS["shore"] + FEATURE_SETS["all"]))
    X, smooth = np.full((len(t["truth"]), len(names)), np.nan), np.full(len(t["truth"]), np.nan)
    for a in RECORDS:
        for k, (grid, _) in enumerate(windows(a)):
            j = np.flatnonzero((t["area"] == a) & (t["window"] == k))
            if not len(j):
                continue
            comp = window_composite(grid)
            r, c = grid.rowcol(t["x"][j], t["y"][j])
            f = feature_stack(comp, names)
            X[j] = np.stack([f[n][r, c] for n in names], 1)
            share, _ = predict_composite(comp, model)
            ok = np.isfinite(share)
            num = ndimage.uniform_filter(np.where(ok, share, 0.0), 3)
            smooth[j] = (num / np.maximum(ndimage.uniform_filter(ok.astype(float), 3), 1e-6))[r, c]
    seen = t["visible"] >= model.visible_threshold
    truth, area = t["truth"][seen] == 1, t["area"][seen]
    rows, y = target("canopy")
    out = {"candidates": {}}
    for c, (_, feats, _) in CANDIDATES.items():
        if feats == "extra" or c == "mean":  # needs bands that were not read here
            continue
        m, _ = fit(c, rows, y)
        p = m.predict(X[np.ix_(seen, [names.index(n) for n in FEATURE_SETS[feats]])])
        out["candidates"][c] = scores(truth, p, area, model.threshold)
    p = t["canopy"][seen]
    out["mean_of_3x3_cells"] = scores(truth, smooth[seen], area, model.threshold)
    near = t["land_distance"][seen] <= 30
    out["within_30_m_of_land"] = scores(truth[near], p[near], area[near], model.threshold)
    out["beyond_30_m_of_land"] = scores(truth[~near], p[~near], area[~near], model.threshold)
    base, rng = SatelliteModel(MeanShare(), MeanShare(), (), ()), np.random.default_rng(0)
    out["local_calibration_20_cells"] = {}
    for a in RECORDS:
        k, ba = np.flatnonzero(area == a), []
        for _ in range(200 if len(k) > 60 else 0):
            pick = rng.choice(k, 20, replace=False)
            rest = np.setdiff1d(k, pick)
            lo, sl = base.recalibrate(p[pick], truth[pick].astype(float)).calibration
            z = np.clip(p[rest], 1e-4, 1 - 1e-4)
            q = 1 / (1 + np.exp(-(lo + sl * np.log(z / (1 - z)))))
            ba.append(binary_metrics(truth[rest], q >= 0.5)["balanced_accuracy"])
        if ba:
            got = {"balanced_accuracy": float(np.nanmean(ba)), "sd": float(np.nanstd(ba))}
            out["local_calibration_20_cells"][a] = got
    (WORK / "exploratory.json").write_text(json.dumps(out, indent=1))
    parts = ("mean_of_3x3_cells", "within_30_m_of_land", "beyond_30_m_of_land")
    for g, d in (out["candidates"] | {k: out[k] for k in parts}).items():
        text = (f"{a} {v['n']} {v['balanced_accuracy']:.2f}/{v['roc_auc']:.2f}" for a, v in d.items())
        print(f"{g:22s}", "  ".join(text))
    print(out["local_calibration_20_cells"])
