"""Step 7. More about the frozen recipe on Samos: all three tests with intervals, each coast, the effect of
the position corrections, and a small local calibration. These are development results (protocol, change 5)."""

import json
import os
import sys

import numpy as np
from config import FLIGHTS, WORK
from s3_samos import evaluate, outer_splits, run, table, target
from s6_external import auc

from posimap.satellite.model import MeanShare, SatelliteModel
from posimap.satellite.validate import binary_metrics, block_splits, blocks, bootstrap, share_metrics


def predictions(role, name, level):
    _, y = target(role)
    p = np.full(len(y), np.nan)
    for _, tr, te in outer_splits(role, level):
        p[te] = run((role, name, np.flatnonzero(tr), np.flatnonzero(te), 3))
    return p


if __name__ == "__main__":
    frozen = json.loads((WORK / "frozen.json").read_text())["candidate"]
    if "--score-only" in sys.argv:  # used below with the table without position corrections
        _, y = target("canopy")
        out = {}
        for level in ("site", "flight"):
            p = predictions("canopy", frozen["canopy"], level)
            out[level] = {**binary_metrics(y > 0.5, p > 0.5), **share_metrics(y, p)}
        (WORK / "recipe_as_mapped.json").write_text(json.dumps(out, indent=1))
        sys.exit(0)

    t = table()
    out = {"candidate": frozen, "canopy": {}, "visible": {}}
    oof = np.load(WORK / "oof.npz")
    for role in ("canopy", "visible"):
        rows, y = target(role)
        g = blocks(t["x"][rows], t["y"][rows], 150.0)
        vis = t["visible"][rows] if role == "canopy" else None
        for level in ("site", "flight", "block"):
            p = oof[f"{role}_{level}_{frozen[role]}"].astype(float)
            res = {"pooled": evaluate(role, y, p, g, vis)}
            ci = bootstrap(lambda i, y=y, p=p: {"auc": auc(y[i] > 0.5, p[i])}, g)["auc"]
            res["pooled"]["roc_auc"] = {"value": auc(y > 0.5, p), "ci95": list(ci)}
            if level != "block":
                res["per_fold"] = {}
                for name, _, te in outer_splits(role, level):
                    m = evaluate(role, y[te], p[te], g[te], None if vis is None else vis[te])
                    m["roc_auc"] = auc(y[te] > 0.5, p[te])
                    res["per_fold"][name] = m
            out[role][level] = res

    # A few known cells of the new coast: intercept and slope only, 200 random draws per site.
    rows, y = target("canopy")
    p, site = oof[f"canopy_site_{frozen['canopy']}"].astype(float), t["site"][rows]
    base = SatelliteModel(MeanShare(), MeanShare(), (), ())
    rng = np.random.default_rng(0)
    out["local_calibration"] = {}
    for n in (0, 10, 20, 50):
        ba, r2 = [], []
        for _ in range(200 if n else 1):
            q, held = p.copy(), np.ones(len(y), bool)
            for s in (0, 1):
                k = np.flatnonzero(site == s)
                if n:
                    c = rng.choice(k, n, replace=False)
                    a, b = base.recalibrate(p[c], y[c]).calibration
                    z = np.clip(p[k], 1e-4, 1 - 1e-4)
                    q[k] = 1 / (1 + np.exp(-(a + b * np.log(z / (1 - z)))))
                    held[c] = False
            ba.append(binary_metrics(y[held] > 0.5, q[held] > 0.5)["balanced_accuracy"])
            r2.append(share_metrics(y[held], q[held])["r2"])
        out["local_calibration"][n] = {
            "balanced_accuracy": float(np.mean(ba)), "sd": float(np.std(ba)), "r2": float(np.mean(r2))
        }  # fmt: skip
    # The two flights of the earlier attempt (December 2026): 77.9 % in 150 m blocks, 69 to 73 % between them.
    codes, f = list(FLIGHTS), t["flight"][rows]
    a, b = (np.flatnonzero(f == codes.index(c)) for c in ("BAY", "MOU"))
    both = np.sort(np.r_[a, b])
    xy = np.stack([t["x"][rows], t["y"][rows]], 1)[both]
    pb = np.full(len(both), np.nan)
    for _, tr, te in block_splits(xy, 150.0, 5):
        pb[te] = run(("canopy", frozen["canopy"], both[tr], both[te], 3))
    out["two_flights"] = {
        name: {**binary_metrics(y[k] > 0.5, q > 0.5), **share_metrics(y[k], q)} for name, k, q in (
            ("West 3 to East 3", b, run(("canopy", frozen["canopy"], a, b, 3))),
            ("East 3 to West 3", a, run(("canopy", frozen["canopy"], b, a, 3))),
            ("150 m blocks", both, pb),
        )
    }  # fmt: skip
    if (WORK / "table_as_mapped.npz").exists():
        os.environ["POSIMAP_TABLE"] = "table_as_mapped.npz"
        import subprocess

        subprocess.run([sys.executable, __file__, "--score-only"], check=True)
        out["without_position_corrections"] = json.loads((WORK / "recipe_as_mapped.json").read_text())
    out["flights"] = {n: s for n, s in FLIGHTS.values()}
    (WORK / "recipe.json").write_text(json.dumps(out, indent=1))
    for role in ("canopy", "visible"):
        for level in ("site", "flight", "block"):
            m = out[role][level]["pooled"]
            print(role, level, {k: [round(x, 3) for x in (v["value"], *v["ci95"])] for k, v in m.items()
                                if k in ("balanced_accuracy", "r2", "spearman", "mae", "roc_auc")})  # fmt: skip
    print(json.dumps({k: out[k] for k in ("local_calibration", "two_flights")}, indent=1))
