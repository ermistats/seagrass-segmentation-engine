"""Every number of the drone benchmark (part A of benchmarks/drone/PROTOCOL.md) -> benchmarks/drone/results.json.

Needs runs/heldout/trees_{block,flight,site}[_centred].npz from benchmark_trees.py and the network runs of
train_samos_net.py: r18_not_{site}, r18_not_{site}_s1 and r18_not_{flight}.
"""

import json
from pathlib import Path

import numpy as np

from posimap import metrics
from posimap.engine import combine
from samos import FLIGHTS, RUNS, SITE, table

OUT = Path("benchmarks/drone")
WEIGHTS = np.round(np.arange(0, 1.01, 0.05), 2)
OTHER = {"west": "east", "east": "west"}
Y = {f: table(f)["y"] for f in FLIGHTS}


def net(level, suffix=""):
    out = {}
    for f in FLIGHTS:
        z = np.load(RUNS / "net" / f"r18_not_{SITE[f] if level == 'site' else f}{suffix}" / f"{f}.npz")
        p = z["p"][:, :5]
        out[f] = p / np.maximum(p.sum(1, keepdims=True), 1e-6)
    return out


def trees(level, centred=True):
    z = np.load(RUNS / "heldout" / f"trees_{level}{'_centred' if centred else ''}.npz")
    return {f: z[f] for f in FLIGHTS}


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y.astype(int) - 1], 1e-6, 1)).mean())


def choose(t, n, flights):
    """Weight of the network and temperature with the smallest log loss on the labels of ``flights``."""
    y = np.concatenate([Y[f] for f in flights])
    a, b = (np.concatenate([q[f] for f in flights]) for q in (t, n))
    w = min(WEIGHTS, key=lambda w: nll(combine([a, b], [1 - w, w]) if 0 < w < 1 else (b if w else a), y))
    return float(w), metrics.fit_temperature(combine([a, b], [1 - w, w]), y)


def combined(t, n):
    """Weight and temperature of a site are those chosen at the other site."""
    pick = {s: choose(t, n, [f for f in FLIGHTS if SITE[f] == s]) for s in OTHER}
    out = {}
    for f in FLIGHTS:
        w, T = pick[OTHER[SITE[f]]]
        out[f] = metrics.temper(combine([t[f], n[f]], [1 - w, w]), T)
    return out, {s: dict(net_weight=pick[OTHER[s]][0], temperature=round(pick[OTHER[s]][1], 3)) for s in OTHER}


def report(p, interval=True):
    y = np.concatenate([Y[f] for f in FLIGHTS])
    c = np.concatenate([p[f].argmax(1) + 1 for f in FLIGHTS])
    g = np.concatenate([1000 * i + table(f)["g"] for i, f in enumerate(FLIGHTS)])
    cm = metrics.confusion(y, c)
    r = metrics.scores(cm)
    if interval:
        r["interval"] = {k: metrics.grouped_interval(y, c, g, k) for k in ("agreement", "canopy_f1", "balanced")}
        r["confusion"] = cm.tolist()
    r["by_flight"] = {f: metrics.scores(metrics.confusion(Y[f], p[f].argmax(1) + 1)) for f in FLIGHTS}
    return r


def main():
    R = {"flights": {f: dict(discs=len(np.unique(table(f)["g"])), pixels=len(Y[f])) for f in FLIGHTS}, "levels": {}}
    R["levels"]["same flight"] = {"trees, own labels": report(trees("block", centred=False))}
    for level, name in (("flight", "new flight"), ("site", "new site")):
        t, n = trees(level), net(level)
        c, pick = combined(t, n)
        R["levels"][name] = {"trees": report(t), "network": report(n), "combined": report(c)}
        R["levels"][name]["chosen at the other site"] = pick
        np.savez(RUNS / "heldout" / f"{level}.npz", **c)
        if level == "site":
            R["trees without augmentation or centring"] = report(trees("site_plain", centred=False), False)
            y, p = np.concatenate([Y[f] for f in FLIGHTS]), np.concatenate([c[f] for f in FLIGHTS])
            hit = p.argmax(1) + 1 == y
            R["confidence"] = dict(
                calibration_error=metrics.calibration_error(p, y),
                agreement_by_share_kept=metrics.risk_coverage(p.max(1), hit),
            )
            s1 = net("site", "_s1")
            c1, _ = combined(t, s1)
            R["second seed"] = {"network": report(s1, False), "combined": report(c1, False)}
            iou = {f: float(np.load(RUNS / "net" / f"r18_not_{SITE[f]}" / f"{f}.npz")["land_iou"]) for f in FLIGHTS}
            R["land_iou"] = iou
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    for lv, m in R["levels"].items():
        for k, r in m.items():
            if "agreement" in r:
                a, b = (r["interval"][q] for q in ("agreement", "canopy_f1"))
                line = f"{lv:12s} {k:18s} {100 * r['agreement']:.1f} ({100 * a[0]:.1f}-{100 * a[1]:.1f})"
                print(line, f"F1 {r['canopy_f1']:.3f} ({b[0]:.3f}-{b[1]:.3f}) mean recall {100 * r['balanced']:.1f}")
    print(json.dumps({k: R[k] for k in ("confidence", "land_iou")}))
    print({k: (round(v["agreement"], 3), round(v["canopy_f1"], 3)) for k, v in R["second seed"].items()})


if __name__ == "__main__":
    main()
