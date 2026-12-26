"""The finished maps of unseen flights against the labels -> benchmarks/drone/maps.json.

benchmark_drone.py scores the probabilities. Here the map itself is scored, after smoothing, sieve and shoreline,
with and without the withdrawal of offshore islands (post.withdraw_offshore). A labelled water pixel that the map
calls land counts as wrong. Also: areas, and agreement with the published map.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from open_samos import source
from posimap.metrics import confusion, scores
from samos import FLIGHTS, flight, table


def on_flight(e, a, d, fill=0):
    """A raster of the engine on the grid of the prepared flight."""
    t, tr = d["meta"]["transform"], e.scene.transform
    c, r = round((tr.c - t[2]) / 0.25), round((t[5] - tr.f) / 0.25)
    out = np.full(d["water"].shape, fill, a.dtype)
    h, w = out.shape
    r0, c0 = max(r, 0), max(c, 0)
    part = a[r0 - r : h - r, c0 - c : w - c]
    out[r0 : r0 + part.shape[0], c0 : c0 + part.shape[1]] = part
    return out


def main():
    out, total = {}, {}
    for f in FLIGHTS:
        d, t = flight(f), table(f)
        e = source(f, True)(lambda s: None)
        row = {}
        for name, on in (("without", False), ("map", True)):
            e.settings = replace(e.settings, withdraw_offshore=on)
            r = e.result()
            c = on_flight(e, r["cls"], d)
            p = c.ravel()[t["i"]].astype(int)
            wrong = (p < 1) | (p > 5)
            p[wrong] = np.where(t["y"][wrong] == 1, 2, 1)
            cm = confusion(t["y"], p)
            total[name] = total.get(name, 0) + cm
            row[name] = scores(cm)
        zone = d["water"] & d["valid"] & (d["d"] > 10) & (d["d"] <= 150) & (d["cls"] > 0)
        row["same class as the published map"] = float((c == d["cls"])[zone].mean())
        row["areas 10-150 m"] = r["areas"]["10-150 m from shore"]
        out[f] = row
        print(f, *(f"{n} {100 * row[n]['agreement']:.1f}" for n in ("without", "map")), flush=True)
    out["all"] = {n: scores(cm) for n, cm in total.items()}
    print({n: (round(s["agreement"], 4), round(s["canopy_f1"], 3)) for n, s in out["all"].items()})
    Path("benchmarks/drone/maps.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
