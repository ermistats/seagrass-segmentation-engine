"""Step 6. One test of the frozen model on field points outside Samos (protocol, section 7)."""

import json

import numpy as np
from config import EXTERNAL, HERE, WORK
from s5_fetch_external import RECORDS, positions, window_composite, windows
from scipy.stats import rankdata

from posimap.satellite.features import feature_stack
from posimap.satellite.grid import lonlat_to_xy
from posimap.satellite.mapping import predict_composite
from posimap.satellite.model import load_model
from posimap.satellite.validate import binary_metrics, blocks, bootstrap, point_groups

MAP = json.loads((HERE / "external_mapping.json").read_text())
AREAS = tuple(RECORDS)


def records(area):
    import shapefile

    with shapefile.Reader(str(EXTERNAL / area / "points.shp"), encoding="utf-8", encodingErrors="replace") as r:
        names = [f[0] for f in r.fields[1:]]
        return [dict(zip(names, q)) for q in r.records()]


def translate(area, rec):
    """1 present, 0 absent, or the reason for leaving the point out; and the bottom type."""
    m = MAP[area]
    value = (rec[m["field"]] or "").strip()
    kind = next((k for k, words in MAP["bottom_types"].items() if any(w in value for w in words)), "other")
    for field, bad in m.get("exclude_if", {}).items():
        if (rec[field] or "").strip() in bad:
            return "deep limit", kind
    if value in m["present"]:
        return 1, kind
    if value in m["absent"]:
        return 0, kind
    return m.get("exclude_values", {}).get(value, "no usable bottom"), kind


def auc(truth, score):
    t = np.asarray(truth, bool)
    if t.all() or not t.any():
        return float("nan")
    r = rankdata(score)
    return float((r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum()))


def collect(model):
    """One row per 10 m cell with field points, and the count of points left out by reason."""
    rows, out = [], {a: {} for a in AREAS}
    for area in AREAS:
        recs, pos = records(area), positions(area)
        for k, (grid, index) in enumerate(windows(area)):
            comp = window_composite(grid)
            canopy, visible = predict_composite(comp, model)
            green = feature_stack(comp, ("l_green",))["l_green"]
            x, y = lonlat_to_xy(pos[index, 0], pos[index, 1], grid.epsg)
            r, c = grid.rowcol(x, y)
            cells = {}
            for i, rr, cc in zip(index, r, c):
                label, kind = translate(area, recs[i])
                if not isinstance(label, int):
                    out[area][label] = out[area].get(label, 0) + 1
                    continue
                if not np.isfinite(canopy[rr, cc]):
                    why = "outside the satellite water mask" if comp.count[rr, cc] > 0 else "no imagery"
                    out[area][why] = out[area].get(why, 0) + 1
                    continue
                cells.setdefault((rr, cc), []).append((label, kind, recs[i]["Depth"]))
            for (rr, cc), v in cells.items():
                if len({a for a, _, _ in v}) > 1:
                    out[area]["points of one cell disagree"] = out[area].get("points of one cell disagree", 0) + len(v)
                    continue
                d = [q for _, _, q in v if q is not None]
                rows.append({
                    "area": area, "window": k, "x": grid.x0 + (cc + 0.5) * 10, "y": grid.y0 - (rr + 0.5) * 10,
                    "truth": v[0][0], "kind": v[0][1], "depth": float(np.mean(d)) if d else float("nan"),
                    "canopy": float(canopy[rr, cc]), "visible": float(visible[rr, cc]), "points": len(v),
                    "land_distance": float(comp.land_distance[rr, cc]), "l_green": float(green[rr, cc]),
                })  # fmt: skip
    return rows, out


def score(t, model, keep):
    k = np.flatnonzero(keep)
    truth, p = t["truth"][k].astype(bool), t["canopy"][k]

    def fn(i):
        m = binary_metrics(truth[i], p[i] >= model.threshold)
        return {**m, "roc_auc": auc(truth[i], p[i])}

    m = fn(np.arange(len(k)))
    # Areas are far apart, so a shift per area keeps their groups separate.
    shift = np.array([AREAS.index(a) for a in t["area"][k]]) * 1e7
    g = point_groups(t["x"][k] + shift, t["y"][k], 300.0)
    unit = "groups of points within 300 m"
    n = len(np.unique(g))
    if n < 8:
        g, unit = blocks(t["x"][k] + shift, t["y"][k], 150.0), "150 m blocks"
    ci = bootstrap(fn, g)
    return {
        **{q: (v if q in ("n", "positive") else {"value": v, "ci95": list(ci[q])}) for q, v in m.items()},
        "groups_300m": n, "interval_from": unit, "resampled_units": len(np.unique(g)),
    }  # fmt: skip


def table(rows):
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    model = load_model()
    frozen = json.loads((WORK / "frozen.json").read_text())
    assert model.info["sha256"] == frozen["sha256"], "the model is not the frozen one"
    rows, left = collect(model)
    t = table(rows)
    np.savez_compressed(WORK / "external_cells.npz", **t)
    seen = t["visible"] >= model.visible_threshold
    out = {"model_sha256": model.info["sha256"], "threshold": model.threshold}
    out |= {"points": {}, "main": {}, "all_in_water": {}}
    for area in (*AREAS, "pooled"):
        k = np.ones(len(rows), bool) if area == "pooled" else t["area"] == area
        out["main"][area] = score(t, model, k & seen)
        out["all_in_water"][area] = score(t, model, k)
        names = AREAS if area == "pooled" else (area,)
        lost = {}
        for a in names:
            for q, v in left[a].items():
                lost[q] = lost.get(q, 0) + v
        out["points"][area] = {
            "points": sum(len(positions(a)) for a in names), "excluded_points": lost, "cells": int(k.sum()),
            "cells_called_visible": int((k & seen).sum()), "share_called_visible": float(seen[k].mean()),
            "median_depth_visible": float(np.nanmedian(t["depth"][k & seen])),
            "median_depth_not_visible": float(np.nanmedian(t["depth"][k & ~seen])) if (k & ~seen).any() else None,
        }  # fmt: skip
    out["by_bottom_type"] = {
        a: {
            q: {"cells": int(j.sum()), "called_canopy": int((t["canopy"][j] >= model.threshold).sum()),
                "median_share": round(float(np.median(t["canopy"][j])), 3)}
            for q in np.unique(t["kind"]) if (j := seen & (t["kind"] == q) & ((t["area"] == a) | (a == "pooled"))).any()
        } for a in (*AREAS, "pooled")
    }  # fmt: skip
    edges = [0, 5, 10, 15, 20, 30, 100]
    right = (t["canopy"] >= model.threshold) == (t["truth"] == 1)
    out["by_depth"] = [
        {"depth_m": [lo, hi], "cells": int(j.sum()), "share_called_visible": round(float(seen[j].mean()), 3),
         "accuracy_visible": round(float(right[j & seen].mean()), 3) if (j & seen).any() else None}
        for lo, hi in zip(edges[:-1], edges[1:]) if (j := (t["depth"] >= lo) & (t["depth"] < hi)).any()
    ]  # fmt: skip
    (WORK / "external.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
