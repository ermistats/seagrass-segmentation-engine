"""Part B of benchmarks/drone/PROTOCOL.md: the frozen model against field points at Asprogiali."""

import json
from pathlib import Path

import cv2
import numpy as np
import shapefile
from pyproj import Transformer

from posimap.classes import CANOPY, HIDDEN, LAND, NODATA
from posimap.engine import WEIGHTS, Engine

DATA, OUT = Path("data/external/asprogiali"), Path("benchmarks/drone")
RADIUS = 3.0


def points(scene):
    r = shapefile.Reader(str(DATA / "points.shp"), encoding="utf-8")
    t = Transformer.from_crs("EPSG:4326", scene.crs, always_xy=True)
    h, w = scene.shape
    for s, rec in zip(r.shapes(), r.records()):
        c, q = scene.colrow(*t.transform(*s.points[0]))
        if 0 <= c < w and 0 <= q < h:
            yield c, q, rec.as_dict()


def circle(shape, c, r, radius):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(round(c)), int(round(r))), int(round(radius)), 1, -1)
    return m > 0


def auc(score, truth):
    a, b = score[truth], score[~truth]
    return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())


def evaluate(cls, prob, pts, radius):
    rows = []
    for c, r, habitat in pts:
        m = circle(cls.shape, c, r, radius)
        k = cls[m]
        seen = k[~np.isin(k, (NODATA, HIDDEN, LAND))]
        n = np.bincount(seen, minlength=6)
        call = "not decided" if 2 * len(seen) <= len(k) else "canopy" if n.argmax() == CANOPY else "other"
        w = prob[m].sum(1) > 0
        rows.append(
            dict(habitat=habitat, call=call, canopy_probability=float(prob[m][w, 0].mean()) if w.any() else None)
        )
    return rows


def summary(rows):
    d = [r for r in rows if r["call"] != "not decided"]
    truth = np.array([r["habitat"].startswith("Posidonia") for r in d])
    call = np.array([r["call"] == "canopy" for r in d])

    def s(t, c):
        tp, fp, fn, tn = (t & c).sum(), (~t & c).sum(), (t & ~c).sum(), (~t & ~c).sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            return dict(balanced=(tp / (tp + fn) + tn / (tn + fp)) / 2, precision=tp / (tp + fp), recall=tp / (tp + fn),
                        f1=2 * tp / (2 * tp + fp + fn), accuracy=(tp + tn) / len(t))  # fmt: skip

    rng = np.random.default_rng(0)
    boot = [s(truth[i], call[i]) for i in rng.integers(0, len(d), (2000, len(d)))]
    out = {k: dict(value=float(v), interval=[float(q) for q in np.nanpercentile([b[k] for b in boot], [2.5, 97.5])])
           for k, v in s(truth, call).items()}  # fmt: skip
    p = [r for r in rows if r["canopy_probability"] is not None]
    out["auc_all_points"] = auc(np.array([r["canopy_probability"] for r in p]),
                                np.array([r["habitat"].startswith("Posidonia") for r in p]))  # fmt: skip
    out["counts"] = {}
    for r in rows:
        c = out["counts"].setdefault(r["habitat"], {"canopy": 0, "other": 0, "not decided": 0})
        c[r["call"]] += 1
    return out


def main():
    m = Engine.open(DATA / "mosaic_025.tif", log=print)
    r = m.result()
    np.savez_compressed(
        DATA / "prediction.npz", cls=r["cls"], conf=r["conf"], canopy=np.round(m.prob[..., 0] * 255).astype(np.uint8)
    )
    raw = [(c, q, a) for c, q, a in points(m.scene)]
    print("points inside the image", len(raw))
    keep, dropped = [], 0
    for c, q, a in raw:
        if a["Comment"].strip().lower() == "deep limit":
            dropped += 1
        else:
            keep.append((c, q, a["Habitat"]))
    rows = evaluate(r["cls"], m.prob, keep, RADIUS / m.scene.res)
    sha = json.loads((WEIGHTS / "settings.json").read_text())["sha256"]
    out = dict(model=sha, points=len(rows), deep_limit_left_out=dropped,
               metrics=summary(rows), rows=rows, areas=r["areas"]["all"])  # fmt: skip
    (OUT / "external_asprogiali.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["metrics"], indent=1))


if __name__ == "__main__":
    main()
