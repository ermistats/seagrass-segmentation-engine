"""Tree model on held-out blocks, flights and sites.

usage: benchmark_trees.py block|flight|site [centred] [plain]
writes runs/heldout/trees_LEVEL[_centred][_plain].npz, the probabilities at the labelled pixels
"""

import sys
import time

import numpy as np

from posimap.gbt import TreeModel, centre_levels
from posimap.metrics import confusion, scores
from samos import FLIGHTS, RUNS, SITE, splits, table


def rows(f, centre):
    t = table(f)
    return centre_levels(t["X"]) if centre else t["X"]


def main(level, augment=2, centre=False, threads=4):
    t0, out, models = time.time(), {}, {}
    (RUNS / "heldout").mkdir(parents=True, exist_ok=True)
    if level == "block":  # five folds of 50 m blocks inside each flight
        for f in FLIGHTS:
            t, p = table(f), np.zeros((len(table(f)["y"]), 5), np.float32)
            for k in range(5):
                a = t["fold"] != k
                p[~a] = TreeModel.fit(t["X"][a], t["y"][a], augment=0, threads=threads).predict(t["X"][~a], threads)
            out[f] = p
    else:
        for f, tr in splits(level):
            if tuple(tr) not in models:
                X = np.concatenate([rows(k, centre) for k in tr])
                y = np.concatenate([table(k)["y"] for k in tr])
                models[tuple(tr)] = TreeModel.fit(X, y, augment=augment, threads=threads)
            out[f] = models[tuple(tr)].predict(rows(f, centre), threads)
            if level == "site" and centre:  # kept for the maps of unseen flights
                models[tuple(tr)].save(RUNS / "heldout" / f"trees_not_{SITE[f]}.txt")
    tag = f"trees_{level}" + ("_centred" if centre else "") + ("_plain" if not augment and level != "block" else "")
    np.savez(RUNS / "heldout" / f"{tag}.npz", **out)
    cms = {f: confusion(table(f)["y"], out[f].argmax(1) + 1) for f in FLIGHTS}
    s = scores(sum(cms.values()))
    print(tag, f"agreement {100 * s['agreement']:.1f} F1 {s['canopy_f1']:.3f} {time.time() - t0:.0f} s",
          {f: round(100 * scores(c)["agreement"], 1) for f, c in cms.items()}, flush=True)  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], centre="centred" in sys.argv[2:], augment=0 if "plain" in sys.argv[2:] else 2)
