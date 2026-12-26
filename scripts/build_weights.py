"""The shipped drone model: trees and network trained on all six Samos flights -> src/posimap/weights/."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from benchmark_drone import choose, net, trees
from posimap.gbt import TreeModel, centre_levels
from samos import FLIGHTS, RUNS, table

OUT = Path("src/posimap/weights")

if __name__ == "__main__":
    T = [table(f) for f in FLIGHTS]
    X, y = np.concatenate([centre_levels(t["X"]) for t in T]), np.concatenate([t["y"] for t in T])
    TreeModel.fit(X, y, augment=2).save(OUT / "trees.txt")
    shutil.copyfile(RUNS / "net" / "r18_all" / "net.pt", OUT / "net.pt")
    w, t = choose(trees("site"), net("site"), FLIGHTS)  # from held-out sites, pooled
    s = dict(
        net_weight=w,
        temperature=round(t, 3),
        centre=True,
        trained_on=list(FLIGHTS),
        discs=int(sum(len(np.unique(q["g"])) for q in T)),
    )
    s["sha256"] = {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in ("trees.txt", "net.pt")}
    (OUT / "settings.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
