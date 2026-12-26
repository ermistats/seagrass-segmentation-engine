"""Step 2. Labels and features of every labelled cell, for the standard composite and 12 random ones."""

import json
import sys
import time

import numpy as np
from config import BANDS, CACHE, DRONE, FLIGHTS, OFFSETS, S2_OFFSET, SAMOS, WORK
from s1_fetch_samos import samos_acquisitions

from posimap.satellite.composite import combine, load_overpasses, screen, select
from posimap.satellite.features import FEATURE_SETS, feature_stack
from posimap.satellite.labels import cell_labels, count_classes, load_drone_map

N_AUG, AUG_SIZE, SEED = 6, (4, 7), 20261226

if __name__ == "__main__":
    t0 = time.time()
    raw = "--as-mapped" in sys.argv  # without the position correction, for comparison only
    tag = "_as_mapped" if raw else ""
    counts = {}
    for code in FLIGHTS:
        cls, land, origin = load_drone_map(DRONE / f"{code}_v6.npz")
        move = (OFFSETS[code][0] + S2_OFFSET[0], OFFSETS[code][1] + S2_OFFSET[1])
        counts[code] = count_classes(cls, land, origin, SAMOS, (0.0, 0.0) if raw else move)
    lab = cell_labels(counts, (SAMOS.res / 0.25) ** 2)
    acq = samos_acquisitions()
    stats = [screen(a, SAMOS, CACHE) for a in acq]
    pick = select(stats)
    stack, ok, water, dist = load_overpasses(acq, SAMOS, BANDS, CACHE)
    names = tuple(dict.fromkeys(FEATURE_SETS["extra"] + FEATURE_SETS["all"]))
    comp = combine(stack, ok, water, dist, SAMOS, pick, [stats[i] for i in pick])
    std = feature_stack(comp, names)
    good = np.isfinite(std[names[0]])[lab.row, lab.col]
    n_all = len(lab)
    lab = lab.take(good)
    X = np.stack([std[n][lab.row, lab.col] for n in names], 1)
    rng = np.random.default_rng(SEED)
    aug = []
    for _ in range(N_AUG):
        idx = np.sort(rng.choice(len(acq), rng.integers(AUG_SIZE[0], AUG_SIZE[1] + 1), replace=False))
        f = feature_stack(combine(stack, ok, water, dist, SAMOS, idx), names)
        aug.append(np.stack([f[n][lab.row, lab.col] for n in names], 1))
    site = np.array([0 if s == "west" else 1 for _, s in FLIGHTS.values()])[lab.flight]
    x, y = SAMOS.centres()
    np.savez_compressed(
        WORK / f"table{tag}.npz", X=X, aug=np.stack(aug), names=np.array(names), site=site, x=x[lab.col], y=y[lab.row],
        **lab.__dict__,
    )  # fmt: skip
    np.savez_compressed(
        WORK / "composite.npz", water=water, dist=dist, count=comp.count,
        **{f"b_{k}": v for k, v in comp.bands.items()},
    )  # fmt: skip
    info = {
        "cells_labelled": n_all, "cells_in_satellite_water": len(lab),
        "cells_with_canopy_share": int(np.isfinite(lab.canopy).sum()),
        "per_flight": {
            FLIGHTS[c][0]: {
                "cells": int((lab.flight == i).sum()),
                "visible_cells": int((lab.visible[lab.flight == i] > 0.5).sum()),
                "canopy_share_cells": int(np.isfinite(lab.canopy[lab.flight == i]).sum()),
                "mean_canopy_share": round(float(np.nanmean(lab.canopy[lab.flight == i])), 4),
            } for i, c in enumerate(FLIGHTS)
        },
        "overpasses": [{**s.__dict__, "standard": i in pick} for i, s in enumerate(stats)],
        "deep_water_noise": comp.noise,
    }  # fmt: skip
    (WORK / f"table_info{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "overpasses"}, indent=1), f"{time.time() - t0:.0f} s")
