"""What the glare cleaning and the stacking do to real photographs -> benchmarks/photos/glare.json.

usage: glare.py FOLDER     (one subfolder per place, each with two or more photographs of that place)

Two photographs of one place share the seabed, not the water surface. After alignment their difference is surface
pattern, what they have in common is seabed (posimap.photos.shots.surface_noise). Both are measured on the water before
and after cleaning, in the band from 0.03 to 1 m. For stacking, one shot is left out and compared with the stack of
the others.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from posimap.photos import glare, shots

PIXEL = 0.04  # metres


def read(folder):
    return [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in sorted(folder.glob("*.JPG"))]


def alike(a, b, where):
    """Correlation of the detail between 0.03 and 1 m."""
    x, y = (shots.band(cv2.cvtColor(q, cv2.COLOR_RGB2GRAY).astype(np.float32), 0.4, 0.5 / PIXEL)[where] for q in (a, b))
    return float(np.corrcoef(x, y)[0, 1])


def main(root):
    rows, skipped = [], 0
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        im = read(folder)
        pair = next(((k, H) for k in range(1, len(im)) if (H := shots.align(im[0], im[k], PIXEL)[0]) is not None), None)
        if pair is None:
            skipped += 1  # open water without any seabed to align on
            continue
        k, H = pair
        h, w = im[0].shape[:2]

        def moved(x, H=H, size=(w, h)):
            return cv2.warpPerspective(x, H, size)

        water = glare.water_mask(im[0]) & (moved(np.ones((h, w), np.uint8)) > 0)
        water = cv2.erode(water.astype(np.uint8), np.ones((25, 25))) > 0
        a, b = glare.clean(im[0], PIXEL), glare.clean(im[k], PIXEL)
        n0, d0 = shots.surface_noise(im[0], moved(im[k]), PIXEL, water)
        n1, d1 = shots.surface_noise(a.image, moved(b.image), PIXEL, water)
        row = dict(shots=len(im), noise=n0, noise_cleaned=n1, seabed=d0, seabed_cleaned=d1)
        s = shots.stack(im, PIXEL)
        if len(s.used) >= 3:  # the last aligned shot is left out; how well do one shot and the stack predict it?
            last, where = s.layers[-1], water & s.valid
            rest = shots.stack([im[q] for q in s.used[:-1]], PIXEL)
            row.update(stacked=len(rest.used), like_left_out_shot=[alike(x, last, where) for x in (im[0], rest.image)])
        rows.append(row)
        print({q: np.round(v, 2).tolist() for q, v in row.items()}, flush=True)

    def spread(a, b):
        q = np.array([r[a] / r[b] for r in rows if a in r])
        return dict(median=float(np.median(q)), lowest=float(q.min()), highest=float(q.max()), places=len(q))

    out = dict(
        places=len(rows),
        places_without_visible_seabed=skipped,
        surface_pattern_left=spread("noise_cleaned", "noise"),
        seabed_detail_left=spread("seabed_cleaned", "seabed"),
        rows=rows,
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main(sys.argv[1])
