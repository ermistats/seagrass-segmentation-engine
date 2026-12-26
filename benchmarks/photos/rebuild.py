"""West 3 rebuilt from its photographs by the 3-D chain -> benchmarks/photos/rebuild.json.

usage: rebuild.py PHOTOS TAGS PLAN PUBLISHED_MOSAIC WORK_FOLDER

PHOTOS   folder of the photographs (any size)
TAGS     folder with one JSON per photograph: file, lat, lon, rel_alt_m, yaw_deg, gimbal_pitch
PLAN     solution of the original bundle adjustment (npz), only to compare with
The original solver is lost; this shows that the new one takes its place. Steps: features, matches, common heading
error, bundle adjustment, a test on hidden tie points, surface, exposure, drawing with and without glare cleaning, and
the recognition engine (trained on the other site) on each mosaic.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pyproj import Transformer

from posimap import Engine
from posimap.photos import glare, render
from posimap.photos.bundle import Priors, heading_offset, solve, triangulate, turned
from posimap.photos.camera import Camera, Lens

sys.path.insert(0, "scripts")
from samos import flight, table  # noqa: E402

WIDTH, HEIGHT = 1536, 864
LENS = Lens.from_mm(14.45, 17.82, WIDTH, HEIGHT)
PRIORS = Priors(horizontal=2, height=0.5, yaw=3, level=4)


def tracks(images, xy, reach=110.0):
    """Tie points: SIFT features joined over photographs within ``reach`` metres. Returns photograph, point, pixel."""
    sift, even = cv2.SIFT_create(3000, contrastThreshold=0.01), cv2.createCLAHE(3.0, (8, 8))
    F = []
    for i in images:
        k, d = sift.detectAndCompute(even.apply(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)), None)
        F.append((np.float32([q.pt for q in k]), d))
    start = np.cumsum([0] + [len(f[0]) for f in F])
    parent = np.arange(start[-1])

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = 0
    for a in range(len(F)):
        for b in range(a + 1, len(F)):
            if np.hypot(*(xy[a] - xy[b])) > reach:
                continue
            m = [x for x, y in cv2.BFMatcher().knnMatch(F[a][1], F[b][1], k=2) if x.distance < 0.75 * y.distance]
            if len(m) < 15:
                continue
            g = np.array([(x.queryIdx, x.trainIdx) for x in m])
            _, inside = cv2.findHomography(F[a][0][g[:, 0]], F[b][0][g[:, 1]], cv2.RANSAC, 8)
            if inside is None or inside.sum() < 12:
                continue
            pairs += 1
            for p, q in g[inside.ravel() > 0]:
                r, s = root(start[a] + p), root(start[b] + q)
                if r != s:
                    parent[s] = r
    roots = np.array([root(x) for x in range(start[-1])])
    photo = np.repeat(np.arange(len(F)), np.diff(start))
    _, track, size = np.unique(roots, return_inverse=True, return_counts=True)
    use = np.flatnonzero(size[track] >= 2)
    key, first, n = np.unique(track[use] * 10_000 + photo[use], return_index=True, return_counts=True)
    twice = np.unique(key[n > 1] // 10_000)  # two features of one photograph in one track: a wrong match somewhere
    first = first[~np.isin(key // 10_000, twice)]
    use = use[first]
    _, pt = np.unique(track[use], return_inverse=True)
    return photo[use], pt, np.concatenate([f[0] for f in F])[use].astype(float), pairs


def hidden(cameras, cam, pt, uv, n, level=6.0):
    """Error in pixels at tie points the cameras were not adjusted to; only the points themselves are fitted."""
    fixed = Priors(1e-7, 1e-7, 1e-7, 1e-7, 1e-9, 1e-9, 1e-9, level)
    r = solve(cameras, triangulate(cameras, cam, pt, uv, n), cam, pt, uv, priors=fixed, rounds=1, steps=12)
    e = r.residual[np.isfinite(r.residual)]
    return dict(
        median=float(np.median(e)), p90=float(np.percentile(e, 90)), within_2_px=float((e < 2).mean()), n=len(e)
    )


def on_labels(e, result, shift):
    """Agreement with the labels of the flight; ``shift`` moves the mosaic onto the published one (metres)."""
    d, t = flight("west3"), table("west3")
    tr = d["meta"]["transform"]
    row, col = t["i"] // d["water"].shape[1], t["i"] % d["water"].shape[1]
    east, north = tr[2] + (col + 0.5) * 0.25, tr[5] - (row + 0.5) * 0.25
    c, r = e.scene.colrow(east - shift[0], north - shift[1])
    c, r = np.round(c).astype(int), np.round(r).astype(int)
    h, w = result["cls"].shape
    ok = (r >= 0) & (c >= 0) & (r < h) & (c < w)
    k = np.zeros(len(r), int)
    k[ok] = result["cls"][r[ok], c[ok]]
    k[k == 6] = 4  # the shoreline moves by a metre or two; such pixels say nothing about the seabed
    seen = k > 0
    return float((k == t["y"])[seen].mean())


def compare(a, ra, b, rb):
    """Same class within 10 to 150 m from shore, as it is and after the best shift of up to 2.5 m."""
    ta, tb = a.scene.transform, b.scene.transform
    dc0, dr0 = round((tb.c - ta.c) / 0.25), round((ta.f - tb.f) / 0.25)
    A, B, dist = ra["cls"], rb["cls"], ra["distance"]

    def same(dc, dr):
        r0, r1 = max(0, dr), min(A.shape[0], dr + B.shape[0])
        c0, c1 = max(0, dc), min(A.shape[1], dc + B.shape[1])
        x, y, d = A[r0:r1, c0:c1], B[r0 - dr : r1 - dr, c0 - dc : c1 - dc], dist[r0:r1, c0:c1]
        ok = (x > 0) & (x < 6) & (y > 0) & (y < 6) & (d > 10) & (d < 150)
        return float((x == y)[ok].mean())

    tries = {(sx, sy): same(dc0 + sx, dr0 + sy) for sx in range(-10, 11, 2) for sy in range(-10, 11, 2)}
    best = max(tries, key=tries.get)
    return tries[0, 0], tries[best], (best[0] * 0.25, -best[1] * 0.25)


def main(photos, tags, plan, published, work):
    work = Path(work)
    T = {j["file"]: j for j in (json.loads(f.read_text()) for f in Path(tags).glob("*.json"))}
    files = {f.name: f for f in Path(photos).rglob("*.JPG")}
    names = sorted(set(T) & set(files))
    images = [cv2.resize(cv2.cvtColor(cv2.imread(str(files[n])), cv2.COLOR_BGR2RGB), (WIDTH, HEIGHT),
                         interpolation=cv2.INTER_AREA) for n in names]  # fmt: skip
    to_map = Transformer.from_crs(4326, 32635, always_xy=True)
    xy = np.array([to_map.transform(T[n]["lon"], T[n]["lat"]) for n in names])
    t0 = time.time()
    cam, pt, uv, pairs = tracks(images, xy)
    out = dict(photographs=len(names), pairs=pairs, tie_points=int(pt.max() + 1), observations=len(uv))
    tagged = [
        Camera.from_angles(LENS, (*p, T[n]["rel_alt_m"]), T[n]["yaw_deg"], T[n]["gimbal_pitch"])
        for p, n in zip(xy, names)
    ]
    turn = heading_offset(tagged, cam, pt, uv)
    first = [turned(c, turn) for c in tagged]
    n = pt.max() + 1
    out.update(matching_seconds=round(time.time() - t0, 1), common_heading_error=round(turn, 1))

    z = np.load(plan)
    f, k1, k2 = (float(q) for q in z["intr"])
    lens = Lens(f, WIDTH, HEIGHT, k1, k2)
    old = {c["file"]: Camera(lens, np.array(c["C"]), np.array(c["R"])) for c in json.loads(str(z["cams"]))}
    hold = (np.random.default_rng(0).random(n) < 0.2)[pt]
    part = solve(first, triangulate(first, cam, pt, uv, n), cam[~hold], pt[~hold], uv[~hold], priors=PRIORS)
    test = cam[hold], pt[hold], uv[hold], n
    out["hidden_tie_points_px"] = {
        "tags": hidden(tagged, *test),
        "tags, heading corrected": hidden(first, *test),
        "original solution": hidden([old[q] for q in names], *test),
        "new solver": hidden(part.cameras, *test),
    }
    t0 = time.time()
    s = solve(first, triangulate(first, cam, pt, uv, n), cam, pt, uv, priors=PRIORS)
    out["solver"] = dict(seconds=round(time.time() - t0, 1), median_residual_px=float(np.median(s.residual[s.used])),
                         kept=float(s.used.mean()), focal_px=s.lens.focal, original_focal_px=f)  # fmt: skip

    ties = np.bincount(pt[s.used], minlength=n) >= 2
    ground = render.Surface(s.points[ties])
    factors = render.even_exposure(images, s.cameras, ground)

    def cleaned(k):
        c = glare.clean(images[k], s.cameras[k].pixel_size(-4.0))
        return c.image, c.weight

    folder = Path("runs/unseen/west")
    a = Engine.open(published, folder=folder, src_crs="EPSG:32635", cache="runs/engine_cache")
    ra = a.result()
    zone = "10-150 m from shore"
    out["engine"] = {"published mosaic": dict(agreement_with_labels=on_labels(a, ra, (0, 0)), **ra["areas"][zone])}
    for name, source in (("rebuilt", lambda k: (images[k], None)), ("rebuilt, glare cleaned", cleaned)):
        tif = work / f"{name.split(',')[-1].strip().replace(' ', '_')}.tif"
        t0 = time.time()
        info = render.draw(source, s.cameras, tif, "EPSG:32635", 0.125, ground, factors=factors)
        seconds = round(time.time() - t0)
        b = Engine.open(tif, folder=folder)
        rb = b.result()
        as_is, moved, shift = compare(a, ra, b, rb)
        row = dict(same_class=as_is, same_class_after_shift=moved, shift_m=shift, drawing_seconds=seconds)
        row.update(agreement_with_labels=on_labels(b, rb, shift), **info, **rb["areas"][zone])
        out["engine"][name] = row
        print(
            name, {k: v for k, v in out["engine"][name].items() if k.startswith(("same", "agree", "shift"))}, flush=True
        )
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "engine"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
