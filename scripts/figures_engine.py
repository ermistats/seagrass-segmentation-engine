"""How the engine reads a place, and its maps of all six flights -> docs/img/.

Every flight is mapped by the engine that was trained on the other site only. Needs what open_samos.py --unseen needs.
"""

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from figures_drone import BLUE, GREY, INK, OUT, TITLE
from open_samos import source
from posimap import features
from posimap.classes import CLASSES, COLOURS, LAND, WATER_CLASSES
from samos import FLIGHTS

LUT = np.full((256, 3), 255, np.uint8)
for _k in WATER_CLASSES:
    LUT[_k] = COLOURS[_k]


def engine(name):
    return source(name, True)(lambda s: print(name, s, flush=True))


def photo(e, gain=1.15):
    empty = cv2.morphologyEx((~e.scene.valid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    return np.where(empty[..., None], 255, np.clip(e.scene.rgb * gain, 0, 255)).astype(np.uint8)


def painted(e, cls):
    """Class colours on the water, a faint photograph on land."""
    land = (cls == LAND) & e.scene.valid
    return np.where(land[..., None], (0.35 * e.scene.rgb + 0.65 * 255).astype(np.uint8), LUT[cls])


def frame(e, near=160):
    d = cv2.distanceTransform((~e.land).astype(np.uint8), cv2.DIST_L2, 5) * e.scene.res
    r, c = np.where((e.water | e.land) & (d < near))
    return slice(r.min(), r.max()), slice(c.min(), c.max())


# ---------------------------------------------------------------- all areas


def areas():
    """One sheet per site; all pictures of a sheet have the same scale. Layout in metres."""
    E = {n: engine(n) for n in FLIGHTS}
    pics = {}
    for n, e in E.items():
        s, r = frame(e), e.result()
        pics[n] = (photo(e)[s], painted(e, r["cls"])[s])
        for k, a in zip(("photo", "map"), pics[n]):
            f = OUT / "areas" / f"{n}_{k}.jpg"
            f.parent.mkdir(parents=True, exist_ok=True)
            z = 1600 / max(a.shape[:2])
            a = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else a
            cv2.imwrite(str(f), cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    size = {n: (p[0].shape[1] * 0.25, p[0].shape[0] * 0.25) for n, p in pics.items()}
    gap, head = 45, 60

    def sheet(site, columns, file):
        """columns: lists of (flight, 'side' | 'stack')."""
        x, boxes, bottom = 0, [], 0
        for col in columns:
            y, width = 0, 0
            for n, how in col:
                w, h = size[n]
                y += head
                boxes.append((n, 0, x, y, w, h))
                boxes.append((n, 1, x + w + gap, y, w, h) if how == "side" else (n, 1, x, y + h + gap, w, h))
                y += (h if how == "side" else 2 * h + gap) + gap
                width = max(width, 2 * w + gap if how == "side" else w)
            x, bottom = x + width + 2.2 * gap, max(bottom, y)
        W, H = x - 2.2 * gap, bottom + 60
        fig = plt.figure(figsize=(12, 12 * H / W))
        for n, k, a, b, w, h in boxes:
            ax = fig.add_axes((a / W, 1 - (b + h) / H, w / W, h / H))
            ax.imshow(pics[n][k], aspect="auto", interpolation="antialiased")
            ax.axis("off")
            if k == 0:
                fig.text(a / W, 1 - (b - 14) / H, TITLE[n], fontsize=12.5, weight="bold", va="bottom")
        fig.add_artist(plt.Line2D([0, 200 / W], [16 / H, 16 / H], color=INK, lw=3, solid_capstyle="butt"))
        fig.text(212 / W, 16 / H, "200 m", va="center", fontsize=10.5)
        keys = [Patch(fc=LUT[c] / 255, ec="#9fb3c8", lw=0.6, label=CLASSES[c].capitalize()) for c in WATER_CLASSES]
        fig.legend(
            handles=keys,
            loc="lower right",
            ncol=5,
            frameon=False,
            bbox_to_anchor=(1.0, 0),
            fontsize=10.5,
            borderaxespad=0,
        )
        fig.savefig(OUT / file, dpi=170)
        plt.close(fig)
        print(site, "sheet", round(W), "x", round(H), "m")

    sheet("west", [[("west1", "side")], [("west2", "stack"), ("west3", "side")]], "areas_west.png")
    sheet("east", [[("east2", "side"), ("east1", "side")], [("east3", "stack")]], "areas_east.png")


# ---------------------------------------------------------------- inside the engine


def inside(name="east1", centre=None, side=150):
    e = engine(name)
    n = int(side / 0.25)
    if centre is None:  # the window with the most even mix of classes, near the shore
        c = e.result()["cls"]
        best = (-1, None)
        for r in range(0, c.shape[0] - n, 80):
            for q in range(0, c.shape[1] - n, 80):
                w = c[r : r + n, q : q + n]
                if (w == 0).mean() > 0.02:
                    continue
                p = np.bincount(w.ravel(), minlength=7)[[1, 2, 3, 4, 6]] / w.size
                p = p[p > 0]
                h = -(p * np.log(p)).sum()
                best = max(best, (h, (r, q)))
        r, q = best[1]
    else:
        r, q = centre
    s = (slice(r, r + n), slice(q, q + n))
    print("window of", name, "row", r, "column", q)
    f = features.compute(e.scene.rgb, e.water)
    water, res = e.water[s], e.result()

    def grey(v, lo=2, hi=98, cmap="Blues_r"):
        a, b = np.percentile(v[s][water], [lo, hi])
        img = plt.get_cmap(cmap)(np.clip((v[s] - a) / max(b - a, 1e-6), 0, 1))[..., :3]
        return np.where(water[..., None], (img * 255).astype(np.uint8), 238)

    def share(p):
        img = plt.get_cmap("Blues")(np.clip(p[s], 0, 1) * 0.95)[..., :3]
        return np.where(water[..., None], (img * 255).astype(np.uint8), 238)

    c = plt.get_cmap("Blues")(np.clip((res["conf"][s] - 0.4) / 0.6, 0, 1))[..., :3]
    confidence = np.where(water[..., None], (c * 255).astype(np.uint8), 238)
    pic = dict(
        mosaic=np.clip(e.scene.rgb[s] * 1.15, 0, 255).astype(np.uint8),
        colour=grey(f["GB4"], cmap="GnBu_r"),
        contrast=grey(f["Ghi61"]),
        texture=grey(np.sqrt(f["sd13"]), cmap="Purples"),
        trees=share(e.image(e.experts["trees"])[..., 0]),
        network=share(e.image(e.experts["network"])[..., 0]),
        both=share(e.base[..., 0]),
        map=painted(e, res["cls"])[s],
        confidence=confidence,
    )  # fmt: skip

    W, H = 1314, 606
    fig = plt.figure(figsize=(11.6, 11.6 * H / W))
    bg = fig.add_axes((0, 0, 1, 1))
    bg.set(xlim=(0, W), ylim=(H, 0))
    bg.axis("off")

    def put(key, x, y, w, title, note=""):
        ax = fig.add_axes((x / W, 1 - (y + w) / H, w / W, w / H))
        ax.imshow(pic[key], interpolation="antialiased")
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set(visible=True, color="#b9c7d8", lw=0.8)
        bg.text(x, y - 9, title, fontsize=11, weight="bold", va="bottom")
        if note:
            bg.text(x, y + w + 8, note, fontsize=9.2, color="#4b5f78", va="top", linespacing=1.35)
        return x, y, w

    def arrow(x0, y0, x1, y1, colour=GREY):
        bg.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.6, color=colour, shrinkA=0, shrinkB=0
            )
        )

    big, small, mid = 200, 92, 170
    for y, h in ((22, 268), (318, 268)):
        bg.add_patch(Rectangle((262, y), 590, h, facecolor="#f3f7fc", edgecolor="none"))
    bg.text(276, 34, "Expert 1: boosted trees", fontsize=12.5, weight="bold", color=BLUE, va="top")
    bg.text(276, 330, "Expert 2: neural network", fontsize=12.5, weight="bold", color=BLUE, va="top")

    put("mosaic", 16, 210, big, "Mosaic", f"{side} m of coast, {TITLE[name]}\n0.25 m grid")
    arrow(224, 280, 256, 180)
    arrow(224, 340, 256, 440)

    put("colour", 276, 92, small, "Colour", "15 numbers")
    put("contrast", 384, 92, small, "Contrast", "16 numbers")
    put("texture", 492, 92, small, "Texture", "4 numbers")
    bg.text(276, 250, "1,100 trees judge each pixel by itself", fontsize=9.6, color=INK, va="center")
    arrow(594, 138, 646, 138)
    put("trees", 660, 82, mid, "Canopy, trees")

    # the network, drawn as its feature maps
    x, half = 280, ((13, 128), (17, 92), (22, 64), (28, 42))
    for k, (w, h) in enumerate((*half, (36, 26), *half[::-1])):
        bg.add_patch(Rectangle((x, 462 - h / 2), w, h, fc=BLUE if k < 5 else "#5fa3d9", ec="white", lw=0.8))
        x += w + 11
    bg.text(280, 540, "ResNet-18 U-Net, 13.1 million weights", fontsize=9.6, color=INK, va="center")
    bg.text(280, 561, "Reads 128 m at once and finds the shoreline", fontsize=9.6, color=INK, va="center")
    arrow(594, 462, 646, 462)
    put("network", 660, 378, mid, "Canopy, network")

    arrow(860, 170, 898, 262)
    arrow(860, 460, 898, 368)
    put("both", 906, 230, mid, "Both together", "Calibrated probability")
    arrow(1084, 290, 1118, 200)
    arrow(1084, 345, 1118, 425)
    put("map", 1128, 82, mid, "Map")
    put("confidence", 1128, 360, mid, "Confidence")
    fig.savefig(OUT / "engine.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1:] or ["inside", "areas"]
    if "inside" in what:
        inside()
    if "areas" in what:
        areas()
