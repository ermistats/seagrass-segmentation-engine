"""What happens to the photographs before the engine -> docs/img/photos.png.

usage: figure_photos.py SHOT TILTED TAGS_OF_TILTED MOSAIC
SHOT is a photograph with ripples, TILTED one with a tilted camera (its tags as JSON), MOSAIC the finished GeoTIFF.
"""

import json
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from figures_drone import BLUE, GREY, OUT
from posimap.photos.camera import Camera, Lens
from posimap.photos.glare import clean
from posimap.photos.rectify import straighten
from posimap.raster import open_mosaic


def read(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def main(shot, tilted, tags, mosaic):
    a = read(shot)
    b = clean(a, 0.03).image
    h, w = a.shape[:2]
    s = slice(int(0.36 * h), int(0.86 * h)), slice(int(0.36 * w), int(0.86 * w))  # half the photograph
    t, j = read(tilted), json.loads(open(tags).read())
    lens = Lens.from_mm(14.45, 17.82, t.shape[1], t.shape[0])
    c = Camera.from_angles(lens, (0, 0, j["rel_alt_m"]), j["yaw_deg"] + 13, j["gimbal_pitch"])
    flat = straighten(t, c, 0.12, -4.0, max_view=62, max_stretch=4)
    plain = np.where(flat.valid[..., None], flat.image, 255)
    r, q = np.where(flat.valid)
    plain = plain[r.min() : r.max(), q.min() : q.max()]
    m = open_mosaic(mosaic)
    whole = np.where(m.valid[..., None], np.clip(m.rgb * 1.15, 0, 255), 255).astype(np.uint8)
    r, q = np.where(m.valid)
    whole = whole[r.min() : r.max(), q.min() : q.max()]

    W, H = 1200, 640
    fig = plt.figure(figsize=(12, 12 * H / W))
    bg = fig.add_axes((0, 0, 1, 1))
    bg.set(xlim=(0, W), ylim=(H, 0))
    bg.axis("off")

    def put(img, x, y, w, title=None):
        h = w * img.shape[0] / img.shape[1]
        ax = fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))
        ax.imshow(img, interpolation="antialiased")
        ax.axis("off")
        if title:
            bg.text(x, y - 10, title, fontsize=11, color="#4b5f78", va="bottom")
        return h

    def arrow(x0, x1, y):
        bg.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, lw=2, color=GREY))

    def heading(text, x, y):
        bg.text(x, y, text, fontsize=14, weight="bold", color=BLUE, va="bottom")

    heading("Sun and ripples cleared", 10, 34)
    h1 = put(a[s], 10, 66, 335, "As photographed")
    put(b[s], 395, 66, 335, "Cleaned")
    arrow(350, 390, 66 + h1 / 2)
    y = 66 + h1 + 62
    heading(f"Camera angle corrected ({90 + j['gimbal_pitch']:.0f} degrees off the vertical)", 10, y)
    h2 = put(t, 10, y + 32, 335, "As photographed")
    k = 335 * plain.shape[0] / plain.shape[1]
    width = 335 * min(1, (H - y - 42) / k)
    put(plain, 395, y + 32, width, "Seen from straight above, north up")
    arrow(350, 390, y + 32 + h2 / 2)
    heading("All photographs joined", 790, 34)
    put(whole, 790, 66, 400, "77 photographs, one mosaic")
    fig.savefig(OUT / "photos.png", dpi=170)


if __name__ == "__main__":
    main(*sys.argv[1:5])
