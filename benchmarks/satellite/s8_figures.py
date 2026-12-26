"""Step 8. Figures of the benchmark (300 dpi, white background)."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import FLIGHTS, HERE, SAMOS, WORK
from matplotlib.colors import LinearSegmentedColormap
from s3_samos import table, target

INK, SOFT, LAND, GRID = "#191919", "#666666", "#ececea", "#e4e4e2"
BLUE, ORANGE = "#257de0", "#f47230"
SHARE = LinearSegmentedColormap.from_list("share", ["#f3ead2", "#b9d3ee", "#5f9fe0", "#1f5fae", "#0b2e5e"])
DENSITY = LinearSegmentedColormap.from_list("density", ["#ffffff", "#cfe0f5", "#7fb0ea", "#257de0", "#0b2e5e"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})  # fmt: skip


def frozen():
    return json.loads((WORK / "frozen.json").read_text())["candidate"]


def natural(z):
    """Composite as a natural-colour picture; land light grey."""
    v = [np.clip(z[f"b_{b}"] / top, 0, 1) ** 0.6 for b, top in (("red", 0.045), ("green", 0.060), ("blue", 0.055))]
    deep = np.array([0.04, 0.13, 0.24])
    rgb = deep + (np.array([0.93, 0.97, 0.98]) - deep) * np.dstack(v)
    rgb[~np.isfinite(rgb).all(-1)] = matplotlib.colors.to_rgb(LAND)
    return rgb


def maps():
    """Composite, held-out prediction and drone map for one flight of each coast."""
    t = table()
    rows, y = target("canopy")
    p = np.load(WORK / "oof.npz")[f"canopy_flight_{frozen()['canopy']}"]
    with np.load(WORK / "composite.npz") as f:
        z = {k: f[k] for k in f.files}
    rgb, codes = natural(z), list(FLIGHTS)
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.05), gridspec_kw={"height_ratios": [1.0, 0.36]})
    boxes = {"BAY": (497960, 498480, 4181300, 4181800), "MOU": (502500, 503400, 4179290, 4179610)}
    for row, (code, (x0, x1, y0, y1)) in zip(ax, boxes.items()):
        k = t["flight"][rows] == codes.index(code)
        r, c = t["row"][rows][k], t["col"][rows][k]
        r0, c0 = SAMOS.rowcol(x0, y1)
        r1, c1 = SAMOS.rowcol(x1, y0)
        ext = (0, (c1 - c0) * 10, (r1 - r0) * 10, 0)
        base = np.where(z["water"][..., None], 1.0, matplotlib.colors.to_rgb(LAND))
        row[0].imshow(rgb[r0:r1, c0:c1], extent=ext, interpolation="nearest")
        for a, v in ((row[1], p[k]), (row[2], y[k])):
            m = np.full(SAMOS.shape, np.nan)
            m[r, c] = v
            a.imshow(base[r0:r1, c0:c1], extent=ext, interpolation="nearest")
            im = a.imshow(m[r0:r1, c0:c1], extent=ext, cmap=SHARE, vmin=0, vmax=1, interpolation="nearest")
        for a in row:
            a.set(xticks=[], yticks=[])
            a.spines[:].set_visible(False)
        h = (r1 - r0) * 10
        w = (c1 - c0) * 10
        row[2].plot([w * 0.03, w * 0.03 + 100], [h * 0.05] * 2, color=INK, lw=2, solid_capstyle="butt")
        row[2].text(w * 0.03 + 50, h * (0.07 if code == "BAY" else 0.09), "100 m", ha="center", va="top", fontsize=8)
        row[0].set_ylabel(FLIGHTS[code][0], fontsize=9.5, color=INK)
    for a, s in zip(ax[0], ("Sentinel-2 composite", "Predicted, flight held out", "Drone map")):
        a.set_title(s, fontsize=9.5, loc="left", pad=5)
    fig.subplots_adjust(0.035, 0.13, 0.995, 0.93, 0.03, 0.05)
    cb = fig.colorbar(im, cax=fig.add_axes([0.5, 0.075, 0.3, 0.02]), orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.set_xticklabels(["0", "0.5", "1"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    fig.text(0.49, 0.085, "Canopy share of the visible seabed", ha="right", va="center", fontsize=8.5)
    fig.savefig(HERE / "fig1_maps.png")
    plt.close(fig)


def scatter():
    """Predicted against drone share for new flights and for a new coast."""
    _, y = target("canopy")
    oof, rec = np.load(WORK / "oof.npz"), json.loads((WORK / "recipe.json").read_text())["canopy"]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.5), sharey=True)
    e = np.linspace(0, 1, 11)
    mid = (e[1:] + e[:-1]) / 2
    for a, level, name in zip(ax, ("flight", "site"), ("New flight, known coast", "New coast")):
        p = oof[f"canopy_{level}_{frozen()['canopy']}"]
        h, _, _ = np.histogram2d(y, p, [e, e])
        h = h / h.sum(1, keepdims=True)
        im = a.pcolormesh(e, e, h.T, cmap=DENSITY, vmin=0, vmax=0.4, edgecolors="white", linewidth=0.4)
        q = np.array([np.percentile(p[(y >= lo) & (y <= hi)], [25, 50, 75]) for lo, hi in zip(e[:-1], e[1:])])
        a.plot([0, 1], [0, 1], color=SOFT, lw=0.8, ls=(0, (4, 3)))
        a.vlines(mid, q[:, 0], q[:, 2], color=ORANGE, lw=1.4)
        a.plot(mid, q[:, 1], "o", color=ORANGE, ms=5, mec="white", mew=0.8)
        m = rec[level]["pooled"]
        a.set_title(name, fontsize=9.5, loc="left")
        note = f"R² {m['r2']['value']:.2f}\nSpearman {m['spearman']['value']:.2f}"
        a.text(0.03, 0.96, note, transform=a.transAxes, va="top", fontsize=8.5,
               bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5})  # fmt: skip
        a.set(
            xlabel="Canopy share, drone map",
            xlim=(0, 1),
            ylim=(0, 1),
            aspect="equal",
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xticklabels=["0", "0.5", "1"],
            yticklabels=["0", "0.5", "1"],
        )
    ax[0].set_ylabel("Canopy share, predicted")
    fig.subplots_adjust(0.08, 0.14, 0.86, 0.92, 0.12)
    cb = fig.colorbar(im, cax=fig.add_axes([0.89, 0.2, 0.018, 0.6]), ticks=[0, 0.2, 0.4])
    cb.ax.set_yticklabels(["0", "20 %", "40 %"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    cb.set_label("Cells of the column", fontsize=8.5)
    fig.savefig(HERE / "fig2_share.png")
    plt.close(fig)


def tests():
    """Balanced accuracy of every test, and what the model calls canopy at the field points."""
    rec = json.loads((WORK / "recipe.json").read_text())["canopy"]
    ext = json.loads((WORK / "external.json").read_text())
    rows = [("150 m blocks", rec["block"]["pooled"], BLUE), ("New flight, known coast", rec["flight"]["pooled"], BLUE),
            ("New coast", rec["site"]["pooled"], BLUE)]  # fmt: skip
    names = {"xiromero": "Xiromero", "kythros": "Kythros", "argolic": "Argolic Gulf", "pooled": "All three"}
    rows += [(n, ext["main"][k], ORANGE) for k, n in names.items()]
    y = np.array([0, 1, 2, 3.9, 4.9, 5.9, 6.9])
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.1, 0.8]})
    a = ax[0]
    for v, (_, m, colour) in zip(y, rows):
        b = m["balanced_accuracy"]
        a.plot(b["ci95"], [v, v], color=colour, lw=2, solid_capstyle="round")
        a.plot(b["value"], v, "o", color=colour, ms=7, mec="white", mew=1)
        a.text(1.01, v, f"{100 * b['value']:.0f} %", va="center", fontsize=9, transform=a.get_yaxis_transform())
    a.axvline(0.5, color=SOFT, lw=0.8, ls=(0, (4, 3)))
    a.text(0.51, -0.95, "chance", ha="left", va="center", fontsize=8, color=SOFT)
    a.set(yticks=y, ylim=(7.7, -1.1), xlim=(0.3, 1.0), xticks=[0.4, 0.6, 0.8, 1.0], xlabel="Balanced accuracy")
    a.set_yticklabels([f"{n}  ({m['n']:,})" for n, m, _ in rows], color=INK, fontsize=8.5)
    a.set_xticklabels(["40 %", "60 %", "80 %", "100 %"])
    for v, head in ((-0.95, "Samos, drone map"), (3.0, "Field points")):
        a.text(-0.02, v, head, fontweight="bold", ha="right", va="center", fontsize=8.5,
               transform=a.get_yaxis_transform())  # fmt: skip
    b, kinds = ax[1], ext["by_bottom_type"]["pooled"]
    order = ("Posidonia oceanica", "Cymodocea nodosa", "dead matte", "rock", "sand, mud or pebbles")
    order = [k for k in order if k in kinds]
    for v, k in enumerate(order):
        r = kinds[k]["called_canopy"] / kinds[k]["cells"]
        b.barh(v, 1, height=0.56, color="#f1f1ef")
        b.barh(v, r, height=0.56, color=BLUE)
        b.text(1.02, v, f"{kinds[k]['called_canopy']} of {kinds[k]['cells']}", va="center", fontsize=8.5)
    b.set(yticks=range(len(order)), ylim=(len(order) - 0.5, -0.6), xlim=(0, 1), xticks=[0, 0.5, 1])
    b.set_yticklabels([k.capitalize() if k[0].islower() else k for k in order], color=INK, fontsize=8.5)
    for q, k in zip(b.get_yticklabels(), order):
        if k[0].isupper():
            q.set_style("italic")
    b.set_xticklabels(["0", "50 %", "100 %"])
    b.set_xlabel("Field cells called canopy")
    for q in ax:
        q.tick_params(axis="y", length=0)
        q.spines["left"].set_visible(False)
    fig.subplots_adjust(0.262, 0.15, 0.915, 0.97, 1.02)
    fig.savefig(HERE / "fig3_tests.png")
    plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("maps", "scatter", "tests"):
        {"maps": maps, "scatter": scatter, "tests": tests}[name]()
