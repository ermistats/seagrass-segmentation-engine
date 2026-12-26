"""Figures of the drone benchmark -> docs/img/.

Needs benchmarks/drone/results.json, the held-out runs and data/samos.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from samos import FLIGHTS

OUT = Path("docs/img")
INK, BLUE, MID, PALE, GREY = "#0b2545", "#005caf", "#5fa3d9", "#c9dff2", "#8a97a8"
TITLE = {f: f"{f[:4].title()} {f[4]}" for f in FLIGHTS}
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})  # fmt: skip


def fig_levels():
    r = json.loads(Path("benchmarks/drone/results.json").read_text())["levels"]
    rows = [
        ("Same flight, its own labels", "trees", r["same flight"]["trees, own labels"]),
        ("New flight, no labels", "trees", r["new flight"]["trees"]),
        ("New flight, no labels", "trees and network", r["new flight"]["combined"]),
        ("New site, no labels", "trees", r["new site"]["trees"]),
        ("New site, no labels", "trees and network", r["new site"]["combined"]),
    ]
    y = [0, 1.3, 2.0, 3.3, 4.0]
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, k, t in zip(ax, ("agreement", "canopy_f1"), ("Agreement, five classes (%)", "F1 score of canopy (%)")):
        for yi, (_, m, s) in zip(y, rows):
            c, v, iv = BLUE if "network" in m else GREY, 100 * s[k], [100 * q for q in s["interval"][k]]
            a.plot(iv, [yi, yi], color=c, lw=2.4, solid_capstyle="round")
            a.plot(v, yi, "o", color=c, ms=8)
            a.text(iv[1] + 0.7, yi, f"{v:.1f}", va="center", color=INK, weight="bold" if c == BLUE else "normal")
        a.set(xlim=(70, 95), ylim=(4.6, -0.6), yticks=[0, 1.65, 3.65], yticklabels=[rows[q][0] for q in (0, 1, 3)])
        a.set_title(t, fontsize=10.5, loc="left")
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color="#e3eaf2", lw=0.8)
        a.set_axisbelow(True)
    keys = [
        plt.Line2D([], [], marker="o", color=c, lw=2.4, ms=7, label=n)
        for c, n in ((GREY, "Trees"), (BLUE, "Trees and network"))
    ]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.savefig(OUT / "levels.png")
    plt.close(fig)


def fig_confidence():
    r = json.loads(Path("benchmarks/drone/results.json").read_text())["confidence"]["agreement_by_share_kept"]
    k = sorted((float(a), 100 * v) for a, v in r.items())
    x, y = [100 * a for a, _ in k], [v for _, v in k]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(x, y, "-o", color=BLUE, lw=2, ms=5)
    for a, b in zip(x, y):
        ax.text(a, b + 0.7, f"{b:.0f}", ha="center", va="bottom")
    ax.set(
        xlabel="Share of the pixels kept, most confident first (%)",
        ylabel="Agreement with labels (%)",
        ylim=(80, 101),
        xlim=(103, 47),
    )
    fig.savefig(OUT / "confidence.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_levels()
    fig_confidence()
