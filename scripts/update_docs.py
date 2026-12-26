"""Writes the result tables of README.md and docs/ from the result files. ``--check`` only compares."""

import json
import re
import sys
from pathlib import Path

B = Path("benchmarks")


def pct(v, d=1):
    return f"{100 * v:.{d}f}"


def ci(s, k):
    a, b = s["interval"][k]
    return f"{pct(s[k])} ({pct(a)} to {pct(b)})"


def drone():
    r = json.loads((B / "drone/results.json").read_text())
    L = r["levels"]
    rows = [
        ("Same flight, own labels", "trees", L["same flight"]["trees, own labels"]),
        ("New flight, no labels", "trees", L["new flight"]["trees"]),
        ("New flight, no labels", "**trees and network**", L["new flight"]["combined"]),
        ("New site, no labels", "trees", L["new site"]["trees"]),
        ("New site, no labels", "**trees and network**", L["new site"]["combined"]),
    ]
    t = "| Test | Model | Agreement, five classes (%) | F1 of canopy (%) |\n|---|---|---|---|\n"
    t += "\n".join(f"| {a} | {m} | {ci(s, 'agreement')} | {ci(s, 'canopy_f1')} |" for a, m, s in rows)
    n = sum(f["pixels"] for f in r["flights"].values())
    d = sum(f["discs"] for f in r["flights"].values())
    c = r["confidence"]["agreement_by_share_kept"]
    s1 = r["second seed"]["combined"]
    t += f"\n\n{n:,} labelled pixels in {d:,} discs of six flights; 95 % intervals from resampled discs. "
    t += f"With another random seed the new-site result is {pct(s1['agreement'])} and {pct(s1['canopy_f1'])}. "
    t += f"On the 70 % of the pixels where the model is most confident, agreement is {pct(c['0.7'], 0)} %; "
    t += f"on the most confident half it is {pct(c['0.5'], 0)} %."
    return t


def parts():
    r = json.loads((B / "drone/results.json").read_text())
    m = json.loads((B / "drone/maps.json").read_text())["all"]["map"]
    L = r["levels"]["new site"]
    rows = [
        ("Trees as published, one model for all", r["trees without augmentation or centring"]),
        ("+ centred colours and simulated water", L["trees"]),
        ("Network alone", L["network"]),
        ("**Both experts, calibrated**", L["combined"]),
        ("**Finished map**: shoreline, smoothing, no offshore glint", m),
    ]
    t = "| Engine | Agreement, five classes (%) | F1 of canopy (%) |\n|---|---:|---:|\n"
    return t + "\n".join(f"| {n} | {pct(s['agreement'])} | {pct(s['canopy_f1'])} |" for n, s in rows)


def flights():
    r = json.loads((B / "drone/results.json").read_text())
    m = json.loads((B / "drone/maps.json").read_text())
    t = "| Area | Agreement (%) | Canopy precision (%) | Canopy recall (%) | F1 of canopy (%) | Shoreline, IoU (%) "
    t += "| Canopy, 10 to 150 m from shore | Share of the visible seabed |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    out = []
    for f in (k for k in m if k != "all"):
        v, a = m[f]["map"], m[f]["areas 10-150 m"]
        out.append(
            f"| **{f[:4].title()} {f[4]}** | {pct(v['agreement'])} | {pct(v['canopy_precision'])} | {pct(v['canopy_recall'])} "
            f"| {pct(v['canopy_f1'])} | {pct(r['land_iou'][f], 0)} | {a['canopy_ha']:.1f} ha | {pct(a['canopy_share_of_visible'], 0)} % |"
        )
    v = m["all"]["map"]
    out.append(
        f"| All six | {pct(v['agreement'])} | {pct(v['canopy_precision'])} | {pct(v['canopy_recall'])} | {pct(v['canopy_f1'])} | | | |"
    )
    return t + "\n".join(out)


def confusion():
    cm = json.loads((B / "drone/results.json").read_text())["levels"]["new site"]["combined"]["confusion"]
    names = ["Canopy", "Sand", "Rock with algae", "Hidden water", "Thin cover"]
    t = "New site, per cent of the labelled pixels of a class (rows: label, columns: map):\n\n"
    t += "| | " + " | ".join(names) + " | Pixels |\n|---|" + "---:|" * 6 + "\n"
    return t + "\n".join(
        f"| **{n}** | " + " | ".join(pct(v / sum(row), 0) for v in row) + f" | {sum(row):,} |"
        for n, row in zip(names, cm)
    )


def calibration():
    c = json.loads((B / "drone/results.json").read_text())["confidence"]
    gap = pct(c["calibration_error"])
    return f"On scenes of a new site the mean gap between confidence and agreement is {gap} points."


def adapt():
    rows = json.loads((B / "drone/adapt.json").read_text())
    v = {(r["how"], r["discs"]): r for r in rows}
    t = "Each flight's discs were split into a pool to label from and a half to score on, eight times. "
    t += "New site, agreement (%):\n\n"
    t += "| Labelled discs | 0 | 10 | 20 | 40 | 80 |\n|---|---:|---:|---:|---:|---:|\n"
    for how, name in (
        ("suggested", "Corrected model, places it suggests"),
        ("random", "Corrected model, random places"),
        ("scratch", "Tree model trained on these discs alone"),
    ):
        first = "–" if how == "scratch" else pct(v["none", 0]["agreement"])
        t += f"| {name} | {first} | " + " | ".join(pct(v[how, k]["agreement"]) for k in (10, 20, 40, 80)) + " |\n"
    return t.rstrip()


def external():
    f = B / "drone/external_asprogiali.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    m, c = r["metrics"], r["metrics"]["counts"]
    right = sum(q["canopy" if h.startswith("Posidonia") else "other"] for h, q in c.items())
    decided = sum(q["canopy"] + q["other"] for q in c.values())
    hidden = sum(q["not decided"] for q in c.values())
    t = "One run of the frozen model in Asprogiali, a bay of western Greece 530 km from Samos, with rules fixed beforehand. "
    t += "Habitat points were observed in the water by iSea.\n\n"
    t += f"**{right} of {decided} decided points are right.** Another {hidden} lie in water that the map calls hidden.\n\n"
    t += "| Observed in the water | Points | Mapped as canopy | Mapped as other | Hidden, not decided |\n"
    t += "|---|---:|---:|---:|---:|\n"
    for h, q in sorted(c.items(), key=lambda a: -sum(a[1].values())):
        h = "Dead matte" if h.lower() == "matte morte" else f"*{h}*" if h.startswith("Posidonia") else h
        t += f"| {h} | {sum(q.values())} | {q['canopy']} | {q['other']} | {q['not decided']} |\n"
    b, p = m["balanced"], m["precision"]
    t += f"\nBalanced accuracy {pct(b['value'], 0)} % ({pct(b['interval'][0], 0)} to {pct(b['interval'][1], 0)}), "
    t += f"precision {pct(p['value'], 0)} % ({pct(p['interval'][0], 0)} to {pct(p['interval'][1], 0)}). Area under the ROC curve of "
    return (
        t
        + f"the canopy probability over all {r['points']} points, hidden ones included: {m['auc_all_points']:.2f}. One bay."
    )


def external_short():
    f = B / "drone/external_asprogiali.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())["metrics"]["counts"]
    right = sum(q["canopy" if h.startswith("Posidonia") else "other"] for h, q in c.items())
    decided = sum(q["canopy"] + q["other"] for q in c.values())
    p = next(q for h, q in c.items() if h.startswith("Posidonia"))
    t = f"> In a bay 530 km from its training sites, **{right} of the {decided} points it decided agree with what field "
    return t + f"surveyors saw in the water**, among them all {p['canopy'] + p['other']} that are *Posidonia oceanica*."


def satellite():
    r = json.loads((B / "satellite/results.json").read_text())
    s, f = r["samos"]["frozen_recipe"]["canopy"], r["field_points"]["main"]

    def row(name, ref, q):
        b = q["balanced_accuracy"]
        return f"| {name} | {ref} | {q['n']:,} | {pct(b['value'], 0)} ({pct(b['ci95'][0], 0)} to {pct(b['ci95'][1], 0)}) |\n"

    t = "Sentinel-2, 10 m cells, *canopy above half*. **Experimental**: useful along the coast it was trained on, "
    t += "not yet a general mapper.\n\n"
    t += "| Test | Reference | Cells | Balanced accuracy (%) |\n|---|---|---:|---|\n"
    t += row("Samos, 150 m blocks", "drone map", s["block"]["pooled"])
    t += row("Samos, new flight", "drone map", s["flight"]["pooled"])
    t += row("Samos, new site (used to choose the recipe)", "drone map", s["site"]["pooled"])
    for k, n in (("xiromero", "Xiromero, western Greece"), ("argolic", "Argolic Gulf"), ("kythros", "Kythros island")):
        t += row(n, "points in the water", f[k])
    v = r["samos"]["frozen_recipe"]["visible"]["site"]["pooled"]["balanced_accuracy"]["value"]
    t += f"\nWhether the seabed can be seen at all is recognised well, also at a new site ({pct(v, 0)} %). "
    return t + "Details in [docs/satellite.md](docs/satellite.md)."


def glare():
    r = json.loads((B / "photos/glare.json").read_text())
    a, b = r["surface_pattern_left"], r["seabed_detail_left"]
    t = f"| {r['places']} places, 0.03 to 1 m | Left after cleaning, median (range) |\n|---|---:|\n"
    t += f"| Surface pattern | {pct(a['median'], 0)} % ({pct(a['lowest'], 0)} to {pct(a['highest'], 0)}) |\n"
    t += f"| Seabed detail | {pct(b['median'], 0)} % ({pct(b['lowest'], 0)} to {pct(b['highest'], 0)}) |\n\n"
    s = [q["like_left_out_shot"] for q in r["rows"] if "like_left_out_shot" in q]
    t += f"{r['places_without_visible_seabed']} more places show open water only and cannot be aligned. "
    t += f"At the {len(s)} places with three or more aligned photographs, a stack resembles a photograph that was left "
    return (
        t
        + "out more than a single photograph does (correlation "
        + ", ".join(f"{y:.2f} against {x:.2f}" for x, y in s)
        + ")."
    )


def rebuild():
    r = json.loads((B / "photos/rebuild.json").read_text())
    t = "| Cameras from | Median error (px) | 90 % below (px) | Within 2 px (%) |\n|---|---:|---:|---:|\n"
    names = {"tags": "GPS and gimbal tags", "tags, heading corrected": "tags, compass corrected",
             "original solution": "original solution, adjusted to its own matches", "new solver": "**this package**"}  # fmt: skip
    for k, n in names.items():
        q = r["hidden_tie_points_px"][k]
        t += f"| {n} | {q['median']:.2f} | {q['p90']:.1f} | {pct(q['within_2_px'], 0)} |\n"
    s, e = r["solver"], r["engine"]
    a, b, c = e["published mosaic"], e["rebuilt"], e["rebuilt, glare cleaned"]
    t += f"\n{r['photographs']} photographs, {r['observations']:,} observations of {r['tie_points']:,} points, solved in "
    t += f"{s['seconds']:.0f} seconds. The compass error of the flight, {r['common_heading_error']:.0f} degrees, was found "
    t += "without help.\n\nThe engine then read the published and the rebuilt mosaic:\n\n"
    t += (
        "| Mosaic | Agreement with the labels (%) | Same class as from the published mosaic (%) | Canopy, share of the "
    )
    t += "visible seabed (%) |\n|---|---:|---:|---:|\n"
    for n, q in (("Published", a), ("Rebuilt", b), ("Rebuilt, glare cleaned", c)):
        same = pct(q["same_class_after_shift"], 0) if "same_class" in q else "–"
        t += f"| {n} | {pct(q['agreement_with_labels'])} | {same} | {pct(q['canopy_share_of_visible'], 0)} |\n"
    t += (
        f"\nThe two mosaics lie {abs(b['shift_m'][0]):.0f} m apart to the east and {abs(b['shift_m'][1]):.0f} m to the "
    )
    t += "north; the comparison allows for it. Cleaning makes the seabed easier to see for a person. It does not help the "
    return t + "engine, which was trained on photographs as they are, so it is an option and not the default."


def photos_short():
    g = json.loads((B / "photos/glare.json").read_text())
    r = json.loads((B / "photos/rebuild.json").read_text())
    e, h = r["engine"], r["hidden_tie_points_px"]
    a, b = e["published mosaic"]["agreement_with_labels"], e["rebuilt"]["agreement_with_labels"]
    t = f"**Tested on real photographs.** Cleaning leaves {pct(g['surface_pattern_left']['median'], 0)} % of the surface "
    t += f"pattern and {pct(g['seabed_detail_left']['median'], 0)} % of the seabed detail (medians of {g['places']} places). "
    t += f"West 3 was rebuilt from its {r['photographs']} photographs: at tie points hidden from the solver the median error "
    t += f"is {h['new solver']['median']:.2f} pixels, against {h['tags']['median']:.0f} with the drone's own tags. The engine "
    t += (
        f"reads the rebuilt mosaic as well as the published one ({pct(b)} % and {pct(a)} % agreement with the labels). "
    )
    m = json.loads((B / "photos/mosaic.json").read_text())["engine"]
    same = [q["automatic_own_choice"]["same_class_percent"] for q in m.values()]
    t += "East 1 and East 2, joined on a plane from their photographs alone, give the same class as the published mosaics "
    return t + f"on {min(same):.0f} and {max(same):.0f} % of the water."


BLOCKS = dict(
    drone=drone,
    parts=parts,
    flights=flights,
    confusion=confusion,
    calibration=calibration,
    adapt=adapt,
    external=external,
    **{"external-short": external_short},
    satellite=satellite,
    glare=glare,
    rebuild=rebuild,
    **{"photos-short": photos_short},
)


def main(check=False):
    stale = []
    for f in [Path("README.md"), *Path("docs").glob("*.md")]:
        old = new = f.read_text(encoding="utf-8")
        for name, make in BLOCKS.items():
            a, b = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
            if a in new and (text := make()):
                sep = "" if a + b in old or name == "calibration" else "\n"
                new = re.sub(
                    re.escape(a) + ".*?" + re.escape(b), lambda _, x=a + sep + text + sep + b: x, new, flags=re.S
                )
        if new != old:
            stale.append(str(f))
            if not check:
                f.write_text(new, encoding="utf-8")
    print("out of date:" if check else "written:", stale or "nothing")
    return bool(stale) and check


if __name__ == "__main__":
    raise SystemExit(main("--check" in sys.argv))
