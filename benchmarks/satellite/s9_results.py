"""Step 9. Collect every number of the benchmark in ``results.json``."""

import hashlib
import json

from config import HERE, WORK


def load(name):
    p = WORK / name
    return json.loads(p.read_text()) if p.exists() else None


def tidy(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return x


def nested(run):
    """Pooled nested result and the score of every candidate, without the per-fold detail."""
    keep = ("n", "accuracy", "balanced_accuracy", "f1", "r2", "spearman", "rmse", "bias")
    return {
        role: {
            level: {
                "selected": {f["fold"]: f["selected"] for f in r["folds"]},
                "pooled": r["pooled"],
                "candidates": {c: {k: m[k] for k in keep} for c, m in r["candidates"].items()},
            } for level, r in levels.items()
        } for role, levels in run.items()
    }  # fmt: skip


if __name__ == "__main__":
    info = load("table_info.json")
    images = {}
    for area in ("xiromero", "kythros", "argolic"):
        images |= load(f"external_images_{area}.json") or {}
    out = {
        "protocol_first_version_sha256": "8c1e053c746874e307167bc95a4f99a4a3c7bbd0378898561fc85392bbe13a1b",
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
        "model": load("frozen.json"),
        "samos": {
            "data": info,
            "position": load("position.json"),
            "nested_original_rule": {
                "run1_before_corrections": nested(load("samos_run1.json")),
                "run2_adjacency": nested(load("samos_run2.json")),
                "run3_position_and_ratio_features": nested(load("samos.json")),
            },
            "frozen_recipe": load("recipe.json"),
        },
        "field_points": load("external.json"),
        "field_points_images": images,
        "exploratory": load("exploratory.json"),
    }
    (HERE / "results.json").write_text(json.dumps(tidy(out), indent=1) + "\n")
    print((HERE / "results.json").stat().st_size, "bytes")
