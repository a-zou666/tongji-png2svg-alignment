"""Recompute archived public sample scores and test fixed local rulers.

Run with Python -B. Only per-drawing scalar scores survive the measurement
pass. Neither rasterization nor geometric matching occurs inside the sweep.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from statistics import fmean, pstdev

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from png2svg import evaluator as ev  # noqa: E402

SAMPLE = ROOT / "data/official_sample"
REPORT = ROOT / "deliverables/alignment_ruler_sweep_report.json"
ARCHIVES = {
    "W7C": ("deliverables/official_sample_after", 54.22),
    "W8E": ("deliverables/official_sample_w8e_oof", 54.39),
    "W9.1": ("deliverables/official_sample_w9_1_oof_svgs", 54.94),
    "W9.2": ("deliverables/official_sample_w9_2_oof_svgs", 56.16),
}
VERSIONS = tuple(ARCHIVES)
LIVE = [score for _, score in ARCHIVES.values()]
IDS = tuple(f"{i:03d}" for i in range(1, 11))
RADII = (0, 1, 2, 4)
COMPONENTS = ("vector_f1", "semantic_macro_f1", "render_f1", "text_f1")
PRIMARY = (40, 30, 15, 15)
CONTROL = (40, 30, 20, 10)
STRATA = {"50/50": (50, 50), "82/18": (82, 18)}
MIXES = (
    ("strict", 1.0),
    ("official", 0.0),
    *product(("arithmetic", "geometric", "harmonic"), (0.25, 0.50, 0.75, 0.85)),
)
MODELS = ("offset_only", "linear_ols")


def check_inputs() -> None:
    """Verify the manifest, never follow paths from it."""
    manifest = json.loads((ROOT / "deliverables/live_anchors.json").read_text(encoding="utf-8-sig"))
    for version, pair in ARCHIVES.items():
        matches = [
            (a["sample_svg_dir"], a["live_score"])
            for a in manifest["anchors"] if a["version"] == version
        ]
        if matches != [pair]:
            raise ValueError(f"Anchor mismatch for {version}")
    if tuple(ev.PLATFORM_WEIGHTS[k] for k in COMPONENTS) != CONTROL:
        raise ValueError("Recheck evaluator weights before comparing baselines")


def official_geometry(pred, ref, optional) -> tuple[float, float]:
    """Same class union, grid exemption and empty cases as evaluate_svg_pair_official."""
    vector = ev._official_capacity_for_parsed(pred, ref)
    classes = {
        p.semantic
        for svg in (pred, ref)
        for group in (svg.lines, svg.arcs, svg.circles)
        for p in group if p.semantic in ev.TARGET_SEMANTIC_SET
    }
    scores = []
    for name in sorted(classes):
        score = ev._official_capacity_for_parsed(pred, ref, name, optional if name == "grid" else None)
        if score is not None:
            scores.append(score)
    return (1.0 if vector is None else vector, fmean(scores) if scores else 1.0)


def measure_drawing(drawing_id: str) -> dict:
    folder = SAMPLE / drawing_id
    with Image.open(folder / "input/drawing.png") as image:
        width, height = image.size
    ref = ev._parse_svg(folder / "reference.svg")
    ref_mask = ev._rasterize_geometry_strict(ref, width, height)
    optional = ev._axis_annotations(ref, width, height)
    disks = {str(r): ev._make_disk_structure(r) for r in RADII}
    rows = {}
    for version, (directory, _) in ARCHIVES.items():
        path = ROOT / directory / f"{drawing_id}.svg"
        validation, root = ev.validate_document(path, width, height)
        if validation.zero_score_fatal or root is None:
            raise ValueError(f"Unscorable archive SVG: {version} {drawing_id}")
        pred = ev._parse_root(root)
        pred_mask = ev._rasterize_geometry_strict(pred, width, height)
        render = {
            px: ev._render_f1_from_masks(pred_mask, ref_mask, disk)
            for px, disk in disks.items()
        }
        del pred_mask
        text = ev._compute_text_f1(pred.texts, ref.texts)
        strict_v, by_class = ev._strict_geometry_scores(
            pred, ref, width, height, loose=False, grid_exemption=True
        )
        strict_s = fmean(by_class.values()) if by_class else 1.0
        official_v, official_s = official_geometry(pred, ref, optional)
        row = {"valid": validation.valid, "render_f1_by_px": render}
        for mode, v, s in (("strict", strict_v, strict_s), ("official", official_v, official_s)):
            row[mode] = dict(zip(COMPONENTS, (v, s, render["4"], text), strict=True))
        rows[version] = row
    return rows


def measure_all(workers: int) -> dict:
    # Start the two largest matching matrices first. Return only scalars to the parent.
    jobs = ("010", "005", "004", "007", "009", "008", "006", "002", "003", "001")
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(measure_drawing, key): key for key in jobs}
        for future in as_completed(futures):
            key = futures[future]
            results[key] = future.result()
            print(f"Measured {key} for all four versions ({len(results)}/10)", flush=True)
    return {version: {key: results[key][version] for key in IDS} for version in VERSIONS}


def mix(strict: float, official: float, method: str, w: float) -> float:
    if method == "strict":
        return strict
    if method == "official":
        return official
    if method == "arithmetic":
        return w * strict + (1 - w) * official
    if method == "geometric":
        return strict ** w * official ** (1 - w)
    if method == "harmonic":
        return 1 / (w / strict + (1 - w) / official) if strict and official else 0.0
    raise ValueError(method)


def stratify(values, strata: str) -> float:
    arch, struct = STRATA[strata]
    return (arch * fmean(values[:5]) + struct * fmean(values[5:])) / 100


def local_scores(cache, method, w, radius, strata, weights) -> list[float]:
    """Apply the same matching rule to V and S before averaging drawings."""
    v, s, r, t = weights
    scores = []
    for version in VERSIONS:
        values = []
        for key in IDS:
            row = cache[version][key]
            strict, official = row["strict"], row["official"]
            values.append(
                v * mix(strict["vector_f1"], official["vector_f1"], method, w)
                + s * mix(strict["semantic_macro_f1"], official["semantic_macro_f1"], method, w)
                + r * row["render_f1_by_px"][str(radius)]
                + t * strict["text_f1"]
            )
        scores.append(stratify(values, strata))
    return scores


def error_stats(errors: dict) -> dict:
    absolute = [abs(e) for e in errors.values()]
    return {
        "loocv_mae": fmean(absolute),
        "loocv_max_abs_err": max(absolute),
        "residuals": errors,
    }


def loocv(x, indices, model: str) -> dict:
    """Fit an intercept, or intercept and slope, on the retained versions only."""
    errors = {}
    for held in indices:
        train = [i for i in indices if i != held]
        mx = fmean(x[i] for i in train)
        my = fmean(LIVE[i] for i in train)
        slope = 1.0
        if model == "linear_ols":
            ss = sum((x[i] - mx) ** 2 for i in train)
            cov = sum((x[i] - mx) * (LIVE[i] - my) for i in train)
            slope = cov / ss if ss > 1e-12 else 0.0
        errors[VERSIONS[held]] = my + slope * (x[held] - mx) - LIVE[held]
    return error_stats(errors)


def evaluate(x, indices) -> dict:
    steps = []
    ratios = []
    for a, b in zip(indices, indices[1:]):
        dx, dy = x[b] - x[a], LIVE[b] - LIVE[a]
        ratio = dy / dx if abs(dx) > 1e-12 else None
        ratios.append(ratio)
        steps.append({
            "transition": f"{VERSIONS[a]} -> {VERSIONS[b]}",
            "delta_local": dx,
            "delta_live": dy,
            "ratio_live_over_local": ratio,
        })
    monotonic = all(step["delta_local"] > 0 for step in steps)
    cv = spread = None
    if None not in ratios:
        mean = abs(fmean(ratios))
        cv = pstdev(ratios) / mean if mean > 1e-12 else None
        spread = max(ratios) / min(ratios) if monotonic else None
    models = {name: loocv(x, indices, name) for name in MODELS}
    best = min(MODELS, key=lambda m: (models[m]["loocv_mae"], models[m]["loocv_max_abs_err"]))
    return {
        "monotonic": monotonic,
        "step_conversions": steps,
        "step_ratio_cv": cv,
        "step_ratio_max_over_min": spread,
        **models,
        "best_model": best,
        "best_loocv_mae": models[best]["loocv_mae"],
        "best_loocv_max_abs_err": models[best]["loocv_max_abs_err"],
        "certified_0_1": False,
    }


def rank_key(row) -> tuple:
    return (
        not row["monotonic"],
        row["best_loocv_mae"],
        row["best_loocv_max_abs_err"],
        row["step_ratio_cv"] if row["step_ratio_cv"] is not None else math.inf,
        row["id"],
    )


def nested_selection(candidates: list[dict]) -> dict:
    """Outer holdout includes ruler and model selection, using only three inner anchors."""
    chosen, errors = {}, {}
    for held, version in enumerate(VERSIONS):
        train = [i for i in range(len(VERSIONS)) if i != held]
        inner = (
            {"id": row["id"], **evaluate(row["local_scores"], train)}
            for row in candidates
        )
        winner = min(inner, key=rank_key)
        model = winner["best_model"]
        chosen[version] = {"id": winner["id"], "model": model}
        # The outer prediction is exactly this model's precomputed held-out fold.
        row = next(r for r in candidates if r["id"] == winner["id"])
        errors[version] = row[model]["residuals"][version]
    return {"selected_without_held_anchor": chosen, **error_stats(errors)}


def sweep(cache, weights) -> dict:
    candidates = []
    for (method, w), radius, strata in product(MIXES, RADII, STRATA):
        x = local_scores(cache, method, w, radius, strata, weights)
        candidates.append({
            "id": f"{method}-s{w:.2f}-{radius}px-{strata}",
            "matching": method,
            "strict_weight": w,
            "render_radius_px": radius,
            "strata": strata,
            "local_scores": x,
            **evaluate(x, range(len(VERSIONS))),
        })
    candidates.sort(key=rank_key)
    return {
        "component_weights": dict(zip(COMPONENTS, weights, strict=True)),
        "n_candidates": len(candidates),
        "n_monotonic": sum(c["monotonic"] for c in candidates),
        "n_monotonic_mae_le_0_1": sum(
            c["monotonic"] and c["best_loocv_mae"] <= 0.1 for c in candidates
        ),
        "top_10": [c["id"] for c in candidates[:10]],
        "nested_loocv": nested_selection(candidates),
        "candidates": candidates,
    }


def render_diagnostics(cache) -> dict:
    """Separate cross-version changes from differences between drawings."""
    result = {}
    for strata, radius in product(STRATA, RADII):
        values = [
            [cache[ver][key]["render_f1_by_px"][str(radius)] for key in IDS]
            for ver in VERSIONS
        ]
        means = [stratify(row, strata) for row in values]
        spans = [max(col) - min(col) for col in zip(*values)]
        result.setdefault(strata, {})[str(radius)] = {
            "mean_f1": means,
            "delta_f1": [b - a for a, b in zip(means, means[1:])],
            "range_of_means": max(means) - min(means),
            "mean_within_drawing_range": stratify(spans, strata),
            "range_in_primary_points": PRIMARY[2] * (max(means) - min(means)),
        }
    return result


def component_means(cache) -> dict:
    result = {}
    for version, rows in cache.items():
        result[version] = {}
        for mode in ("strict", "official"):
            scores = [row[mode] for row in rows.values()]
            result[version][mode] = {
                k: fmean(item[k] for item in scores) for k in COMPONENTS
            }
            # Match the evaluator's public per-image rounding for baseline audits only.
            result[version][mode]["mean_evaluator_total_rounded_per_image"] = fmean(
                round(100 * sum((w / 100) * item[k] for k, w in zip(COMPONENTS, CONTROL)), 2)
                for item in scores
            )
    return result


def build_report(cache) -> dict:
    return {
        "schema_version": 1,
        "n_anchors": len(VERSIONS),
        "certified_0_1": False,
        "certification_blocker": "4 anchors < 6. Screening and selection use the same four versions.",
        "anchor_order": VERSIONS,
        "anchors": {
            version: {"sample_svg_dir": directory, "live_score": live}
            for version, (directory, live) in ARCHIVES.items()
        },
        "measurement": {
            "reference_dir": SAMPLE.relative_to(ROOT).as_posix(),
            "strict_version": ev.STRICT_RULER_VERSION,
            "official": "evaluator._official_capacity_for_parsed with grid exemption",
            "render": "Strict geometry masks, symmetric Euclidean disk tolerance. Base render_f1 is 4px.",
            "architecture": IDS[:5],
            "structure": IDS[5:],
            "mix": "Per drawing, shared strict fraction for vector and semantic, rest official.",
            "aggregation": "Stratum means, then architecture/structure weights. No intermediate rounding.",
            "weights": "Primary 40/30/15/15 per task. Evaluator control 40/30/20/10.",
            "order": "All score arrays follow anchor_order. Steps follow consecutive versions.",
            "step_ratio_cv": "Population SD of live/local deltas divided by absolute mean ratio. Lower is better for monotonic rulers. Undefined ratios are null.",
            "residuals": "Held-out prediction minus live score, in points. OLS uses training mean if rank deficient.",
            "ranking": "Strictly increasing first, then lower LOOCV MAE, MaxErr, ratio CV and ID. Each model is evaluated across all folds.",
            "nested_loocv": "For each holdout, select ruler and model on three versions using inner LOOCV, then predict the unseen fourth version.",
        },
        "primary": sweep(cache, PRIMARY),
        "evaluator_control": sweep(cache, CONTROL),
        "render_diagnostics": render_diagnostics(cache),
        "component_means_50_50": component_means(cache),
        "per_image": cache,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    args = parser.parse_args()
    check_inputs()
    report = build_report(measure_all(args.workers))
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for group in ("primary", "evaluator_control"):
        section = report[group]
        print(group, section["n_monotonic"], "/", section["n_candidates"], "monotonic")
        for c in section["candidates"][:10]:
            ratios = [step["ratio_live_over_local"] for step in c["step_conversions"]]
            print(c["id"], c["best_model"], c["best_loocv_mae"], c["best_loocv_max_abs_err"], ratios)
    print(REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
