"""Estimate a platform score and an empirical range from public scoring reports.

The default fits W7C, W8E, W9.1 and W9.2 on the E1b conservative ruler.
Supply a report from eval_dual_ruler.py. Leave-one-out errors are in live
points. The empirical interval has no guaranteed coverage.
--ruler archive is for replaying pre-E1 reports only. Loose diagnostics never
enter the fit, extrapolation checks or domain allowance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from png2svg import evaluator
from png2svg.evaluator import (
    ARCHIVE_ANCHORS,
    CURRENT_ANCHORS,
    PLATFORM_ANCHOR_SETS,
    PLATFORM_WEIGHTS,
    calibrate_platform_interval,
)

RULERS = {"archive": ARCHIVE_ANCHORS, "current": CURRENT_ANCHORS}
WEIGHTS = PLATFORM_WEIGHTS
EXCLUDED = {
    "official_prelim_test",
    "preliminary_20",
    "prelim_20",
    "floorplancad_blind_10",
}


def _read(path: Path) -> dict:
    # Reject held-out directories and derivative report folders before reading.
    for parts in (path.parts, path.resolve().parts):
        if any(part.casefold().startswith(tuple(EXCLUDED)) for part in parts):
            raise ValueError("Held-out inputs are excluded")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _domain_shift(triple: dict, audit: dict | None, dev: dict | None) -> dict:
    """Sampling uncertainty for two different drawing sets, in score points.

    Treat independent draws with the public score dispersion as a scale
    reference only. The ten local examples are not a random platform sample.
    With fewer than two rows use the largest public SD for that ruler, rounded up.
    """
    totals = [float(r["strict"]["total_score"]) for r in triple.get("rows", [])]
    if not all(0 <= value <= 100 for value in totals):
        raise ValueError("Invalid local drawing score")
    fallback = len(totals) < 2
    n_local = len(totals) or 10
    # W7C/W8E/W9.1/W9.2 conservative sample SDs are 5.5945, 6.2393, 6.8263, 9.2557.
    if fallback:
        sd = (
            9.26
            if triple["mean_strict"].get("ruler_version") == CURRENT_ANCHORS[0].ruler_version
            else 8.86
        )
    else:
        sd = stdev(totals)
    n_live = 20
    # Floor at one point to avoid inferring zero shift from a homogeneous
    # sample. Each diagnostic may add up to one more SE, never move the fit.
    se = max(1.0, sd * math.sqrt(1 / n_local + 1 / n_live))
    health_extra = se  # retain the full allowance if diagnostics are unavailable
    if audit is not None:
        n_health, flags = float(audit["n_drawings"]), float(audit["total_flags"])
        if not (n_health > 0 and flags >= 0 and math.isfinite(n_health + flags)):
            raise ValueError("Invalid health counts")
        health_extra = se * flags / (flags + n_health)
    dev_extra = se  # no independent dev comparison, keep the entire allowance
    if dev is not None:
        active = float(dev["active_macro_f1"])
        if not 0 <= active <= 1:
            raise ValueError("Invalid dev semantic F1")
        local = float(triple["mean_strict"]["semantic_macro_f1"])
        gap = WEIGHTS["semantic_macro_f1"] * abs(active - local)
        dev_extra = se * gap / (gap + se)
    # Cap the shift allowance at half the semantic budget. The dev taxonomy
    # differs, so a score gap is a risk signal, not a transferable penalty.
    cap = min(4 * se, WEIGHTS["semantic_macro_f1"] / 2)
    return {
        "local_drawings": n_local,
        "live_drawings": n_live,
        "local_sd": round(sd, 3),
        "fallback_sd": fallback,
        "sampling_radius": round(2 * se, 3),
        "health_extra": round(health_extra, 3),
        "health_missing": audit is None,
        "dev_extra": round(dev_extra, 3),
        "dev_missing": dev is None,
        "cap": round(cap, 3),
        "radius": round(min(cap, 2 * se + health_extra + dev_extra), 3),
    }


def _strict_features(triple: dict, ruler: str) -> dict:
    """Verify every declared scale before reading optional diagnostics."""
    strict = triple["mean_strict"]
    expected = (
        evaluator.STRICT_RULER_VERSION if ruler == "current" else evaluator.ARCHIVE_RULER_VERSION
    )
    if PLATFORM_ANCHOR_SETS.get(expected) != RULERS[ruler]:
        raise ValueError(f"No matching registered anchors for {ruler} ruler_version {expected!r}")
    for item in (triple, strict, *(r["strict"] for r in triple.get("rows", []))):
        if "ruler_version" in item and item["ruler_version"] != expected:
            raise ValueError(f"Report ruler_version does not match {expected}")
    if "ruler_version" in strict or "ruler_version" in triple:
        return dict(strict, ruler_version=expected)

    # Original JSON files predate tagging. Only replay the three known
    # feature tuples, with an explicit request for the historical ruler.
    if ruler != "archive" or not any(
        strict["total_score"] == a.strict
        and all(strict[k] == getattr(a, k) for k in WEIGHTS)
        and triple["mean_official"]["vector_f1"] == a.official_vector_f1
        for a in ARCHIVE_ANCHORS
    ):
        raise ValueError("Missing ruler_version. Re-score with eval_dual_ruler.py.")
    return dict(strict, ruler_version=expected)


def predict_platform_score(
    triple_eval: Path,
    health: Path | None = None,
    floorplancad: Path | None = None,
    *,
    ruler: str = "current",
) -> dict:
    """Never follow embedded paths. Choose the version of the public report."""
    if ruler not in RULERS:
        raise ValueError("Expected archive or current strict ruler")
    triple = _read(triple_eval)
    strict = _strict_features(triple, ruler)
    audit = _read(health) if health is not None else None
    score = float(strict["total_score"])
    components = {}
    for name, weight in WEIGHTS.items():
        values = {
            key: float(triple[f"mean_{key}"][name]) for key in ("strict", "official", "legacy")
        }
        if not all(0 <= value <= 1 for value in values.values()):
            raise ValueError(f"Invalid report component {name}")
        components[name] = {
            **values,
            "strict_points": round(weight * values["strict"], 4),
        }

    dev = None
    if floorplancad is not None:
        summary = _read(floorplancad)
        if summary["split"] != "floorplancad_dev_20":
            raise ValueError("Expected FloorPlanCAD dev_20 summary")
        dev = {
            "active_macro_f1": summary["mean_semantic_macro_f1_active"],
            "gt_only_macro_f1": summary["mean_semantic_macro_f1_gt_only"],
            "geometry_recall": summary["mean_geom_recall_on_human_gt"],
            "fp_classes": summary.get("total_fp_class_occurrences"),
            "fn_classes": summary.get("total_fn_class_occurrences"),
        }

    shift = _domain_shift(dict(triple, mean_strict=strict), audit, dev)
    interval = calibrate_platform_interval(
        strict,
        triple["mean_official"],
        anchors=PLATFORM_ANCHOR_SETS[strict["ruler_version"]],
        domain_radius=shift["radius"],
    )
    return {
        **interval,
        "ruler": ruler,
        "domain_shift": shift,
        # Preserve historical output names as aliases, at the same precision.
        "predicted_live_score": interval["point"],
        "uncertainty_band": [interval["low"], interval["high"]],
        "extrapolation": interval["extrapolated"],
        "strict_mean": score,
        "calibration_delta": round(interval["point"] - score, 1),
        "components": components,
        # Deprecated key for older consumers. The two interval contributions
        # above are computed from these summaries, never used to fit slopes.
        "diagnostics_only": {
            "floorplancad_dev_20": dev,
            "health": None
            if audit is None
            else {
                k: audit[k]
                for k in (
                    "n_drawings",
                    "total_flags",
                    "mean_target_labeled_ratio",
                    "mean_text_chars_per_100k_ink",
                )
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triple-eval", "--triple", required=True, type=Path)
    parser.add_argument("--health", type=Path, help="Optional health diagnostics")
    parser.add_argument("--floorplancad", "--dev", type=Path, help="Optional dev_20 summary")
    parser.add_argument(
        "--ruler",
        choices=tuple(RULERS),
        default="current",
        help="Use archive only to replay historical pre-E1 reports.",
    )
    parser.add_argument("--out", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    result = predict_platform_score(
        args.triple_eval, args.health, args.floorplancad, ruler=args.ruler
    )
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    print("metric               strict  official  legacy  strict_pts", file=sys.stderr)
    for name, row in result["components"].items():
        print(
            f"{name:19} {row['strict']:7.4f}  {row['official']:8.4f}  "
            f"{row['legacy']:6.4f}  {row['strict_points']:10.4f}",
            file=sys.stderr,
        )
    diag = result["diagnostics_only"]
    health = diag["health"]
    dev = diag["floorplancad_dev_20"]
    print(
        f"ruler={result['ruler_version']}  strict={result['strict_mean']:.3f}  "
        f"predicted_live={result['point']:.1f}  band={result['uncertainty_band']}  "
        f"domain_radius={result['domain_radius']:.1f}  "
        f"extrapolation={result['extrapolated']}  {result['reliability']}",
        file=sys.stderr,
    )
    print(
        f"loo_mae={result['loo_mae']:.6f}  loo_max_abs_err={result['loo_max_abs_err']:.6f}  "
        f"mean_baseline_mae={result['mean_baseline_mae']:.6f}  "
        f"interval_width={result['interval_width']:.1f}",
        file=sys.stderr,
    )
    if health is not None:
        print(
            f"dev={dev['active_macro_f1'] if dev else 'N/A'}  flags={health['total_flags']}  "
            f"target_ratio={health['mean_target_labeled_ratio']:.4f}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
