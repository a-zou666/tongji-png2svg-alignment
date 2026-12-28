"""Score official_sample with conservative strict, loose diagnostics, legacy and official."""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from png2svg.evaluator import (
    evaluate_svg_pair,
    evaluate_svg_pair_official,
    evaluate_svg_pair_strict,
)


def _check_ref_dir(ref_dir: Path) -> None:
    forbidden_parts = {
        "official_prelim_test",
        "preliminary_20",
        "prelim_20",
        "floorplancad_blind_10",
    }
    if {part.casefold() for part in ref_dir.resolve().parts} & forbidden_parts:
        raise ValueError("Held-out test/blind reference directories are excluded")


def _reference_sample_dirs(ref_dir: Path) -> list[Path]:
    sample_dirs = sorted(
        path for path in ref_dir.iterdir() if path.is_dir() and (path / "reference.svg").is_file()
    )
    if not sample_dirs:
        raise FileNotFoundError(f"No reference.svg sample directories found under {ref_dir}")
    return sample_dirs


def _svg_stats(svg_path: Path) -> dict[str, object]:
    tree = ET.parse(svg_path)
    root = tree.getroot()
    tags: Counter[str] = Counter()
    stroke_widths: Counter[str] = Counter()
    semantics: Counter[str] = Counter()
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in {"line", "path", "circle", "text", "polyline", "polygon", "rect", "ellipse"}:
            tags[tag] += 1
            sw = elem.get("stroke-width")
            if sw is not None:
                stroke_widths[sw] += 1
            sem = elem.get("data-semantic-name")
            if sem:
                semantics[sem] += 1
    return {
        "counts": dict(tags),
        "stroke_widths_top": dict(stroke_widths.most_common(5)),
        "semantics": dict(semantics),
    }


def _find_input_size(sample_dir: Path) -> tuple[int, int]:
    input_dir = sample_dir / "input"
    pngs = sorted(input_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG input found under {input_dir}")
    with Image.open(pngs[0]) as im:
        return im.size


def _report_to_dict(report) -> dict[str, object]:
    out: dict[str, object] = {
        "total_score": round(float(report.total_score), 4),
        "vector_f1": round(float(report.vector_f1), 4),
        "semantic_macro_f1": round(float(report.semantic_macro_f1), 4),
        "render_f1": round(float(report.render_f1), 4),
        "text_f1": round(float(report.text_f1), 4),
    }
    if hasattr(report, "ruler_version"):
        out["ruler_version"] = report.ruler_version
    for attr in ("false_positive_classes", "absent_fp_classes", "per_class_f1"):
        if hasattr(report, attr):
            val = getattr(report, attr)
            if isinstance(val, (list, tuple, set)):
                out[attr] = sorted(val)
            elif isinstance(val, dict):
                out[attr] = {k: round(float(v), 4) for k, v in val.items()}
    return out


def _mean_report(rows: list[dict], key: str) -> dict:
    mean: dict[str, float | str] = {
        k: round(sum(r[key][k] for r in rows) / len(rows), 4)
        for k in ("total_score", "vector_f1", "semantic_macro_f1", "render_f1", "text_f1")
    }
    versions = {r[key].get("ruler_version") for r in rows}
    if len(versions) != 1:
        raise ValueError(f"Mixed ruler versions in {key}")
    version = versions.pop()
    if version is not None:
        mean["ruler_version"] = version
    return mean


def _direction(delta: float) -> int:
    return (delta > 0) - (delta < 0)


def _diagnostics(
    rows: list[dict], render_1px: dict[str, float], baseline: dict | None = None
) -> dict:
    """Keep the composition weights and finer render tolerance out of all scoring."""
    arch_weight, struct_weight = 0.82, 0.18

    def render_means(group: list[dict]) -> dict:
        return {
            "render_f1_1px": round(sum(render_1px[r["id"]] for r in group) / len(group), 4),
            "render_f1_4px": round(sum(r["strict"]["render_f1"] for r in group) / len(group), 4),
        }

    def stratum(numbers: range) -> dict | None:
        ids = {f"{number:03d}" for number in numbers}
        group = [r for r in rows if r["id"] in ids]
        if not group:
            return None
        return {
            "count": len(group),
            "ids": [r["id"] for r in group],
            "strict": _mean_report(group, "strict"),
            "official": _mean_report(group, "official"),
            **render_means(group),
        }

    architecture = stratum(range(1, 6))
    structure = stratum(range(6, 11))

    def weighted(key: str) -> float | None:
        if architecture is None or structure is None:
            return None
        return round(
            arch_weight * architecture[key]["total_score"]
            + struct_weight * structure[key]["total_score"],
            4,
        )

    previous = {}
    if baseline is not None:
        previous = {r["id"]: r for r in baseline["rows"]}
        if len(previous) != len(baseline["rows"]):
            raise ValueError("Duplicate sample ID in baseline evaluation")
        # Older reports can lack version tags. Reject explicit scale mismatches.
        version = rows[0]["strict"].get("ruler_version")
        for report in (
            baseline,
            baseline.get("mean_strict", {}),
            *(r["strict"] for r in previous.values()),
        ):
            if "ruler_version" in report and report["ruler_version"] != version:
                raise ValueError("Baseline ruler_version does not match current strict evaluation")

    per_image = {}
    compared = agreed = 0
    for row in rows:
        pid = row["id"]
        detail = {
            "render_f1_1px": render_1px[pid],
            "render_f1_4px": row["strict"]["render_f1"],
        }
        if pid in previous:
            old = previous[pid]
            strict_delta = row["strict"]["total_score"] - old["strict"]["total_score"]
            official_delta = row["official"]["total_score"] - old["official"]["total_score"]
            # A tie agrees only with another tie.
            same = _direction(strict_delta) == _direction(official_delta)
            detail.update(
                strict_delta=round(strict_delta, 4),
                official_delta=round(official_delta, 4),
                direction_agrees=same,
            )
            compared += 1
            agreed += same
        per_image[pid] = detail

    return {
        "architecture": architecture,
        "structure": structure,
        "arch_weight": arch_weight,
        "struct_weight": struct_weight,
        "basis": "D2 prelim composition diagnostic",
        "prelim_weighted_strict": weighted("strict"),
        "prelim_weighted_official": weighted("official"),
        **render_means(rows),
        "direction_agreement": agreed if compared else None,
        "direction_compared": compared,
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--ref-dir", type=Path, default=REPO_ROOT / "data" / "official_sample")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline-eval",
        type=Path,
        help="Compare strict and official score directions for shared IDs in a previous JSON.",
    )
    parser.add_argument(
        "--no-grid-exemption",
        action="store_true",
        help="Disable the strict grid mask for an uncalibrated ablation.",
    )
    args = parser.parse_args()

    _check_ref_dir(args.ref_dir)
    sample_dirs = _reference_sample_dirs(args.ref_dir)
    baseline = None
    if args.baseline_eval is not None:
        _check_ref_dir(args.baseline_eval)
        baseline = json.loads(args.baseline_eval.read_text(encoding="utf-8-sig"))
    render_1px: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    for sample_dir in sample_dirs:
        pid = sample_dir.name
        ref_svg = sample_dir / "reference.svg"
        pred_svg = args.pred_dir / f"{pid}.svg"
        if not pred_svg.exists():
            raise FileNotFoundError(f"Missing predicted SVG: {pred_svg}")
        width, height = _find_input_size(sample_dir)
        strict_rep = evaluate_svg_pair_strict(
            pred_svg,
            ref_svg,
            width,
            height,
            problem_id=pid,
            grid_exemption=not args.no_grid_exemption,
            include_loose=True,
            include_render_1px=True,
        )
        assert strict_rep.loose is not None
        assert strict_rep.render_f1_1px is not None
        render_1px[pid] = round(strict_rep.render_f1_1px, 4)
        legacy_rep = evaluate_svg_pair(pred_svg, ref_svg, width, height, problem_id=pid)
        official_rep = evaluate_svg_pair_official(pred_svg, ref_svg, width, height, problem_id=pid)
        row = {
            "id": pid,
            "width": width,
            "height": height,
            "strict": _report_to_dict(strict_rep),
            "loose": _report_to_dict(strict_rep.loose),
            "split_sensitivity": strict_rep.split_sensitivity,
            "legacy": _report_to_dict(legacy_rep),
            "official": _report_to_dict(official_rep),
            "pred_stats": _svg_stats(pred_svg),
            "ref_stats": _svg_stats(ref_svg),
        }
        rows.append(row)
        print(
            f"[{pid}] strict={row['strict']['total_score']:6.2f} "
            f"(V={row['strict']['vector_f1']:.3f} S={row['strict']['semantic_macro_f1']:.3f} "
            f"R={row['strict']['render_f1']:.3f} T={row['strict']['text_f1']:.3f}) | "
            f"loose={row['loose']['total_score']:6.2f} "
            f"split_sensitivity={row['split_sensitivity']:+.2f} | "
            f"legacy={row['legacy']['total_score']:6.2f} | "
            f"official={row['official']['total_score']:6.2f} | "
            f"path={row['pred_stats']['counts'].get('path', 0)}/{row['ref_stats']['counts'].get('path', 0)} "
            f"line={row['pred_stats']['counts'].get('line', 0)}/{row['ref_stats']['counts'].get('line', 0)}",
            flush=True,
        )

    mean_strict = _mean_report(rows, "strict")
    mean_loose = _mean_report(rows, "loose")
    sensitivity = round(mean_loose["total_score"] - mean_strict["total_score"], 4)
    mean_legacy = _mean_report(rows, "legacy")
    mean_official = _mean_report(rows, "official")
    summary = {
        "ruler_version": mean_strict["ruler_version"],
        "mean_loose": mean_loose,
        "split_sensitivity": sensitivity,
        "pred_dir": str(args.pred_dir),
        "ref_dir": str(args.ref_dir),
        "mean_strict": mean_strict,
        "mean_legacy": mean_legacy,
        "mean_official": mean_official,
        "rows": rows,
        "diagnostics": _diagnostics(rows, render_1px, baseline),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"MEAN strict={mean_strict} | loose (diagnostic only)={mean_loose} | "
        f"split_sensitivity={sensitivity:+.4f} | legacy={mean_legacy} | official={mean_official}"
    )
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
