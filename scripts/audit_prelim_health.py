"""Zero-reference health audit for a directory of PNG drawings and predicted SVGs.

The audit intentionally measures only generic input and output properties.  It does
not load reference SVGs or use drawing identifiers to alter any thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from png2svg.contracts import TARGET_SEMANTIC_SET


ARCHITECTURAL_CLASSES = (
    "wall",
    "glass",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "stairs",
    "elevator",
    "sink",
    "toilet",
    "bathtub",
    "squat_toilet",
    "urinal",
    "other_plumbing_fixture",
    "table",
    "chair",
    "bed",
    "sofa",
    "parking_space",
)
STRUCTURAL_CLASSES = ("concrete_beam", "steel_beam", "foundation", "pile", "rebar")
GEOMETRY_TAGS = frozenset(("line", "path", "circle"))
ARC_RE = re.compile(
    r"^\s*M\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[,\s]+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[,\s]+A\s*"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[,\s]+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[,\s]+"
    r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?[,\s]+([01])[,\s]+([01])[,\s]+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)[,\s]+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _input_png(drawing_dir: Path) -> Path:
    pngs = sorted((drawing_dir / "input").glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No input PNG found under {drawing_dir / 'input'}")
    return pngs[0]


def _read_input_stats(png_path: Path) -> tuple[int, int, int]:
    with Image.open(png_path) as image:
        gray = image.convert("L")
        width, height = gray.size
        ink_pixels = sum(pixel < 200 for pixel in gray.getdata())
    return width, height, ink_pixels


def _arc_values(path_data: str) -> tuple[float, float, float, float] | None:
    match = ARC_RE.match(path_data)
    if match is None:
        return None
    x1, y1, rx, ry, _large_arc, _sweep, x2, y2 = (
        float(value) for value in match.groups()
    )
    radius = 0.5 * (abs(rx) + abs(ry))
    return x1, y1, radius, math.hypot(x2 - x1, y2 - y1)


def _read_svg_stats(svg_path: Path) -> dict[str, object]:
    root = ET.parse(svg_path).getroot()
    tag_counts: Counter[str] = Counter()
    semantic_counts: Counter[str] = Counter()
    arc_count = 0
    bad_arc_count = 0
    text_chars = 0

    for element in root.iter():
        tag = _local_name(element.tag)
        if tag in GEOMETRY_TAGS:
            tag_counts[tag] += 1
            semantic = element.get("data-semantic-name")
            if semantic:
                semantic_counts[semantic] += 1
            if tag == "path":
                arc = _arc_values(element.get("d", ""))
                if arc is not None:
                    arc_count += 1
                    _x1, _y1, radius, chord = arc
                    if radius < 0.5 * chord:
                        bad_arc_count += 1
        elif tag == "text":
            text_chars += len("".join(element.itertext()))

    geom_count = sum(tag_counts.values())
    non_150_stroke_widths = sum(
        1
        for element in root.iter()
        if _local_name(element.tag) in GEOMETRY_TAGS
        and element.get("stroke-width") != "1.50"
    )
    target_labeled_count = sum(
        count for semantic, count in semantic_counts.items() if semantic in TARGET_SEMANTIC_SET
    )
    target_labeled_ratio = target_labeled_count / geom_count if geom_count else 0.0
    annotation_count = semantic_counts.get("annotation", 0)
    return {
        "geom_count": geom_count,
        "line_count": tag_counts["line"],
        "arc_count": arc_count,
        "circle_count": tag_counts["circle"],
        "non_150_stroke_widths": non_150_stroke_widths,
        "bad_arc_count": bad_arc_count,
        "target_labeled_count": target_labeled_count,
        "target_labeled_ratio": round(target_labeled_ratio, 6),
        "annotation_count": annotation_count,
        "active_classes": sorted(semantic_counts),
        "text_chars": text_chars,
        "semantic_counts": dict(sorted(semantic_counts.items())),
        "architectural_class_counts": {
            name: semantic_counts.get(name, 0) for name in ARCHITECTURAL_CLASSES
        },
        "structural_class_counts": {
            name: semantic_counts.get(name, 0) for name in STRUCTURAL_CLASSES
        },
    }


def _flags(stats: dict[str, object]) -> list[str]:
    text_density = float(stats["text_chars_per_100k_ink"])
    geom_count = int(stats["geom_count"])
    arc_count = int(stats["arc_count"])
    circle_count = int(stats["circle_count"])
    architectural = stats["architectural_class_counts"]
    structural = stats["structural_class_counts"]
    assert isinstance(architectural, dict)
    assert isinstance(structural, dict)
    building_present = any(architectural.values())
    structure_present = any(structural.values())
    return [
        flag
        for flag, condition in (
            ("LOW_TEXT_RECALL", text_density < 35.0),
            ("EXCESS_TEXT_NOISE", text_density > 550.0),
            (
                "STRUCT_ARCH_CONFLICT",
                sum(int(value) for value in structural.values()) >= 100
                and (int(architectural.get("wall", 0)) > 0 or building_present),
            ),
            ("LOW_SEMANTIC_RATIO", float(stats["target_labeled_ratio"]) < 0.30),
            ("MISSING_CIRCLES_OR_ARCS", geom_count >= 500 and arc_count + circle_count < 10),
            (
                "INVALID_STROKE_OR_ARC",
                int(stats["non_150_stroke_widths"]) > 0 or int(stats["bad_arc_count"]) > 0,
            ),
        )
        if condition
    ]


def _audit_drawing(drawing_dir: Path, svg_dir: Path) -> dict[str, object]:
    drawing_id = drawing_dir.name
    png_path = _input_png(drawing_dir)
    svg_path = svg_dir / f"{drawing_id}.svg"
    if not svg_path.is_file():
        raise FileNotFoundError(f"Missing SVG for {drawing_id}: {svg_path}")
    width, height, ink_pixels = _read_input_stats(png_path)
    stats = _read_svg_stats(svg_path)
    text_density = (int(stats["text_chars"]) * 100000.0 / ink_pixels) if ink_pixels else 0.0
    stats.update(
        {
            "id": drawing_id,
            "input_png": str(png_path),
            "width": width,
            "height": height,
            "ink_pixels": ink_pixels,
            "text_chars_per_100k_ink": round(text_density, 6),
        }
    )
    stats["flags"] = _flags(stats)
    return stats


def _print_summary(summary: dict[str, object]) -> None:
    rows = summary["per_drawing"]
    assert isinstance(rows, list)
    headers = ("id", "geom", "target%", "text/100k", "flags")
    print(" | ".join(headers))
    print(" | ".join("---" for _ in headers))
    for row in rows:
        assert isinstance(row, dict)
        ratio = 100.0 * float(row["target_labeled_ratio"])
        flags = ", ".join(row["flags"]) if row["flags"] else "-"
        print(
            f"{row['id']} | {row['geom_count']} | {ratio:.2f}% | "
            f"{float(row['text_chars_per_100k_ink']):.2f} | {flags}"
        )
    print()
    print(f"Drawings: {len(rows)}")
    print(f"Mean target-labeled ratio: {float(summary['mean_target_labeled_ratio']):.4f}")
    print(f"Mean text chars per 100k ink: {float(summary['mean_text_chars_per_100k_ink']):.2f}")
    print(f"Total flags: {summary['total_flags']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a zero-reference health audit on PNG/SVG drawings")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset root containing <id>/input/*.png")
    parser.add_argument("--svg-dir", type=Path, required=True, help="Directory containing <id>.svg predictions")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
    args = parser.parse_args()

    if not args.dataset.is_dir():
        parser.error(f"Dataset directory does not exist: {args.dataset}")
    drawing_dirs = sorted(path for path in args.dataset.iterdir() if path.is_dir())
    rows = [_audit_drawing(path, args.svg_dir) for path in drawing_dirs]
    summary = {
        "dataset": str(args.dataset),
        "svg_dir": str(args.svg_dir),
        "n_drawings": len(rows),
        "mean_target_labeled_ratio": round(
            sum(float(row["target_labeled_ratio"]) for row in rows) / len(rows), 6
        )
        if rows
        else 0.0,
        "mean_text_chars_per_100k_ink": round(
            sum(float(row["text_chars_per_100k_ink"]) for row in rows) / len(rows), 6
        )
        if rows
        else 0.0,
        "total_flags": sum(len(row["flags"]) for row in rows),
        "per_drawing": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
