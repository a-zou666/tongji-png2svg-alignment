"""Descriptive comparison of the archived PNG2SVG predictions, without reference drawings.

Run with Python -I -B scripts/analyze_prelim_domain_shift.py. Only the fixed
archives below are inputs. Never follow paths inside the health/score reports.
"""
from __future__ import annotations

import json
import math
import statistics as stats
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "deliverables"
OUTPUT = BASE / "prelim_domain_shift_alignment.json"
SCORE_FILE = "platform_score_alignment_report.json"
SAMPLE, PRELIM = "official_sample", "prelim_20"
ARCH, STRUCT = "sample_arch_5", "sample_struct_5"
RISK, REST = "prelim_risk_6", "prelim_other_14"
ARCHIVES = {
    "W7C": ("official_sample_after", "official_prelim_20_svgs", "prelim_health_w7c.json"),
    "W8E": ("official_sample_w8e_oof", "official_prelim_20_svgs_w8", "prelim_health_w8e.json"),
    "W9.1": ("official_sample_w9_1_oof_svgs", "official_prelim_20_svgs_w9_1", "prelim_health_w9_1.json"),
    "W9.2": ("official_sample_w9_2_oof_svgs", "official_prelim_20_svgs_w9_2", "prelim_health_w9_2.json"),
}
VERSIONS = list(ARCHIVES)
STEPS = [f"{a} -> {b}" for a, b in zip(VERSIONS, VERSIONS[1:])]
IDS = {domain: [f"{i:03d}" for i in range(1, n + 1)] for domain, n in ((SAMPLE, 10), (PRELIM, 20))}
HIGH_RISK = "002 005 014 016 018 020".split()
GROUPS = {
    SAMPLE: (SAMPLE, IDS[SAMPLE]),
    ARCH: (SAMPLE, IDS[SAMPLE][:5]),
    STRUCT: (SAMPLE, IDS[SAMPLE][5:]),
    PRELIM: (PRELIM, IDS[PRELIM]),
    RISK: (PRELIM, HIGH_RISK),
    REST: (PRELIM, [i for i in IDS[PRELIM] if i not in HIGH_RISK]),
}
COMPARISONS = [(PRELIM, SAMPLE), (RISK, REST), (RISK, SAMPLE), (RISK, ARCH), (RISK, STRUCT),
               (REST, ARCH), (REST, STRUCT), (PRELIM, ARCH), (PRELIM, STRUCT)]
ADDITIVE = ("line_count", "line_length_px", "arc_count", "circle_count", "arc_length_px",
            "circle_length_px", "total_geometry_length_px", "geom_count", "text_count", "text_chars",
            "target_labeled_count", "annotation_count", "none_count", "zero_length_lines",
            "non_150_stroke_widths")
RATES = {"target_coverage_pct", "annotation_pct", "none_pct", "any_label_pct"}
KEY_METRICS = ("line_count", "line_mean_px", "line_median_px", "line_length_px",
               "segments_per_1000px", "total_geometry_length_px", "arc_count", "circle_count",
               "text_count", "text_chars", "target_coverage_pct", "none_pct",
               "lines_per_mpx", "text_chars_per_mpx")


def require(test, message):
    if not test:
        raise ValueError(message)


def load_json(name):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def subtract(new, old):
    return {k: new[k] - old[k] for k in old}


def label_delta(new, old):
    return {k: new.get(k, 0) - old.get(k, 0) for k in sorted(set(new) | set(old))
            if new.get(k, 0) != old.get(k, 0)}


def relative(new, old):
    return {k: 100 * (new[k] - v) / v if v else None for k, v in old.items() if k not in RATES}


def coverage(x):
    n = x["geom_count"]
    return {
        "target_coverage_pct": 100 * x["target_labeled_count"] / n,
        "annotation_pct": 100 * x["annotation_count"] / n,
        "none_pct": 100 * x["none_count"] / n,
        "any_label_pct": 100 * (1 - x["none_count"] / n),
    }


def arc_length(path):
    # The archived paths are single absolute circular arcs. SVG expands a
    # radius shorter than half the chord, including in the early W7C files.
    s = path.split()
    require(len(s) == 11 and s[0] == "M" and s[3] == "A" and s[4] == s[5]
            and s[7] in ("0", "1") and s[8] in ("0", "1"), "Unsupported arc")
    x, y, r, _, _, large, _, u, v = map(float, s[1:3] + s[4:])
    half = math.hypot(u - x, v - y) / 2
    require(r > 0 and half > 0, "Degenerate arc")
    radius = max(half, r)
    angle = 2 * math.asin(half / radius)
    return radius * (math.tau - angle if large else angle), int(half > r)


@dataclass
class Drawing:
    metrics: dict
    labels: Counter
    lengths: list
    size: tuple
    lines: Counter
    text: Counter
    radius_expansions: int


def parse_svg(path):
    root = ET.parse(path).getroot()
    w, h = int(root.attrib["width"]), int(root.attrib["height"])
    require(list(map(float, root.attrib["viewBox"].split())) == [0, 0, w, h]
            and "transform" not in root.attrib, f"Unexpected coordinate system in {path}")
    labels, lines, text = Counter(), Counter(), Counter()
    lengths, arcs, circles = [], [], []
    nonstandard = expansions = chars = 0
    for e in root:
        kind = e.tag.rsplit("}", 1)[-1]
        if kind == "text":
            content = "".join(e.itertext())
            text[tuple(sorted(e.attrib.items())), content] += 1
            chars += len(content)
            continue
        require("transform" not in e.attrib, f"Transformed geometry in {path}")
        label = e.get("data-semantic-name") or "None"
        labels[label] += 1
        nonstandard += float(e.attrib["stroke-width"]) != 1.5
        if kind == "line":
            x, y, u, v = (float(e.attrib[k]) for k in ("x1", "y1", "x2", "y2"))
            lengths.append(math.hypot(u - x, v - y))
            lines[tuple(sorted(((x, y), (u, v))))] += 1
        elif kind == "path":
            length, expanded = arc_length(e.attrib["d"])
            arcs.append(length)
            expansions += expanded
        elif kind == "circle":
            circles.append(math.tau * float(e.attrib["r"]))
        else:
            raise ValueError(f"Unexpected element {kind} in {path}")
    geom = sum(labels.values())
    length = math.fsum(lengths)
    area = w * h / 1e6
    m = {
        "line_count": len(lengths), "line_mean_px": stats.fmean(lengths),
        "line_median_px": stats.median(lengths), "line_length_px": length,
        "segments_per_1000px": 1000 * len(lengths) / length,
        "zero_length_lines": lengths.count(0), "non_150_stroke_widths": nonstandard,
        "arc_count": len(arcs), "circle_count": len(circles),
        "arc_length_px": math.fsum(arcs), "circle_length_px": math.fsum(circles),
        "total_geometry_length_px": length + math.fsum(arcs) + math.fsum(circles),
        "text_count": sum(text.values()), "text_chars": chars, "geom_count": geom,
        "none_count": labels["None"], "annotation_count": labels["annotation"],
        "target_labeled_count": geom - labels["None"] - labels["annotation"],
        "lines_per_mpx": len(lengths) / area, "text_chars_per_mpx": chars / area,
    }
    m.update(coverage(m))
    return Drawing(m, labels, lengths, (w, h), lines, text, expansions)


def verify_health(drawing, health):
    m = drawing.metrics
    keys = ("line_count", "arc_count", "circle_count", "geom_count", "target_labeled_count",
            "annotation_count", "text_chars", "non_150_stroke_widths")
    require(all(m[k] == health[k] for k in keys)
            and drawing.size == (health["width"], health["height"])
            and abs(m["target_coverage_pct"] / 100 - health["target_labeled_ratio"]) <= 0.00000051
            and {k: v for k, v in drawing.labels.items() if k != "None"} == health["semantic_counts"],
            f"Health mismatch on {health['id']}")
    return {k: health[k] for k in ("flags", "ink_pixels", "text_chars_per_100k_ink", "bad_arc_count")}


def centerlines(drawing):
    """One bit per canvas pixel. Sample each line at integer major-axis steps."""
    w, h = drawing.size
    rows = [0] * h
    for a, b in drawing.lines:
        x, y = map(round, a)
        u, v = map(round, b)
        if x == u and y == v:
            if 0 <= y < h and 0 <= x < w:
                rows[y] |= 1 << x
            continue
        if y == v:
            left, right = max(0, x), min(w - 1, u)
            if 0 <= y < h and right >= left:
                rows[y] |= ((1 << (right - left + 1)) - 1) << left
            continue
        steps = max(u - x, abs(v - y))
        dx, dy = (u - x) / steps, (v - y) / steps
        for i in range(steps + 1):
            px, py = round(x + i * dx), round(y + i * dy)
            if 0 <= py < h and 0 <= px < w:
                rows[py] |= 1 << px
    return rows


def fraction_near(source, target):
    # Square neighbourhood of radius one, independent of SVG stroke width.
    padded = [0, *target, 0]
    hits = 0
    for i, row in enumerate(source):
        near = padded[i] | padded[i + 1] | padded[i + 2]
        hits += (row & (near | (near << 1) | (near >> 1))).bit_count()
    return hits / sum(row.bit_count() for row in source)


def paired(a, b, old_mask, new_mask):
    """Compare predictions to predictions. Neither side is ground truth."""
    require(a.size == b.size, "Canvas changed across versions")
    forward = fraction_near(old_mask, new_mask)
    reverse = fraction_near(new_mask, old_mask)
    common = sum((a.lines & b.lines).values())
    texts = sum((a.text & b.text).values())
    return {
        "delta": subtract(b.metrics, a.metrics),
        "relative_pct": relative(b.metrics, a.metrics),
        "semantic_count_delta": label_delta(b.labels, a.labels),
        "agreement": {
            "exact_lines": common,
            "exact_line_dice_pct": 200 * common / (len(a.lengths) + len(b.lengths)),
            "old_near_new_pct": 100 * forward, "new_near_old_pct": 100 * reverse,
            "centerline_f1_1px_pct": 200 * forward * reverse / (forward + reverse) if forward + reverse else 0,
            "text_elements_removed": a.metrics["text_count"] - texts,
            "text_elements_added": b.metrics["text_count"] - texts,
        },
    }


def summarize(rows, lengths):
    values = [x["metrics"] for x in rows]
    totals = {k: sum(x[k] for x in values) for k in ADDITIVE}
    pooled = {
        **coverage(totals),
        "line_mean_px": stats.fmean(lengths), "line_median_px": stats.median(lengths),
        "segments_per_1000px": 1000 * len(lengths) / totals["line_length_px"],
    }
    result = {
        "n": len(rows), "totals": totals, "pooled": pooled,
        "mean_per_drawing": {k: stats.fmean(r[k] for r in values) for k in values[0]},
        "median_per_drawing": {k: stats.median(r[k] for r in values) for k in KEY_METRICS},
        "semantic_counts": sum((x["semantic_counts"] for x in rows), Counter()),
    }
    if "health" in rows[0]:
        result["health_flags"] = Counter(f for x in rows for f in x["health"]["flags"])
        result["mean_text_chars_per_100k_ink"] = stats.fmean(
            x["health"]["text_chars_per_100k_ink"] for x in rows)
    return result


def summarize_step(old, new, pairs):
    delta = [x["delta"] for x in pairs]
    agreement = [x["agreement"] for x in pairs]
    return {
        "n": len(pairs),
        "totals_delta": subtract(new["totals"], old["totals"]),
        "totals_change_pct": relative(new["totals"], old["totals"]),
        "pooled_delta": subtract(new["pooled"], old["pooled"]),
        "pooled_change_pct": relative(new["pooled"], old["pooled"]),
        "mean_paired_delta": subtract(new["mean_per_drawing"], old["mean_per_drawing"]),
        "median_paired_delta": {k: stats.median(row[k] for row in delta) for k in KEY_METRICS},
        "directions_up_flat_down": {
            k: [sum(row[k] > 0 for row in delta), sum(row[k] == 0 for row in delta),
                sum(row[k] < 0 for row in delta)] for k in KEY_METRICS
        },
        "mean_agreement": {k: stats.fmean(row[k] for row in agreement) for k in agreement[0]},
        "semantic_count_delta": label_delta(new["semantic_counts"], old["semantic_counts"]),
    }


def contrasts(rows):
    """Independent domains. Within a step, compare distributions of paired changes."""
    out = {}
    for left, right in COMPARISONS:
        a, b = rows[left], rows[right]
        diff, cliff = {}, {}
        for k in KEY_METRICS:
            x, y = [r[k] for r in a], [r[k] for r in b]
            diff[k] = stats.fmean(x) - stats.fmean(y)
            cliff[k] = sum((u > v) - (u < v) for u in x for v in y) / (len(x) * len(y))
        out[f"{left} minus {right}"] = {"mean_difference": diff, "cliffs_delta": cliff}
    return out


def analyze_archives():
    versions, transitions, checks = {}, {}, {}
    drawings = {k: {i: {"versions": {}, "transitions": {}} for i in ids} for k, ids in IDS.items()}
    previous, masks = {}, {}
    for index, (v, (sample, prelim, health_name)) in enumerate(ARCHIVES.items()):
        report = load_json(health_name)
        health = {r["id"]: r for r in report["per_drawing"]}
        require(sorted(health) == IDS[PRELIM] and len(report["per_drawing"]) == report["n_drawings"] == 20
                and report["svg_dir"].replace("\\", "/").split("/")[-1] == prelim, "Unexpected health archive")
        current, new_masks = {}, {}
        for domain, folder in ((SAMPLE, sample), (PRELIM, prelim)):
            directory = BASE / folder
            require(sorted(p.stem for p in directory.glob("*.svg")) == IDS[domain], f"Check {folder}")
            for i in IDS[domain]:
                key = domain, i
                record = drawings[domain][i]
                d = current[key] = parse_svg(directory / f"{i}.svg")
                new_masks[key] = centerlines(d)
                row = {"metrics": d.metrics, "semantic_counts": d.labels, "canvas": d.size,
                       "arc_radius_expansions": d.radius_expansions}
                if domain == PRELIM:
                    row["health"] = verify_health(d, health[i])
                record["versions"][v] = row
                if index:
                    record["transitions"][STEPS[index - 1]] = paired(
                        previous[key], d, masks[key], new_masks[key])
        groups, levels, changes, deltas = {}, {}, {}, {}
        for g, (domain, ids) in GROUPS.items():
            rows = [drawings[domain][i]["versions"][v] for i in ids]
            lengths = [x for i in ids for x in current[domain, i].lengths]
            groups[g] = summarize(rows, lengths)
            levels[g] = [r["metrics"] for r in rows]
            if index:
                pairs = [drawings[domain][i]["transitions"][STEPS[index - 1]] for i in ids]
                changes[g] = summarize_step(versions[VERSIONS[index - 1]]["groups"][g], groups[g], pairs)
                deltas[g] = [p["delta"] for p in pairs]
        pre = groups[PRELIM]
        require(sum(pre["health_flags"].values()) == report["total_flags"]
                and abs(pre["mean_per_drawing"]["target_coverage_pct"] / 100
                        - report["mean_target_labeled_ratio"]) < 0.0000011, f"Check health totals for {v}")
        checks[v] = {"verified_prelim_drawings": len(health), "sample_drawings": len(levels[SAMPLE]),
                     "health_total_flags": report["total_flags"],
                     "health_mean_target_labeled_ratio": report["mean_target_labeled_ratio"]}
        versions[v] = {"groups": groups, "contrasts": contrasts(levels)}
        if index:
            transitions[STEPS[index - 1]] = {"groups": changes, "contrasts": contrasts(deltas)}
        previous, masks = current, new_masks
    return versions, transitions, drawings, checks


def score_decomposition(score):
    anchors = score["anchors"]
    steps = score["step_conversions"]
    out = {"anchor_table": anchors, "step_table": steps}
    for row in steps:
        left, right = [x.strip() for x in row["transition"].split("->")]
        a = next(x for x in anchors if x["version"] == left)
        b = next(x for x in anchors if x["version"] == right)
        # Official is the five-architecture average.  Prelim weighted strict
        # is the archived unsupervised proxy.  Their difference is a mechanism
        # gap, while the proxy-to-live difference is the remaining domain gap.
        strict = row["strict_delta"]
        live = row["live_delta"]
        official = row["official_delta"]
        strict_prelim = row["weighted_strict_delta_82_18"]
        weighted_official = row.get("weighted_official_delta_82_18")
        out[row["transition"]] = {
            "live_delta": live, "strict_delta": strict, "official_delta": official,
            "weighted_strict_prelim_proxy_delta": strict_prelim,
            "weighted_official_proxy_delta": weighted_official,
            "strict_minus_official_mechanism_gap": strict - official,
            "prelim_proxy_minus_official_strict_domain_gap": strict_prelim - strict,
            "weighted_strict_prelim_minus_live_residual": strict_prelim - live,
            "weighted_official_minus_live_residual": (weighted_official - live
                                                       if weighted_official is not None else None),
            "strict_live_conversion_pct": 100 * live / strict if strict else None,
            "evidence_note": "The residual is not a causal estimate. It is the discrepancy left by four anchors and the stated weighting."
        }
    w92 = next(x for x in steps if x["transition"] == "W9.1 -> W9.2")
    out["W9.1 -> W9.2"]["attribution_summary"] = {
        "strict_jump": w92["strict_delta"], "official_jump": w92["official_delta"],
        "live_jump": w92["live_delta"],
        "strict_jump_explained_by_official_scale_pct": 100 * w92["official_delta"] / w92["strict_delta"],
        "strict_minus_official_mechanism_gap": w92["strict_delta"] - w92["official_delta"],
        "prelim_weighted_strict_jump": w92["weighted_strict_delta_82_18"],
        "prelim_weighted_official_jump": w92["weighted_official_delta_82_18"],
        "prelim_strict_minus_official_strict_domain_gap": w92["weighted_strict_delta_82_18"] - w92["strict_delta"],
        "prelim_weighted_official_minus_live": w92["weighted_official_delta_82_18"] - w92["live_delta"],
        "interpretation": [
            "The official 10-image anchor moves +1.069, close to live +1.22, while strict moves +9.344.",
            "The archived prelim weighted-strict proxy moves +11.9283 versus +9.344 on official_sample. The +2.5843 excess is domain/proxy evidence, while the +8.275 strict-minus-official gap is the local ruler-mechanism evidence.",
            "The archived weighted-official proxy moves +1.4549, only +0.2349 from live. This is the closer scale for the platform conversion and separates the large strict-space mismatch from the online score.",
            "The strict and official series share direction across all 10 official images, but the magnitudes differ. Four anchors cannot identify a unique causal split."
        ]
    }
    return out


def experiment_design():
    return [
        {
            "id": "E5",
            "name": "Same geometry, toggle semantic labels",
            "single_controlled_variable": "Keep every W9.2 SVG line/path/circle/text coordinate and count fixed. Change only data-semantic-name labels on a predeclared stratified subset of 6 risk and 6 non-risk prelim-like files, swapping labels to None while retaining the same geometry.",
            "submission_pair": "Submit this diagnostic package once, with W9.2 backup untouched.",
            "signatures": {
                "strict_label_sensitive": "strict changes materially, live follows the direction more than geometry-only proxy",
                "geometry_or_render_sensitive": "strict and live stay near W9.2 while local label coverage changes",
                "platform_unknown": "local strict changes but live is flat or reverses"
            },
            "orthogonality": "Geometry, stroke width, text, and file count are identical. Only semantic coverage is perturbed.",
            "safety": "Work on a copied submission directory and validate zip hashes. Never overwrite tianchi_532537_w9_2_submission.zip or W9.1."
        },
        {
            "id": "E6",
            "name": "Merge collinear fragments at fixed centerline",
            "single_controlled_variable": "Keep rendered centerlines, semantic labels, arcs, circles, and text fixed. Replace only adjacent same-label collinear line fragments by their maximal merged line, with a deterministic 1-pixel centerline tolerance and no endpoint movement.",
            "submission_pair": "Submit this diagnostic package once after E5, again preserving the W9.2 and W9.1 archives.",
            "signatures": {
                "strict_fragmentation_sensitive": "strict rises or falls substantially while official/semantic proxies are unchanged. A live movement in the same direction estimates the platform split penalty.",
                "strict_only_artifact": "strict moves but live is flat, showing local 1-to-1 ruler inflation",
                "render_sensitive": "live moves with render F1 or stroke changes despite fixed centerline, exposing a rasterization term"
            },
            "orthogonality": "E5 perturbs labels only. E6 perturbs segmentation only. Their effects can be compared as a 2-by-2 mechanism check.",
            "safety": "Apply only to copied SVGs, reject merges crossing labels or arcs, run XML/health checks, and retain the current W9.2 zip as rollback."
        }
    ]


def main():
    versions, transitions, drawings, checks = analyze_archives()
    score = load_json(SCORE_FILE)
    result = {
        "schema_version": "al3_domain_shift_v1",
        "generated_by": "scripts/analyze_prelim_domain_shift.py",
        "inputs": {
            "archives": ARCHIVES, "risk_ids": HIGH_RISK, "sample_split": {"architectural": "001-005", "structural": "006-010"},
            "health_reports": [x[2] for x in ARCHIVES.values()], "score_report": SCORE_FILE,
            "scope": "Unsupervised SVG/health statistics only. No official_prelim_test files are read."
        },
        "definitions": {
            "line": "SVG line element and its Euclidean pixel length",
            "arc": "single circular SVG path. Arc length uses the represented radius and records W7C radius expansion",
            "circle": "circumference 2*pi*r",
            "semantic_coverage": "100 * (all geometry - None - annotation) / all geometry",
            "none_pct": "100 * None geometry / all geometry",
            "total_prediction_length": "line length + circular arc length + circle circumference",
            "centerline_f1_1px": "bidirectional integer-pixel centerline proximity F1. This is a prediction-to-prediction agreement, not ground-truth accuracy",
            "cliffs_delta": "unpaired distribution effect size for domain contrasts",
        },
        "checks": checks, "versions": versions, "transitions": transitions,
        "drawing_records": drawings, "score_alignment": score_decomposition(score),
        "diagnostic_submission_experiments": experiment_design(),
        "limitations": [
            "No submitted ground truth or official_prelim_test image content was read. SVG labels are descriptive prediction fields.",
            "Platform attribution is residual evidence from four anchors, not causal identification. The W9.2 score report itself marks its prediction interval as extrapolated and unreliable.",
            "The strict ruler implementation is not reproduced here. Its reported deltas are consumed only from the supplied alignment report.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: dict(x)), encoding="utf-8")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(json.dumps({"versions": list(versions), "transitions": list(transitions), "checks": checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()

