"""Read-only audit on official_sample. By default reconstruct in memory, rules only.

Use --predictions <directory of sample SVGs> to replay a previous run.
At most one reference line owns each ~2 px piece. Parallelism excludes mere
crossings. Subtypes are geometric hypotheses on reference annotations only.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from png2svg import evaluator as ev

SAMPLE = ROOT / "data" / "official_sample"


def segments(lines):
    ends = np.array([(s.x1, s.y1, s.x2, s.y2) for s in lines], float).reshape(-1, 2, 2)
    vec = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(vec, axis=1)
    unit = vec / np.maximum(length[:, None], 1e-10)
    return ends, length, unit


def midpoints(ends, length, unit):
    count = np.maximum(1, np.ceil(length / 2).astype(int))
    index = np.repeat(np.arange(len(count)), count)
    weights = (length / count)[index]
    dist = weights * (np.arange(len(index)) + .5 - (count.cumsum() - count)[index])
    return ends[index, 0] + dist[:, None] * unit[index], index, weights


def overlap(pred, ref):
    """Return predicted line index, reference index (-1 for none) and length in px."""
    pe, pl, pu = segments(pred)
    re, rl, ru = segments(ref)
    pp, pi, weights = midpoints(pe, pl, pu)
    rp, ri, _ = midpoints(re, rl, ru)
    best = np.full(len(pp), -1, int)
    if not len(rp) or not len(pp):
        return pi, best, weights
    # The last reference midpoint can be up to one pixel from the end.
    tol = ev.GEOM_TOLERANCE_PX
    pairs = cKDTree(pp).sparse_distance_matrix(cKDTree(rp), tol + 1, output_type="coo_matrix")
    rows, cols = pairs.row, ri[pairs.col]
    dot = np.abs((pu[pi[rows]] * ru[cols]).sum(axis=1))
    v = pp[rows] - re[cols, 0]
    t = np.clip((v * ru[cols]).sum(axis=1), 0, rl[cols])
    distance = np.linalg.norm(v - t[:, None] * ru[cols], axis=1)
    keep = (distance <= tol) & (dot >= math.cos(math.radians(15)))
    rows, cols = rows[keep], cols[keep]
    order = np.lexsort((cols, -dot[keep], distance[keep], rows))
    first = order[np.unique(rows[order], return_index=True)[1]]
    best[rows[first]] = cols[first]
    return pi, best, weights


def annotation_kinds(ref, width, height):
    """Split CAD annotation geometry by nearby text, terminal marks and incidence."""
    ends, length, unit = segments(ref.lines)
    mid = ends.mean(axis=1)
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    annot = np.array([l.semantic == "annotation" for l in ref.lines], bool)
    glyphs = [g for word in ref.texts for g in word]
    cap = float(np.median([g.height for g in glyphs])) if glyphs else 14.
    kinds = {}
    digits = np.array([(g.x, g.y, g.height, g.angle) for g in glyphs if g.char.isdigit()]).reshape(-1, 4)
    angles = np.radians(digits[:, 3])
    glyph_dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    ticks, witnesses = set(), set()
    circles = [c for c in ref.circles if c.semantic == "annotation"]
    for i in np.flatnonzero(annot & (length > .85 * cap)):
        u, n = unit[i], normal[i]
        d = ends - mid[i]
        across = d @ n
        along = d @ u
        half = length[i] / 2
        dot = abs(unit @ u)
        marks = annot & (length < 1.2 * cap) & (dot > .45) & (dot < .89)
        marks &= (abs(across.mean(axis=1)) < 2.5) & (abs(along.mean(axis=1)) < half + 3)
        corners = annot & (dot < .1) & (abs(along[:, 0]) < half + 3)
        corners &= (across.min(axis=1) <= 3) & (across.max(axis=1) >= -3)
        text = digits[:, :2] - mid[i]
        parallel = abs(glyph_dirs @ u) > .97
        numeric = (parallel & (abs(text @ n) <= 1.3 * digits[:, 2]) & (abs(text @ u) <= half + 2)).sum()
        # Some exporters leave a deliberate gap between a dimension and
        # the witness, with a short overhang beyond the intersection.
        axial = along.mean(axis=1)
        overhang = np.maximum(across.min(axis=1), -across.max(axis=1))
        posts = (annot & (dot < .1) & (length >= 1.5 * cap)
                 & (abs(abs(axial) - half) < .65 * cap) & (abs(overhang) < cap))
        paired = (posts & (axial < 0)).any() and (posts & (axial > 0)).any()
        if (paired and (overhang[posts] < -.15 * cap).any()
                or (marks.sum() >= 2 or numeric >= 2) and (corners.sum() >= 2 or numeric >= 2 and marks.any())):
            witnesses.update(np.flatnonzero(posts))
            kinds[i] = "dimension"
            ticks.update(np.flatnonzero(marks))
            witnesses.update(np.flatnonzero(corners & (np.min(abs(across), axis=1) < cap)))
        elif length[i] > .45 * max(width, height) and min(
            mid[i, 0], mid[i, 1], width - mid[i, 0], height - mid[i, 1]
        ) < 2 * cap:
            kinds[i] = "frame"
        elif any(abs(math.dist(p, (c.cx, c.cy)) - c.r) <= 3 for c in circles for p in ends[i]):
            kinds[i] = "circle-leader"
    for i in np.flatnonzero(annot):
        if i in kinds:
            continue
        if i in ticks:
            kinds[i] = "tick"
        elif i in witnesses:
            kinds[i] = "extension"
        elif max(abs(unit[i])) < .96:
            nearby = annot & (np.linalg.norm(mid - mid[i], axis=1) < 3 * cap)
            if (nearby & (abs(unit @ unit[i]) > .995)).sum() >= 5:
                kinds[i] = "hatch?"
            elif (nearby & (abs(unit @ unit[i]) < .25) & (abs(length - length[i]) < 2)).any():
                kinds[i] = "chevron/elevation?"
            else:
                kinds[i] = "oblique-leader?"
        else:
            kinds[i] = "short-other" if length[i] < cap else "rail-other"
    return kinds


def annotation_circles(pred, ref):
    """Count strict one-to-one circle matches, including closed groups of arcs."""
    from scipy.optimize import linear_sum_assignment

    def circles(doc, ignore_semantic):
        return [e for e in ev._strict_round_entities(doc, ignore_arc_semantic=ignore_semantic)
                if e.kind == "circle" and (ignore_semantic or e.semantic == "annotation")]

    targets = circles(ref, False)

    def matches(ignore_semantic):
        candidates = circles(pred, ignore_semantic)
        valid = np.zeros((len(candidates), len(targets)), dtype=bool)
        for i, candidate in enumerate(candidates):
            for j, target in enumerate(targets):
                valid[i, j] = ev._strict_pair_compatible(candidate, target, check_semantic=False)
        return int(valid[linear_sum_assignment(~valid)].sum())

    return matches(False), matches(True), len(targets)


def annotation_f1(pred, ref):
    # Annotation is outside TARGET_SEMANTIC_SET. Apply the same strict entity
    # matching independently, without modifying the official macro denominator.
    p, r = ([e for e in ev._strict_entities(doc, loose=False)[0] if e.semantic == "annotation"]
            for doc in (pred, ref))
    return ev._strict_match_f1(p, r)


def breakdown(pred, ref, width, height):
    missing = [l for l in pred.lines if l.semantic is None]
    pi, ri, weights = overlap(missing, ref.lines)
    kinds = annotation_kinds(ref, width, height)
    labels = [l.semantic or "unlabelled-ref" for l in ref.lines] + ["unmatched"]
    px, votes, sub = Counter(), Counter(), Counter()
    for j, size in enumerate(np.bincount(ri + 1, weights)):
        if size:
            px[labels[j - 1]] += size
            if j - 1 in kinds:
                sub[kinds[j - 1]] += size
    # Count each line once by its largest share, including unmatched parts.
    for part in np.split(ri, np.flatnonzero(np.diff(pi)) + 1):
        if len(part):
            votes[Counter(labels[j] for j in part).most_common(1)[0][0]] += 1
    return px, votes, sub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Replay cached official_sample SVGs")
    parser.add_argument("--strict", action="store_true", help="Also report annotation / macro / text F1")
    args = parser.parse_args()
    if args.predictions is None:
        from png2svg.pipeline import PNG2SVGPipeline
        pipeline = PNG2SVGPipeline(enable_primitive_ml=False)
    from PIL import Image

    total, total_px, counts, lengths, subtypes, scores = 0, 0., Counter(), Counter(), Counter(), []
    ref_total = 0.
    circle_counts = np.zeros(3, dtype=int)
    raw_circles = np.zeros(2, dtype=int)
    text_counts = np.zeros(3, dtype=int)
    paths = sorted(SAMPLE.glob("*/reference.svg"))
    if not paths:
        parser.error("No official_sample reference SVGs found")
    for path in paths:
        case = path.parent
        image = case / "input" / "drawing.png"
        with Image.open(image) as im:
            width, height = im.size
        start = time.perf_counter()
        svg = (args.predictions / (case.name + ".svg") if args.predictions is not None else
               pipeline.reconstruct_image(image, case / "instruction.md", case.name).svg_text)
        if args.predictions is None:
            print(f"{case.name} reconstruction {time.perf_counter()-start:.3f} s", flush=True)
        pred, ref = ev._parse_svg(svg), ev._parse_svg(path)
        px, votes, sub = breakdown(pred, ref, width, height)
        if not math.isclose(px.total(), segments([l for l in pred.lines if l.semantic is None])[1].sum(),
                            abs_tol=1e-6):
            raise RuntimeError(f"None length accounting failed for {case.name}")
        total += len(pred.lines)
        total_px += segments(pred.lines)[1].sum()
        ref_total += segments([l for l in ref.lines if l.semantic == "annotation"])[1].sum()
        counts.update(votes)
        lengths.update(px)
        subtypes.update(sub)
        print(case.name, f"None {votes.total()}/{len(pred.lines)}", "px",
              {k: round(v) for k, v in px.most_common(6)}, "annotation",
              {k: round(v) for k, v in sub.most_common(4)}, flush=True)
        if args.strict:
            report = ev.evaluate_svg_pair_strict(svg, path, width, height, problem_id=case.name)
            circles = annotation_circles(pred, ref)
            circle_counts += circles
            raw_circles += [sum(c.semantic == "annotation" for c in doc.circles) for doc in (pred, ref)]
            n_pred, n_ref = (sum(map(len, doc.texts)) for doc in (pred, ref))
            matched = round(report.text_f1 * (n_pred + n_ref) / 2)
            text_counts += (matched, n_pred, n_ref)
            print("  circles labelled/geometric/ref", *circles, "glyphs matched/pred/ref",
                  matched, n_pred, n_ref)
            print("  strict", {k: v for k, v in report.per_class_f1.items()
                                if k in ("wall", "concrete_beam", "steel_beam", "opening", "glass", "grid")})
            scores.append(np.array([annotation_f1(pred, ref), report.semantic_macro_f1, report.text_f1]))
            print("  F1 annotation, macro, text", scores[-1].round(6), flush=True)
    if not total or not total_px:
        parser.error("No non-degenerate predicted lines")
    print(f"None {counts.total()}/{total} ({counts.total()/total:.2%}), "
          f"{lengths.total():.0f}/{total_px:.0f} px ({lengths.total()/total_px:.2%})")
    for name, size in lengths.most_common():
        print(f"{name:24s} {size:9.0f} px  {counts[name]:6d} lines")
    print(f"reference annotation lines (all) {ref_total:.0f} px")
    print("annotation estimates (px)", {k: round(v) for k, v in subtypes.most_common()})
    if scores:
        print("raw annotation circle counts pred/ref", *raw_circles)
        print("strict annotation circles labelled/geometric/ref", *circle_counts)
        print("text glyphs matched/pred/ref", *text_counts)
        print("mean F1 annotation, macro, text", np.mean(scores, axis=0).round(6))


if __name__ == "__main__":
    main()
