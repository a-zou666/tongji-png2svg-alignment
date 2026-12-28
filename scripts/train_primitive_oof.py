"""Train drawing-level OOF forests on rule-stage geometry.

Example (from the repository root, in the training environment):
    python scripts/train_primitive_oof.py --pred-dir deliverables/official_sample_before

Omit --pred-dir to run the deterministic rule pipeline. The pipeline environment
needs the repository dependencies. The fit process needs only NumPy and sklearn.
The two processes exchange non-pickled NumPy arrays, never SVGs or Python models.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from png2svg.contracts import (
    TARGET_SEMANTIC_SET,
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.primitive_ml import (
    DEFAULT_MODEL,
    _Forest,
    _calibrate,
    extract_primitive_features,
    refine_unassigned_primitives,
)

BACKGROUND = "__background__"
FIT_PARAMS = {"n_estimators": 40, "max_depth": 14, "min_samples_leaf": 5, "random_state": 42, "n_jobs": 4}


def _pack(classifier, training_ids, support):
    """Pack contiguous preorder trees. Preserve sklearn's <= decision on float32 inputs."""
    classes = classifier.classes_
    counts = np.array([support[c] for c in classes], dtype=np.int32)
    supported = [c for c in classes if support[c] >= 3 and c in TARGET_SEMANTIC_SET]
    trees = [est.tree_ for est in classifier.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]], dtype=np.int32)

    def children(attribute):
        packed = []
        for root, tree in zip(roots, trees):
            child = getattr(tree, attribute)
            packed.append(np.where(child < 0, -1, child + root))
        return np.concatenate(packed).astype(np.int32)

    left = children("children_left")
    leaf = left == -1
    values = np.concatenate([tree.value[:, 0, :] for tree in trees])
    # Different sklearn versions store either counts or proportions.
    values[~leaf] = 0
    values[leaf] /= values[leaf].sum(axis=1, keepdims=True)
    raw = np.concatenate([tree.threshold for tree in trees])
    threshold = raw.astype(np.float32)
    rounded_up = threshold > raw
    threshold[rounded_up] = np.nextafter(threshold[rounded_up], np.float32(-np.inf))
    return {
        "roots": roots,
        "feature": np.concatenate([tree.feature for tree in trees]).astype(np.int16),
        "threshold": threshold,
        "left": left,
        "right": children("children_right"),
        "value": values.astype(np.float32),
        "classes": classes,
        "training_ids": np.asarray(training_ids, dtype=str),
        "class_drawing_counts": counts,
        "supported_classes": np.asarray(supported, dtype=str),
        # The training caller replaces this with a leak-free inner OOF floor.
        "min_prob_per_class": np.full(len(classes), .50, dtype=np.float32),
    }


_TEMPERATURES = (1., .5, .625, .75, .875, 1.25, 1.5, 2., 3., 5.)


def _inner_losses(clf, x, y):
    """One drawing's log loss on matched, initially unassigned primitives."""
    return _probability_losses(clf.predict_proba(x), clf.classes_, y)


def _probability_losses(probabilities, classes, y):
    """Temperature losses for an already-computed inner prediction block."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    classes = np.asarray(classes)
    y = np.asarray(y)
    if (probabilities.ndim != 2 or probabilities.shape[1] != len(classes)
            or probabilities.shape[0] != len(y)):
        raise ValueError("Invalid probability loss inputs")
    if (not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)):
        raise ValueError("Invalid inner probabilities")
    correct = classes[None, :] == y[:, None]
    # An unseen class has zero mass at every temperature. Cap its log loss
    # identically across candidates. Never remove the background competitor.
    losses = []
    for t in _TEMPERATURES:
        true_prob = (_calibrate(probabilities, t) * correct).sum(axis=1)
        losses.append(-np.log(np.maximum(true_prob, 1e-12)).mean())
    return np.asarray(losses)


def _expand_probabilities(probabilities, source_classes, target_classes):
    """Map a classifier's class columns into the final model vocabulary."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    source_classes = np.asarray(source_classes)
    target_classes = np.asarray(target_classes)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(source_classes):
        raise ValueError("Invalid inner probability matrix")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite inner probabilities")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Inner probabilities outside [0, 1]")
    expanded = np.zeros((len(probabilities), len(target_classes)), dtype=np.float64)
    target_index = {str(name): k for k, name in enumerate(target_classes)}
    for source, name in enumerate(source_classes):
        target = target_index.get(str(name))
        if target is not None:
            expanded[:, target] = probabilities[:, source]
    if not np.isfinite(expanded).all():
        raise ValueError("Non-finite inner probabilities")
    return expanded


_CALIBRATION_POLICIES = ("max_false", "q95_false", "f1_precision")
_CALIBRATION_PRECISION_FLOOR = .90


def _inner_lodo_masks(groups, ids):
    """Yield strict two-drawing fit/validation masks for nested OOF."""
    groups = np.asarray(groups)
    ids = list(ids)
    for first, second in combinations(ids, 2):
        train = (groups != first) & (groups != second)
        yield first, second, train, (groups == first), (groups == second)


def _strict_floor(value, default):
    """Store a float32 floor strictly above an observed false winner."""
    candidate = np.nextafter(np.float32(value), np.float32(np.inf))
    return np.float32(min(1., max(float(default), float(candidate))))


def _calibrate_min_probabilities(probabilities, labels, classes, default=.50,
                                 policy="q95_false", precision_floor=.90):
    """Calibrate class floors from winner-only, inner-OOF predictions.

    ``max_false`` is the historical strict maximum. ``q95_false`` ignores the
    upper five percent of false winners, avoiding a single boundary artifact
    freezing a class. ``f1_precision`` chooses each class floor from observed
    scores while requiring precision >= ``precision_floor``. The optional
    ``auto`` policy is selected by :func:`_select_calibration` using only the
    supplied inner-OOF rows.
    """
    classes = np.asarray(classes)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=str)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Invalid calibration probability matrix")
    if len(probabilities) != len(labels):
        raise ValueError("Calibration labels do not match probabilities")
    if not 0 <= default <= 1 or not np.isfinite(default):
        raise ValueError("Invalid calibration default")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite calibration probabilities")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Calibration probabilities outside [0, 1]")
    if policy not in (*_CALIBRATION_POLICIES, "auto"):
        raise ValueError(f"Unknown calibration policy {policy!r}")
    if not 0 < precision_floor <= 1 or not np.isfinite(precision_floor):
        raise ValueError("Invalid calibration precision floor")
    floors = np.full(len(classes), default, dtype=np.float32)
    if not len(probabilities):
        return floors
    winners = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(probabilities)), winners]
    for k, name in enumerate(classes):
        winner = winners == k
        incorrect = winner & (labels != str(name))
        if policy == "f1_precision":
            selected = winner
            if not selected.any():
                continue
            observed = np.unique(scores[selected])
            candidates = np.unique(np.r_[default, observed])
            best = None
            total_true = max(1, int(np.count_nonzero(labels == str(name))))
            for threshold in candidates:
                accepted = selected & (scores >= threshold)
                count = int(accepted.sum())
                if not count:
                    continue
                true_positive = int(np.count_nonzero(accepted & (labels == str(name))))
                precision = true_positive / count
                if precision + 1e-12 < precision_floor:
                    continue
                recall = true_positive / total_true
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
                candidate = (f1, precision, float(threshold))
                if best is None or candidate > best:
                    best = candidate
            if best is not None:
                floors[k] = np.float32(min(1., max(float(default), best[2])))
            continue
        if not incorrect.any():
            continue
        false_scores = scores[incorrect]
        if policy == "max_false":
            boundary = float(false_scores.max())
        else:
            boundary = float(np.quantile(false_scores, .95))
        floors[k] = _strict_floor(boundary, default)
    if not np.isfinite(floors).all():
        raise ValueError("Non-finite calibrated probability floors")
    return floors


def _macro_f1_for_calibration(probabilities, labels, classes, floors, threshold):
    """Score accepted winner predictions without using any outer rows."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=str)
    classes = np.asarray(classes)
    if not len(labels):
        return 0.
    winners = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(probabilities)), winners]
    accepted = (scores >= threshold) & (scores >= floors[winners])
    predicted = np.full(len(labels), BACKGROUND, dtype=object)
    predicted[accepted] = classes[winners[accepted]].astype(str)
    names = sorted(set(labels.tolist()) | set(classes.astype(str).tolist()) | {BACKGROUND})
    values = []
    for name in names:
        tp = np.count_nonzero((predicted == name) & (labels == name))
        fp = np.count_nonzero((predicted == name) & (labels != name))
        fn = np.count_nonzero((predicted != name) & (labels == name))
        denom = 2 * tp + fp + fn
        values.append(2 * tp / denom if denom else 0.)
    return float(np.mean(values)) if values else 0.


def _select_calibration(probabilities, labels, classes, threshold=.72):
    """Choose a floor policy using inner-OOF Macro-F1 only."""
    results = {}
    for policy in _CALIBRATION_POLICIES:
        floors = _calibrate_min_probabilities(probabilities, labels, classes,
                                               policy=policy)
        results[policy] = (floors, _macro_f1_for_calibration(
            probabilities, labels, classes, floors, threshold
        ))
    # q95_false is the deterministic high-precision tie preference. It remains
    # the default on empty/tied inner OOF data while still allowing Macro-F1 to
    # select a better policy when evidence supports one.
    priority = {"q95_false": 2, "f1_precision": 1, "max_false": 0}
    chosen = max(_CALIBRATION_POLICIES,
                 key=lambda name: (results[name][1], priority[name]))
    floors, score = results[chosen]
    return floors, chosen, score


def _fit(dataset):
    from sklearn.ensemble import ExtraTreesClassifier

    ids = dataset["ids"].tolist()
    groups, x, y = dataset["groups"], dataset["features"], dataset["labels"]
    pending = dataset["pending"]
    # For each pair, a model fitted without either drawing can score B for
    # A's inner validation, and vice versa. Only losses for B enter A's fold.
    losses = {pid: np.zeros(len(_TEMPERATURES)) for pid in [*ids, None]}
    # Each row is (probabilities, classifier classes, labels). Rows stored under
    # an outer ID are predictions for that fold's nine training drawings only.
    oof = {pid: [] for pid in [*ids, None]}
    for first, second, train, first_valid, second_valid in _inner_lodo_masks(groups, ids):
        if not train.any():
            continue
        inner = ExtraTreesClassifier(**FIT_PARAMS).fit(x[train], y[train])
        for outer, validation in ((first, second), (second, first)):
            valid = (second_valid if validation == second else first_valid) & pending
            if valid.any():
                probabilities = inner.predict_proba(x[valid])
                losses[outer] += _probability_losses(probabilities, inner.classes_, y[valid])
                # Record the validation drawing explicitly. For a fixed outer
                # H these rows are the nine non-H drawings only.
                oof[outer].append((probabilities, inner.classes_.copy(),
                                   np.asarray(y[valid], dtype=str).copy(), validation))

    bundle = {"feature_names": dataset["feature_names"]}
    for exclude in [*ids, None]:
        prefix = "full" if exclude is None else f"fold_{exclude}"
        training_ids = [pid for pid in ids if pid != exclude]
        use = np.isin(groups, training_ids)
        if not use.any():
            raise ValueError(f"No usable observations for {prefix}")
        # A class counts once per independent training drawing, irrespective
        # of how many fragments were extracted or how often a rule fired.
        support = Counter()
        for pid in training_ids:
            support.update(set(y[groups == pid]))
        train_x, train_y = x[use], np.asarray(y[use].tolist(), dtype=str)
        clf = ExtraTreesClassifier(**FIT_PARAMS).fit(train_x, train_y)
        packed = _pack(clf, training_ids, support)
        temperature = _TEMPERATURES[losses[exclude].argmin()]
        rows = oof[exclude]
        calibration_policy = "q95_false"
        calibration_score = 0.
        accepted_count = rejected_count = 0
        calibration_group_ids = np.empty(0, dtype=str)
        if rows:
            if exclude is not None and any(str(group) == str(exclude) for *_, group in rows):
                raise AssertionError(f"Outer drawing {exclude} leaked into inner OOF calibration")
            calibration_x = np.concatenate([
                _expand_probabilities(probabilities, source_classes, clf.classes_)
                for probabilities, source_classes, _, _ in rows
            ])
            calibration_y = np.concatenate([labels for _, _, labels, _ in rows])
            # Keeping the source group vector in the bundle makes the leak
            # boundary inspectable without serializing Python objects.
            calibration_group_ids = np.concatenate([
                np.asarray([str(group)] * len(probabilities), dtype=str)
                for probabilities, _, _, group in rows
            ])
            calibration_x = _calibrate(calibration_x, temperature)
            floors, calibration_policy, calibration_score = _select_calibration(
                calibration_x, calibration_y, clf.classes_, .72
            )
            packed["min_prob_per_class"] = floors
            winners = calibration_x.argmax(axis=1)
            scores = calibration_x[np.arange(len(calibration_x)), winners]
            accepted_count = int(np.count_nonzero(
                (scores >= .72) & (scores >= floors[winners])
            ))
            rejected_count = int(len(calibration_x) - accepted_count)
        packed["calibration_policy"] = np.asarray(calibration_policy)
        packed["calibration_macro_f1"] = np.asarray(calibration_score, dtype=np.float32)
        packed["calibration_prob_threshold"] = np.asarray(.72, dtype=np.float32)
        packed["calibration_accepted_count"] = np.asarray(accepted_count, dtype=np.int32)
        packed["calibration_rejected_count"] = np.asarray(rejected_count, dtype=np.int32)
        packed["calibration_group_ids"] = calibration_group_ids
        model_arrays = {key: value for key, value in packed.items()
                        if not key.startswith("calibration_")}
        model = _Forest(**model_arrays)
        model._validate(x.shape[1])
        check = train_x[::max(1, len(train_x) // 512)]
        np.testing.assert_allclose(model.predict_proba(check), clf.predict_proba(check),
                                   atol=1e-7, rtol=1e-6)
        if exclude is not None:
            valid = (groups == exclude) & pending
            if valid.any():
                probabilities = clf.predict_proba(x[valid])
                losses[None] += _probability_losses(probabilities, clf.classes_, y[valid])
                oof[None].append((probabilities, clf.classes_.copy(),
                                  np.asarray(y[valid], dtype=str).copy(), exclude))
        # One vote per inner drawing. No evidence or tied losses prefer T=1.
        packed["temperature"] = np.asarray(temperature)
        bundle.update({f"{prefix}_{key}": value for key, value in packed.items()})
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **bundle)
    model_bytes = buffer.getvalue()
    if len(model_bytes) >= 15_000_000:
        raise ValueError(f"Model exceeds the 15 MB budget ({len(model_bytes)} bytes)")
    return model_bytes


def _train(dataset, fit_python):
    if fit_python is None:
        return _fit(dataset)
    data = io.BytesIO()
    np.savez(data, **dataset)
    fit = subprocess.run([fit_python, "-B", __file__, "--fit-worker"],
                         input=data.getvalue(), stdout=subprocess.PIPE, check=True)
    return fit.stdout


def _check_path(path):
    parts = {p.casefold() for p in path.resolve().parts}
    if parts & {"official_prelim_test", "floorplancad_blind_10", "prelim_20", "preliminary_20"}:
        raise ValueError("Held-out test/blind datasets are excluded from training")


def _problems(dataset_dir):
    _check_path(dataset_dir)
    problems = sorted(p for p in dataset_dir.iterdir() if (p / "reference.svg").is_file())
    for p in problems:
        _check_path(p / "reference.svg")
    if len(problems) < 2:
        raise ValueError("LODO needs at least two drawing directories with reference.svg")
    return problems


def _candidates(problem, pred_dir):
    """Only rule output supplies geometry, texts, scale, labels and canvas dimensions."""
    from png2svg import evaluator
    from png2svg.drawing_frame import estimate_drawing_frames
    from png2svg.validator import parse_svg_root

    if pred_dir is None:
        from png2svg.pipeline import PNG2SVGPipeline

        result = PNG2SVGPipeline(enable_primitive_ml=False).reconstruct_problem(problem)
        parsed = evaluator._parse_svg(result.svg_text)
        lines, arcs, circles, texts = result.lines, result.arcs, result.circles, result.texts
        width, height = result.context.width, result.context.height
    else:
        pred = pred_dir / f"{problem.name}.svg"
        _check_path(pred)
        if pred.samefile(problem / "reference.svg"):
            raise ValueError("A reference cannot be used as rule-stage input")
        root = parse_svg_root(pred)
        width, height = (int(float(root.get(k).removesuffix("px"))) for k in ("width", "height"))
        parsed = evaluator._parse_root(root)
        lines = [LinePrimitive(**vars(p)) for p in parsed.lines]
        arcs = [ArcPrimitive(p.x1, p.y1, p.r, p.r, p.large_arc, p.sweep, p.x2, p.y2,
                             semantic=p.semantic, stroke_width=p.stroke_width) for p in parsed.arcs]
        circles = [CirclePrimitive(**vars(p)) for p in parsed.circles]
        texts = [TextPrimitive(run[0].x, run[0].y, "".join(g.char for g in run), run[0].height)
                 for run in parsed.texts if run]
    if (len(lines), len(arcs), len(circles)) != (len(parsed.lines), len(parsed.arcs), len(parsed.circles)):
        raise ValueError(f"Candidate geometry changed during SVG serialization for {problem.name}")
    frameset = estimate_drawing_frames(lines, arcs, circles, width=width, height=height)
    return (lines, arcs, circles, texts, frameset), parsed, width, height


def _samples(parsed):
    """Per-primitive point blocks in feature row order, using evaluator sampling."""
    from png2svg import evaluator as ev

    points = [ev.sample_line_points(p.x1, p.y1, p.x2, p.y2) for p in parsed.lines]
    points.extend(ev.sample_arc_points(p.x1, p.y1, p.r, p.large_arc, p.sweep, p.x2, p.y2)
                  for p in parsed.arcs)
    points.extend(ev.sample_circle_points(p.cx, p.cy, p.r) for p in parsed.circles)
    return points


def _objects(parsed):
    return [*parsed.lines, *parsed.arcs, *parsed.circles]


def _by_class(parsed, points):
    chunks = {}
    for primitive, pts in zip(_objects(parsed), points, strict=True):
        if primitive.semantic in TARGET_SEMANTIC_SET:
            chunks.setdefault(primitive.semantic, []).append(pts)
    return {label: np.vstack(blocks) for label, blocks in chunks.items()}


def _matches(tree, points):
    # cKDTree's upper bound is exclusive. Include exact 4 px boundary hits.
    distances, _ = tree.query(points, distance_upper_bound=np.nextafter(4., np.inf))
    return distances <= 4.


def _targets(points, ref_clouds):
    """W1-17 transfer: test every reference class, ignoring ambiguous junctions."""
    from scipy.spatial import cKDTree

    if not points:
        return np.empty(0, dtype=str)
    sizes = np.array([len(p) for p in points])
    starts = sizes.cumsum() - sizes
    flat = np.vstack(points)
    names = sorted(ref_clouds)
    # Two zero columns make the top-two rule well-defined even with no targets.
    coverage = np.zeros((len(points), len(names) + 2))
    for k, name in enumerate(names):
        hits = _matches(cKDTree(ref_clouds[name]), flat)
        coverage[:, k] = np.add.reduceat(hits, starts) / sizes
    first = coverage.argmax(axis=1)
    runner_up, best = np.partition(coverage, -2, axis=1)[:, -2:].T
    confident = (best >= .70) & (best - runner_up >= .20 - 1e-12)
    labels = np.asarray([*names, BACKGROUND, ""])[first]
    labels[~confident] = ""
    labels[best < .15] = BACKGROUND
    return labels


@dataclass
class _Drawing:
    args: tuple
    parsed: object
    width: int
    height: int
    reference: object
    points: list
    ref_clouds: dict
    features: np.ndarray
    labels: np.ndarray


def _prepare(problems, pred_dir):
    from png2svg import evaluator

    drawings = {}
    for problem in problems:
        args, parsed, w, h = _candidates(problem, pred_dir)
        features, info = extract_primitive_features(*args)
        points = _samples(parsed)
        # No reference-derived data crosses back into the above steps.
        reference = evaluator._parse_svg(problem / "reference.svg")
        ref_clouds = _by_class(reference, _samples(reference))
        labels = _targets(points, ref_clouds)
        drawings[problem.name] = _Drawing(args, parsed, w, h, reference, points, ref_clouds,
                                          features, labels)
        print(f"{problem.name} candidates={len(labels)} matched={np.count_nonzero(labels != '')}"
              f" background={np.count_nonzero(labels == BACKGROUND)}", flush=True)
    keep = [d.labels != "" for d in drawings.values()]
    dataset = {
        "feature_names": np.asarray(info["feature_names"]),
        "ids": np.asarray(list(drawings)),
        "groups": np.concatenate([np.repeat(pid, ok.sum()) for pid, ok in zip(drawings, keep)]),
        "features": np.concatenate([d.features[ok] for d, ok in zip(drawings.values(), keep)]),
        "labels": np.concatenate([d.labels[ok] for d, ok in zip(drawings.values(), keep)]),
        "pending": np.concatenate([
            np.asarray([p.semantic is None for p in _objects(d.parsed)], dtype=bool)[ok]
            for d, ok in zip(drawings.values(), keep)
        ]),
    }
    return drawings, dataset


def _sampled_macro(pred, ref):
    """Historical W1-17 point-cloud metric for comparison against the proposal."""
    from scipy.spatial import cKDTree

    scores = []
    for name in sorted(pred.keys() | ref.keys()):
        if name not in pred or name not in ref:
            scores.append(0.)
            continue
        precision = _matches(cKDTree(ref[name]), pred[name]).mean()
        recall = _matches(cKDTree(pred[name]), ref[name]).mean()
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return float(np.mean(scores)) if scores else 1.


def _score(drawing):
    """The semantic part of evaluate_svg_pair, including optional grid annotations."""
    from png2svg import evaluator as ev

    _, pred = ev._geometry(drawing.parsed)
    _, ref = ev._geometry(drawing.reference)
    optional = ev._axis_annotations(drawing.reference, drawing.width, drawing.height)
    scores = {}
    for name in sorted(pred.keys() | ref.keys()):
        score = ev._geometry_f1(pred.get(name, set()), ref.get(name, set()),
                                optional if name == "grid" else None)
        if score is not None:
            scores[name] = float(score)
    macro = float(np.mean(list(scores.values()))) if scores else 1.
    sampled = _sampled_macro(_by_class(drawing.parsed, drawing.points), drawing.ref_clouds)
    return macro, scores, sampled


def _evaluate(drawings, model_path):
    folds = []
    calibration = {}
    with np.load(model_path, allow_pickle=False) as bundle:
        temperatures = {pid: float(bundle[f"fold_{pid}_temperature"]) for pid in drawings}
        for pid in [*drawings, None]:
            prefix = "full" if pid is None else f"fold_{pid}"
            policy_key = f"{prefix}_calibration_policy"
            if policy_key not in bundle:
                continue
            calibration[prefix] = {
                "policy": str(bundle[policy_key].item()),
                "floors": bundle[f"{prefix}_min_prob_per_class"].astype(float).tolist(),
                "prob_threshold": float(bundle[f"{prefix}_calibration_prob_threshold"].item()),
                "accepted_count": int(bundle[f"{prefix}_calibration_accepted_count"].item()),
                "rejected_count": int(bundle[f"{prefix}_calibration_rejected_count"].item()),
                "inner_oof_macro_f1": float(bundle[f"{prefix}_calibration_macro_f1"].item()),
            }
    for pid, drawing in drawings.items():
        begin = time.perf_counter()
        counts = refine_unassigned_primitives(*drawing.args, model_path=model_path, oof_exclude_id=pid)
        elapsed = time.perf_counter() - begin
        before, base_classes, before_sampled = _score(drawing)
        lines, arcs, circles = drawing.args[:3]
        for p, updated in zip(_objects(drawing.parsed), [*lines, *arcs, *circles], strict=True):
            p.semantic = updated.semantic
        after, new_classes, after_sampled = _score(drawing)
        fold = {"excluded_id": pid, "temperature": temperatures[pid],
                    "baseline": before, "refined": after, "gain": after - before,
                    "per_class_before": base_classes, "per_class_after": new_classes,
                    "sampled_baseline": before_sampled, "sampled_refined": after_sampled,
                    "added": counts, "inference_seconds": elapsed}
        folds.append(fold)
        print(f"{pid} macro {before:.6f} -> {after:.6f} ({after-before:+.6f}) "
              f"sampled {before_sampled:.6f} -> {after_sampled:.6f} "
              f"T={temperatures[pid]} added={sum(counts.values())} inference={elapsed:.3f}s", flush=True)
    report = {
        "folds": folds,
        "wins": sum(f["gain"] > 0 for f in folds),
        "model_bytes": model_path.stat().st_size,
        "parameters": FIT_PARAMS,
        "prob_threshold": .72,
        "only_existing_classes": True,
        "calibration": calibration,
        "calibration_floors": {key: value["floors"] for key, value in calibration.items()},
        "calibration_policy": {key: value["policy"] for key, value in calibration.items()},
        "calibration_accepted_count": {
            key: value["accepted_count"] for key, value in calibration.items()
        },
        "calibration_rejected_count": {
            key: value["rejected_count"] for key, value in calibration.items()
        },
    }
    for key in ("baseline", "refined", "gain", "sampled_baseline", "sampled_refined"):
        report[f"mean_{key}"] = float(np.mean([f[key] for f in folds]))
    print(f"LODO {report['wins']}/{len(folds)} wins, mean macro "
          f"{report['mean_baseline']:.6f} -> {report['mean_refined']:.6f} "
          f"({report['mean_gain']:+.6f}), sampled "
          f"{report['mean_sampled_baseline']:.6f} -> {report['mean_sampled_refined']:.6f}, "
          f"{report['model_bytes']} bytes")
    return report


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "official_sample")
    parser.add_argument("--pred-dir", type=Path, help="Frozen rule SVGs named <drawing_id>.svg")
    parser.add_argument("--out-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--fit-python", type=Path, help="Python executable containing sklearn")
    parser.add_argument("--pipeline-python", type=Path, help="Python executable with repository dependencies")
    args = parser.parse_args()
    problems = _problems(args.dataset_dir)
    if args.pred_dir is not None:
        _check_path(args.pred_dir)
    os.environ.update(PNG2SVG_DISABLE_WINRT_OCR="1", PNG2SVG_DISABLE_NEURAL="1",
                      PNG2SVG_DISABLE_PRIMITIVE_ML="1", PYTHONHASHSEED="0")
    # In the split Conda installation the training env lacks lxml. Run this
    # controller under the base interpreter and delegate fitting back here.
    if find_spec("lxml") is None:
        base = args.pipeline_python or Path(sys.prefix).parents[1] / "python.exe"
        if not base.is_file() or base.samefile(sys.executable) or args.fit_python is not None:
            parser.error("Use --pipeline-python pointing to the base Python with lxml")
        subprocess.run([base, "-B", __file__, *sys.argv[1:], "--fit-python", sys.executable], check=True)
        return
    if args.fit_python is None and find_spec("sklearn") is None:
        args.fit_python = Path(sys.prefix) / "envs" / "zm" / "python.exe"
        if not args.fit_python.is_file():
            parser.error("Use --fit-python pointing to Python with sklearn")

    drawings, dataset = _prepare(problems, args.pred_dir)
    start = time.perf_counter()
    model = _train(dataset, args.fit_python)
    if len(model) >= 15_000_000:
        raise ValueError(f"Model exceeds the 15 MB budget ({len(model)} bytes)")
    print(f"Fit, parity checks and compression {time.perf_counter()-start:.2f}s", flush=True)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_bytes(model)
    report = _evaluate(drawings, args.out_model)
    report["source"] = str(args.pred_dir) if args.pred_dir else "deterministic pipeline"
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--fit-worker"]:
        with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as training_data:
            sys.stdout.buffer.write(_fit(training_data))
    else:
        main()
