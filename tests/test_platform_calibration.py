"""Regression checks for the three live submissions and the pair-level proxy."""

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from png2svg.evaluator import (
    ARCHIVE_ANCHORS,
    CURRENT_ANCHORS,
    E1_ANCHORS,
    LOOSE_RULER_VERSION,
    PLATFORM_ANCHOR_SETS,
    PLATFORM_ANCHORS,
    PLATFORM_WEIGHTS,
    STRICT_RULER_VERSION,
    _platform_features,
    _platform_ridge,
    calibrate_platform_interval,
    calibrate_platform_score,
    evaluate_svg_pair_platform,
    evaluate_svg_pair_strict,
)
from scripts import eval_dual_ruler
from scripts.eval_dual_ruler import _mean_report, _report_to_dict
from scripts.predict_platform_score import (
    _domain_shift,
    _read,
    main,
    predict_platform_score,
)

REPORTS = Path(__file__).resolve().parents[1] / "deliverables"


@pytest.fixture
def diagnostics(tmp_path):
    """Exercise optional interval adjustments using synthetic counts only."""
    health, dev = tmp_path / "health.json", tmp_path / "dev.json"
    health.write_text(
        json.dumps(
            {
                "n_drawings": 20,
                "total_flags": 1,
                "mean_target_labeled_ratio": 0.3,
                "mean_text_chars_per_100k_ink": 5,
            }
        ),
        encoding="utf-8",
    )
    dev.write_text(
        json.dumps(
            {
                "split": "floorplancad_dev_20",
                "mean_semantic_macro_f1_active": 0.45,
                "mean_semantic_macro_f1_gt_only": 0.5,
                "mean_geom_recall_on_human_gt": 0.7,
            }
        ),
        encoding="utf-8",
    )
    return health, dev


def test_archived_reports_match_anchors_and_preserve_public_keys(diagnostics):
    health, dev_summary = diagnostics
    predictions = []
    for wave, dev, live in (
        ("w7c", None, 54.2200),
        ("w8e", "w8", 54.3900),
        ("w9_1", "w9_1", 54.9400),
    ):
        result = predict_platform_score(
            REPORTS / f"official_sample_{wave}_triple_eval.json",
            health,
            dev_summary if dev else None,
            ruler="archive",
        )
        prediction = result["predicted_live_score"]
        assert abs(prediction - live) <= 1.0
        low, high = result["uncertainty_band"]
        assert 0 <= low < prediction < high <= 100
        assert low <= live <= high
        points = sum(row["strict_points"] for row in result["components"].values())
        assert points == pytest.approx(result["strict_mean"], abs=0.01)
        predictions.append(prediction)
        a = ARCHIVE_ANCHORS[len(predictions) - 1]
        assert a.strict == result["strict_mean"] and a.live == live
        for name in PLATFORM_WEIGHTS:
            assert result["components"][name]["strict"] == getattr(a, name)
        assert a.official_vector_f1 == result["components"]["vector_f1"]["official"]
        assert result["point"] == prediction
        assert [result["low"], result["high"]] == [low, high]
        assert not result["extrapolated"] and not result["extrapolation"]

    assert predictions[0] < predictions[1] < predictions[2]


def test_health_and_dev_widen_only_the_interval(monkeypatch, diagnostics):
    triple = REPORTS / "official_sample_w9_1_triple_eval.json"
    health, dev = diagnostics
    baseline = predict_platform_score(triple, health, dev, ruler="archive")
    missing = predict_platform_score(triple, health, ruler="archive")
    fields = dict(baseline["diagnostics_only"]["health"], total_flags=99)
    monkeypatch.setattr(
        "scripts.predict_platform_score._read",
        lambda p: fields if p == health else _read(p),
    )
    result = predict_platform_score(triple, health, dev, ruler="archive")
    for wider in (result, missing):
        assert wider["point"] == baseline["point"]
        assert wider["low"] < baseline["low"] < baseline["high"] < wider["high"]
        assert wider["domain_radius"] > baseline["domain_radius"]
    assert result["domain_shift"]["health_extra"] > baseline["domain_shift"]["health_extra"]
    assert missing["domain_shift"]["dev_missing"]


def test_calibration_is_monotone_and_bounded():
    scores = [calibrate_platform_score(i / 10) for i in range(1001)]
    assert scores[0] == 0 and scores[-1] == 100
    assert all(a < b for a, b in pairwise(scores))
    with pytest.raises(ValueError):
        calibrate_platform_score(float("nan"))


def test_pair_preserves_strict_components_and_fatal_zero():
    template = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" '
        'viewBox="0 0 120 80" fill="none" stroke="black">'
        '<line x1="10" y1="20" x2="{}" y2="20" data-semantic-name="wall"/></svg>'
    )
    ref, pred = template.format(100), template.format(94)
    strict = evaluate_svg_pair_strict(pred, ref, 120, 80)
    report = evaluate_svg_pair_platform(pred, ref, 120, 80, "probe")
    assert report.problem_id == "probe"
    with pytest.raises(ValueError, match="ruler_version"):
        calibrate_platform_interval(vars(report))
    assert report.vector_f1 == strict.vector_f1 == 0
    assert report.per_class_f1 == strict.per_class_f1 == {"wall": 0}
    pairs = tuple((a.strict, a.live) for a in CURRENT_ANCHORS)
    assert report.total_score == pytest.approx(
        calibrate_platform_score(strict.total_score, anchors=pairs), abs=1e-4
    )
    assert evaluate_svg_pair_platform(ref, ref, 120, 80).total_score == 100
    bad = evaluate_svg_pair_platform("<svg", ref, 120, 80)
    assert bad.zero_score_reason and bad.total_score == 0


def test_scalar_diagnostic_handles_constant_inputs_without_polynomial_tails():
    anchors = ((50, 51), (50, 53))
    assert calibrate_platform_score(50, anchors=anchors) == 52
    assert calibrate_platform_score(25, anchors=anchors) == 26
    with pytest.raises(ValueError):
        calibrate_platform_score(30, anchors=())


def test_versioned_anchors_represent_the_same_three_observations():
    assert [a.live for a in CURRENT_ANCHORS] == [a.live for a in ARCHIVE_ANCHORS]
    assert [a.live for a in CURRENT_ANCHORS] == [a.live for a in E1_ANCHORS]
    assert PLATFORM_ANCHORS == tuple((a.strict, a.live) for a in CURRENT_ANCHORS)
    versions = {a.ruler_version for a in ARCHIVE_ANCHORS + E1_ANCHORS + CURRENT_ANCHORS}
    assert len(versions) == 3
    assert [a.strict for a in E1_ANCHORS] == [60.05, 63.332, 64.783]
    assert [a.strict for a in CURRENT_ANCHORS] == [57.011, 58.897, 60.033]
    for a in CURRENT_ANCHORS + ARCHIVE_ANCHORS + E1_ANCHORS:
        components = a._asdict()
        x = _platform_features(components, None)
        mixed = _platform_features(components, a.official_vector_f1)
        assert sum(x) == pytest.approx(a.strict, abs=0.01)
        assert mixed[0] == pytest.approx(20 * (a.vector_f1 + a.official_vector_f1))
        assert list(mixed[1:]) == list(x[1:])
    for name in PLATFORM_WEIGHTS:
        with pytest.raises(ValueError):
            _platform_features(dict(components, **{name: float("nan")}), None)


@pytest.mark.parametrize("anchors", [ARCHIVE_ANCHORS, E1_ANCHORS, CURRENT_ANCHORS])
def test_ridge_retains_each_component_and_shrinks_unidentified_directions(anchors):
    x = np.stack([_platform_features(a._asdict(), a.official_vector_f1) for a in anchors])
    y = np.array([a.live for a in anchors])
    center = x.mean(axis=0)
    assert _platform_ridge(x, y, center) == pytest.approx(y.mean())
    assert _platform_ridge(np.ones_like(x), y, center) == pytest.approx(y.mean())
    changes = [_platform_ridge(x, y, center + delta) - y.mean() for delta in np.eye(4)]
    assert all(0 < d < 1 for d in changes)
    assert changes[1] > changes[0]
    assert _platform_ridge(x, y, x[0]) < _platform_ridge(x, y, x[-1])


def _predict_anchor(anchor, anchors, **changes):
    strict = dict(anchor._asdict(), total_score=anchor.strict, **changes)
    return calibrate_platform_interval(
        strict, {"vector_f1": anchor.official_vector_f1}, anchors=anchors
    )


@pytest.mark.parametrize("anchors", [ARCHIVE_ANCHORS, E1_ANCHORS, CURRENT_ANCHORS])
def test_versioned_predictions_and_external_leave_one_out(anchors):
    for i, a in enumerate(anchors):
        estimate = _predict_anchor(a, anchors)
        assert not estimate["extrapolated"]
        assert estimate["low"] <= a.live <= estimate["high"]
        train = anchors[:i] + anchors[i + 1 :]
        held = _predict_anchor(a, train)
        assert held["anchor_count"] == 2
        assert abs(held["point"] - a.live) < 1
        assert held["low"] <= a.live <= held["high"]
        assert held["extrapolated"] and "不可靠" in held["reliability"]


@pytest.mark.parametrize("score", [0, 55, 58.781, 95, 100])
def test_extrapolation_is_bounded_and_wide(score):
    a = ARCHIVE_ANCHORS[1]
    result = calibrate_platform_interval(
        dict(a._asdict(), total_score=score), anchors=ARCHIVE_ANCHORS
    )
    assert result["extrapolated"] and "不可靠" in result["reliability"]
    assert 0 <= result["low"] <= result["point"] <= result["high"] <= 100
    assert result["high"] - result["low"] >= 10


def test_component_extrapolation_cannot_hide_in_an_unchanged_total():
    a = ARCHIVE_ANCHORS[1]
    result = _predict_anchor(a, ARCHIVE_ANCHORS, vector_f1=0.36, semantic_macro_f1=0.5024)
    assert result["extrapolated"]
    assert result["extrapolation_radius"] > 5
    assert result["outside_anchor_range"] == ["vector_f1", "semantic_macro_f1"]


def test_unpaired_domain_scale_uses_public_score_dispersion_only():
    rows = [{"strict": {"total_score": s}} for s in [50, 60] * 5]
    summary = {"mean_strict": {"semantic_macro_f1": 0.5}}
    audit = {"n_drawings": 20, "total_flags": 0}
    public = dict(summary, rows=rows)
    result = _domain_shift(public, audit, None)
    expected = 2 * np.std([50, 60] * 5, ddof=1) * np.sqrt(1 / 10 + 1 / 20)
    assert result["sampling_radius"] == pytest.approx(expected, abs=0.001)
    assert not result["fallback_sd"]
    assert _domain_shift(summary, audit, None)["fallback_sd"]
    rows[0]["strict"]["total_score"] = float("inf")
    with pytest.raises(ValueError):
        _domain_shift(public, audit, None)


def test_dev_gap_and_health_have_bounded_separate_effects():
    summary = {"mean_strict": {"semantic_macro_f1": 0.5}}
    audit = {"n_drawings": 20, "total_flags": 0}
    clean = _domain_shift(summary, audit, {"active_macro_f1": 0.5})
    shifted = _domain_shift(summary, audit, {"active_macro_f1": 0.1})
    risk = _domain_shift(summary, dict(audit, total_flags=10000), {"active_macro_f1": 0.1})
    assert clean["health_extra"] == clean["dev_extra"] == 0
    assert clean["radius"] < shifted["radius"] < risk["radius"] <= risk["cap"] <= 15
    for field, value in [
        ("n_drawings", 0),
        ("total_flags", -1),
        ("total_flags", float("nan")),
    ]:
        with pytest.raises(ValueError):
            _domain_shift(summary, dict(audit, **{field: value}), None)
    with pytest.raises(ValueError):
        _domain_shift(summary, audit, {"active_macro_f1": 2})


def _current_report():
    # Official and legacy components are invariant across the strict versions.
    triple = _read(REPORTS / "official_sample_w9_1_triple_eval.json")
    anchor = CURRENT_ANCHORS[-1]
    strict = {k: getattr(anchor, k) for k in PLATFORM_WEIGHTS}
    triple["ruler_version"] = STRICT_RULER_VERSION
    triple["mean_strict"] = dict(
        strict, total_score=anchor.strict, ruler_version=STRICT_RULER_VERSION
    )
    triple["rows"] = [
        {"strict": {"total_score": score, "ruler_version": STRICT_RULER_VERSION}}
        for score in [62.15, 58.13, 60.16, 56.44, 53.58, 73.82, 60.56, 68.23, 56.56, 50.7]
    ]
    return triple


def test_cli_keeps_json_separate_from_extrapolation_warning(monkeypatch, capsys, tmp_path):
    triple = _current_report()
    triple["mean_strict"].update(vector_f1=0.65, total_score=69.29)
    source = tmp_path / "public.json"
    source.write_text(json.dumps(triple), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["predict_platform_score.py", "--triple", str(source)])
    main()
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["ruler"] == "current" and report["extrapolated"]
    assert "不可靠" in report["reliability"] and "不可靠" in captured.err
    assert report["strict_anchor_range"] == [57.011, 60.033]
    assert report["ruler_version"] == STRICT_RULER_VERSION
    for field in ("loo_mae", "mean_baseline_mae", "interval_width"):
        assert field in report and field in captured.err
    assert "仅 3 个真实锚点，区间无名义覆盖率" in captured.err
    assert report["low"] < report["point"] < report["high"]


@pytest.mark.parametrize(
    "folder",
    [
        "OFFICIAL_PRELIM_TEST",
        "preliminary_20",
        "prelim_20",
        "floorplancad_blind_10_copy",
    ],
)
def test_held_out_locations_rejected_before_opening(folder, monkeypatch):
    def unexpected_read(*args, **kwargs):
        pytest.fail("must reject before reading")

    monkeypatch.setattr(Path, "read_text", unexpected_read)
    with pytest.raises(ValueError, match="Held-out"):
        _read(Path("synthetic") / folder / "report.json")


def test_corrupt_report_and_wrong_split_are_rejected(monkeypatch, diagnostics):
    triple = REPORTS / "official_sample_w9_1_triple_eval.json"
    health, _ = diagnostics
    invalid = _read(triple)
    invalid["mean_official"]["render_f1"] = float("nan")
    fake = Path("invalid.json")
    monkeypatch.setattr(
        "scripts.predict_platform_score._read",
        lambda p: invalid if p == fake else _read(p),
    )
    with pytest.raises(ValueError, match="render_f1"):
        predict_platform_score(fake, health, ruler="archive")
    invalid["split"] = "unknown"
    with pytest.raises(ValueError, match="dev_20"):
        predict_platform_score(triple, health, fake, ruler="archive")


def test_optional_capacity_input_and_scalar_compatibility_are_explicit():
    a = CURRENT_ANCHORS[1]
    strict = dict(a._asdict(), total_score=a.strict)
    result = calibrate_platform_interval(strict)
    assert result["vector_input"] == "strict"
    assert isinstance(calibrate_platform_score(a.strict), float)
    capacity = calibrate_platform_interval(strict, {"vector_f1": 0.94})
    assert capacity["extrapolated"]
    assert capacity["outside_anchor_range"] == ["official_vector_f1"]
    assert capacity["point"] != result["point"]
    assert capacity["vector_input"] == "mean(strict, official)"
    with pytest.raises(ValueError):
        calibrate_platform_interval(strict, anchors=CURRENT_ANCHORS[:1])


def test_ridge_errors_use_the_same_training_folds_as_the_mean_baseline():
    report = _current_report()
    result = calibrate_platform_interval(report["mean_strict"], report["mean_official"])
    assert result["ruler_version"] == STRICT_RULER_VERSION
    assert result["reliability"] == "仅 3 个真实锚点，区间无名义覆盖率"
    assert result["strict_anchor_range"] == [57.011, 60.033]
    assert result["loo_errors"] == pytest.approx([0.080181, 0.169212, 0.414274], abs=1e-6)
    assert result["loo_mae"] == pytest.approx(0.221222, abs=1e-6)
    assert result["mean_baseline_errors"] == pytest.approx([0.445, 0.19, 0.635])
    assert result["mean_baseline_mae"] == pytest.approx(0.423333, abs=1e-6)
    assert result["interval_width"] == pytest.approx(result["high"] - result["low"])


def test_missing_rows_use_conservative_sample_dispersion():
    triple = _current_report()
    del triple["rows"]
    shift = _domain_shift(triple, None, None)
    assert shift["fallback_sd"] and shift["local_sd"] == 6.83


def test_frozen_registry_rejects_version_drift_in_calibration_and_predictor(monkeypatch):
    frozen = "strict-e1b-conservative-v1"
    assert PLATFORM_ANCHOR_SETS[frozen] is CURRENT_ANCHORS
    assert {a.ruler_version for a in CURRENT_ANCHORS} == {frozen}
    with pytest.raises(TypeError):
        PLATFORM_ANCHOR_SETS[frozen] = E1_ANCHORS

    triple = _current_report()
    monkeypatch.setattr("scripts.predict_platform_score._read", lambda _: triple)
    future = "strict-e1b-conservative-v2"
    monkeypatch.setattr("png2svg.evaluator.STRICT_RULER_VERSION", future)
    # Even a valid v1 report cannot silently supply a new current ruler's fit.
    with pytest.raises(ValueError, match="ruler_version"):
        predict_platform_score(Path("public.json"))
    for item in (triple, triple["mean_strict"], *(r["strict"] for r in triple["rows"])):
        item["ruler_version"] = future
    forged = tuple(a._replace(ruler_version=future) for a in CURRENT_ANCHORS)
    with pytest.raises(ValueError, match="ruler_version"):
        calibrate_platform_interval(triple["mean_strict"], anchors=forged)
    with pytest.raises(ValueError, match="ruler_version"):
        predict_platform_score(Path("public.json"))


def test_correct_version_labels_do_not_authorize_other_observations():
    strict = _current_report()["mean_strict"]
    relabelled = tuple(a._replace(ruler_version=STRICT_RULER_VERSION) for a in E1_ANCHORS)
    for anchors in (
        relabelled,
        CURRENT_ANCHORS[:2] + relabelled[2:],
        CURRENT_ANCHORS[:2] + (CURRENT_ANCHORS[2]._replace(live=55.0),),
        CURRENT_ANCHORS[:2] + CURRENT_ANCHORS[:1],
    ):
        with pytest.raises(ValueError, match="ruler_version"):
            calibrate_platform_interval(strict, anchors=anchors)


def test_missing_mismatched_mixed_or_diagnostic_rulers_cannot_be_calibrated():
    strict = _current_report()["mean_strict"]
    for anchors in (ARCHIVE_ANCHORS, E1_ANCHORS, CURRENT_ANCHORS[:2] + E1_ANCHORS[2:]):
        with pytest.raises(ValueError, match="ruler_version"):
            calibrate_platform_interval(strict, anchors=anchors)
    for a in (ARCHIVE_ANCHORS[0], E1_ANCHORS[0]):
        with pytest.raises(ValueError, match="ruler_version"):
            calibrate_platform_interval(dict(a._asdict(), total_score=a.strict))
    for version in (LOOSE_RULER_VERSION, STRICT_RULER_VERSION + "-no-grid-exemption"):
        with pytest.raises(ValueError, match="ruler_version"):
            calibrate_platform_interval(dict(strict, ruler_version=version))
    del strict["ruler_version"]
    with pytest.raises(ValueError, match="ruler_version"):
        calibrate_platform_interval(strict)


def test_untagged_archive_needs_explicit_replay_and_an_exact_feature_match(monkeypatch):
    source = REPORTS / "official_sample_w9_1_triple_eval.json"
    with pytest.raises(ValueError, match="ruler_version"):
        predict_platform_score(source)
    triple = _read(source)
    triple["mean_strict"]["render_f1"] += 0.0001
    monkeypatch.setattr("scripts.predict_platform_score._read", lambda _: triple)
    with pytest.raises(ValueError, match="ruler_version"):
        predict_platform_score(source, ruler="archive")


def test_prediction_ignores_loose_scores_and_rejects_inconsistent_metadata(monkeypatch):
    triple = _current_report()
    monkeypatch.setattr("scripts.predict_platform_score._read", lambda _: triple)
    source = Path("public.json")
    result = predict_platform_score(source)
    assert result["point"] == 54.8 and not result["extrapolated"]
    assert result["strict_mean"] == 60.033 and result["ruler"] == "current"
    assert result["domain_shift"]["health_missing"]
    assert result["interval_width"] == pytest.approx(result["high"] - result["low"])
    triple["mean_loose"] = dict(
        triple["mean_strict"], total_score=100, ruler_version=LOOSE_RULER_VERSION
    )
    triple["split_sensitivity"] = 39.967
    for r in triple["rows"]:
        r["loose"] = triple["mean_loose"]
    assert predict_platform_score(source) == result
    for item in (triple, triple["mean_strict"], triple["rows"][0]["strict"]):
        item["ruler_version"] = LOOSE_RULER_VERSION
        with pytest.raises(ValueError, match="ruler_version"):
            predict_platform_score(source)
        item["ruler_version"] = STRICT_RULER_VERSION
    with pytest.raises(ValueError, match="ruler_version"):
        predict_platform_score(source, ruler="archive")


def test_serialization_keeps_diagnostic_and_conservative_versions_separate():
    report = evaluate_svg_pair_strict("<svg", "<svg", 120, 80, include_loose=True)
    row = {"strict": _report_to_dict(report), "loose": _report_to_dict(report.loose)}
    assert _mean_report([row], "strict")["ruler_version"] == STRICT_RULER_VERSION
    assert _mean_report([row], "loose")["ruler_version"] == LOOSE_RULER_VERSION
    with pytest.raises(ValueError, match="Mixed"):
        _mean_report([row, {"strict": row["loose"]}], "strict")


@pytest.mark.parametrize("disable_grid", [False, True])
def test_dual_ruler_cli_exports_signed_diagnostics_and_blocks_ablation(
    tmp_path, monkeypatch, disable_grid
):
    # Use a small, synthetic split. Only the size lookup normally needs a PNG.
    refs = tmp_path / "refs"
    sample = refs / "001"
    sample.mkdir(parents=True)
    template = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" '
        'viewBox="0 0 120 80" stroke="black" fill="none">{}</svg>'
    )
    first = '<line x1="5" y1="10" x2="65" y2="10" data-semantic-name="wall"/>'
    second = '<line x1="67" y1="10.04" x2="110" y2="10.04" data-semantic-name="wall"/>'
    (sample / "reference.svg").write_text(template.format(first + second), encoding="utf-8")
    (tmp_path / "001.svg").write_text(template.format(first), encoding="utf-8")
    monkeypatch.setattr(eval_dual_ruler, "_find_input_size", lambda _: (120, 80))
    out = tmp_path / "dual.json"
    argv = [
        "eval_dual_ruler.py",
        "--pred-dir",
        str(tmp_path),
        "--ref-dir",
        str(refs),
        "--out",
        str(out),
    ]
    if disable_grid:
        argv.append("--no-grid-exemption")
    monkeypatch.setattr(sys, "argv", argv)
    eval_dual_ruler.main()
    summary = _read(out)
    (row,) = summary["rows"]
    diag = summary["diagnostics"]
    assert diag["architecture"]["strict"] == summary["mean_strict"]
    assert diag["structure"] is None
    assert diag["prelim_weighted_strict"] is diag["prelim_weighted_official"] is None
    assert diag["direction_agreement"] is None
    assert summary["ruler_version"] == summary["mean_strict"]["ruler_version"]
    assert summary["split_sensitivity"] == row["split_sensitivity"] < 0
    assert row["split_sensitivity"] == round(
        summary["mean_loose"]["total_score"] - summary["mean_strict"]["total_score"], 2
    )
    if disable_grid:
        with pytest.raises(ValueError, match="ruler_version"):
            predict_platform_score(out)
    else:
        assert summary["ruler_version"] == STRICT_RULER_VERSION
        assert predict_platform_score(out)["strict_mean"] == row["strict"]["total_score"]
