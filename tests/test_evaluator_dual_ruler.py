"""Public dual-ruler diagnostics on small, synthetic drawings."""

import json
import sys

import pytest
from PIL import Image

from png2svg.evaluator import STRICT_RULER_VERSION, evaluate_svg_pair_strict
from scripts import eval_dual_ruler


def _line(y):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" '
        'viewBox="0 0 120 80" stroke="black" stroke-width="1.50" fill="none">'
        f'<line x1="10" y1="{y}" x2="110" y2="{y}" data-semantic-name="wall"/></svg>'
    )


def test_dual_ruler_diagnostics_and_baseline_cli(tmp_path, monkeypatch):
    refs = tmp_path / "refs"
    for pid, shift in (("001", 0), ("005", 3), ("006", 8), ("010", 8)):
        sample = refs / pid
        (sample / "input").mkdir(parents=True)
        Image.new("L", (120, 80)).save(sample / "input" / "input.png")
        (sample / "reference.svg").write_text(_line(20), encoding="utf-8")
        (tmp_path / f"{pid}.svg").write_text(_line(20 + shift), encoding="utf-8")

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
    monkeypatch.setattr(sys, "argv", argv)
    eval_dual_ruler.main()
    summary = json.loads(out.read_text(encoding="utf-8"))
    diag = summary.pop("diagnostics")
    assert summary["ruler_version"] == STRICT_RULER_VERSION
    assert diag["direction_agreement"] is None
    assert diag["arch_weight"] == 0.82 and diag["struct_weight"] == 0.18
    assert diag["basis"] == "D2 prelim composition diagnostic"
    assert diag["architecture"]["ids"] == ["001", "005"]
    assert diag["structure"]["ids"] == ["006", "010"]
    for group, rows in (("architecture", summary["rows"][:2]), ("structure", summary["rows"][2:])):
        assert diag[group]["count"] == 2
        for key in ("strict", "official"):
            for metric in ("total_score", "vector_f1", "semantic_macro_f1", "render_f1", "text_f1"):
                expected = round(sum(r[key][metric] for r in rows) / len(rows), 4)
                assert diag[group][key][metric] == expected
    for key in ("strict", "official"):
        arch = diag["architecture"][key]["total_score"]
        struct = diag["structure"][key]["total_score"]
        assert arch > struct
        assert diag[f"prelim_weighted_{key}"] == round(0.82 * arch + 0.18 * struct, 4)
        assert summary[f"mean_{key}"]["total_score"] == pytest.approx((arch + struct) / 2)
    assert diag["render_f1_1px"] == 0.25
    assert diag["render_f1_4px"] == summary["mean_strict"]["render_f1"] == 0.5
    assert diag["architecture"]["render_f1_1px"] == 0.5
    assert diag["architecture"]["render_f1_4px"] == 1.0
    assert diag["per_image"]["005"] == {"render_f1_1px": 0.0, "render_f1_4px": 1.0}

    # Use a shuffled partial baseline with one unrelated drawing.
    baseline = {
        "ruler_version": STRICT_RULER_VERSION,
        "rows": [
            {"id": pid, "strict": {"total_score": strict}, "official": {"total_score": official}}
            for pid, strict, official in (
                ("010", 99, 99),
                ("011", 0, 0),
                ("006", 99, 0),
                ("001", 0, 0),
            )
        ],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*argv, "--baseline-eval", str(path)])
    eval_dual_ruler.main()
    compared = json.loads(out.read_text(encoding="utf-8"))
    detail = compared.pop("diagnostics")
    assert compared == summary
    assert detail["direction_agreement"] == 2
    assert detail["direction_compared"] == 3
    assert detail["per_image"]["006"]["direction_agrees"] is False
    assert "direction_agrees" not in detail["per_image"]["005"]


def test_unknown_ids_and_ties():
    rows = [
        {"id": pid, "strict": {"total_score": 50, "render_f1": 1}, "official": {"total_score": 60}}
        for pid in ("011", "custom")
    ]
    baseline = {"rows": [rows[0], dict(rows[1], official={"total_score": 42})]}
    diag = eval_dual_ruler._diagnostics(rows, {"011": 0.8, "custom": 0.6}, baseline)
    assert diag["architecture"] is diag["structure"] is None
    assert diag["prelim_weighted_strict"] is diag["prelim_weighted_official"] is None
    assert diag["render_f1_1px"] == 0.7
    assert diag["direction_agreement"] == 1
    assert diag["direction_compared"] == 2
    with pytest.raises(ValueError, match="ruler_version"):
        eval_dual_ruler._diagnostics(rows, {}, dict(baseline, ruler_version="other"))
    with pytest.raises(ValueError, match="Duplicate"):
        eval_dual_ruler._diagnostics(rows, {}, {"rows": [rows[0], rows[0]]})


@pytest.mark.parametrize("pred", [_line(23), "<svg"])
def test_render_probe_does_not_change_conservative_score_or_fatal_zero(pred):
    plain = evaluate_svg_pair_strict(pred, _line(20), 120, 80)
    probe = evaluate_svg_pair_strict(pred, _line(20), 120, 80, include_render_1px=True)
    assert probe.render_f1_1px == 0.0
    assert plain.render_f1_1px is None
    assert probe.render_f1 == plain.render_f1
    assert probe.total_score == plain.total_score
