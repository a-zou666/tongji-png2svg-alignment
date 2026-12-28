"""Submission manifest, archive validation and CLI regression tests."""

from zipfile import ZipFile

import pytest
from PIL import Image

from png2svg.cli import main
from png2svg.packager import build_submission_zip, verify_submission_zip
from png2svg.validator import SVG_NS

_DIMS = {"001": (120, 80)}
_LINE = '<line x1="1" y1="1" x2="90" y2="60" stroke="black" stroke-width="1.50"/>'


def _svg(body=_LINE, width=120):
    return f'<svg xmlns="{SVG_NS}" width="{width}" height="80" viewBox="0 0 {width} 80">{body}</svg>'


def _archive(tmp_path, names=("001.svg",), content=None):
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as zf:
        for name in names:
            zf.writestr(name, _svg() if content is None else content)
    return archive


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "pred"
    folder.mkdir()
    path = folder / "001.SVG"
    path.write_text(_svg(), encoding="utf-8")
    return path


def test_requires_original_dimensions_even_at_default_count(tmp_path, source):
    names = [f"{i:03d}.svg" for i in range(1, 21)]
    with pytest.raises(ValueError, match="expected_dims"):
        verify_submission_zip(_archive(tmp_path, names))
    with pytest.raises(ValueError, match="expected_dims"):
        build_submission_zip(dict.fromkeys(names, source), tmp_path / "new.zip")
    assert not (tmp_path / "new.zip").exists()


@pytest.mark.parametrize("count", [None, 0, -1, True, 1.0, 2])
def test_formal_count_must_be_positive_integer_and_match(tmp_path, source, count):
    with pytest.raises(ValueError):
        build_submission_zip(source.parent, tmp_path / "new.zip", count, _DIMS)
    with pytest.raises(ValueError):
        verify_submission_zip(_archive(tmp_path), count, _DIMS)


@pytest.mark.parametrize("size", [(0, 80), (-1, 80), (120, 80.0), (True, 80), ("120", 80), (120,), None])
def test_original_dimensions_must_be_positive_integer_pairs(tmp_path, source, size):
    with pytest.raises(ValueError, match="positive integer PNG"):
        build_submission_zip(source.parent, tmp_path / "new.zip", 1, {"001": size})
    with pytest.raises(ValueError, match="positive integer PNG"):
        verify_submission_zip(_archive(tmp_path), 1, {"001": size})


@pytest.mark.parametrize(
    ("names", "expected", "message"),
    [
        (["002.svg"], ["001"], "missing=.*001.*extra=.*002"),
        (["001.svg"], ["001", "002"], "missing=.*002"),
        (["001.svg", "002.svg"], ["001"], "extra=.*002"),
        (["A.svg"], ["a"], "missing=.*a.*extra=.*A"),
        (["001.svg", "001.SVG"], ["001", "002"], "Duplicate"),
        (["Sheet.svg", "sheet.SvG"], ["Sheet", "sheet"], "Duplicate"),
    ],
)
def test_exact_problem_set_and_case_insensitive_duplicates(tmp_path, source, names, expected, message):
    dims = dict.fromkeys(expected, (120, 80))
    with pytest.raises(ValueError, match=message):
        verify_submission_zip(_archive(tmp_path, names), len(names), dims)
    with pytest.raises(ValueError, match=message):
        build_submission_zip(dict.fromkeys(names, source), tmp_path / "new.zip", len(names), dims)
    assert not (tmp_path / "new.zip").exists()


@pytest.mark.parametrize("name", ["nested/001.svg", "001.txt", "001.svg.svg", " 001.svg", ".svg"])
def test_only_flat_svg_members_are_allowed(tmp_path, name):
    with pytest.raises(ValueError):
        verify_submission_zip(_archive(tmp_path, [name]), 1, _DIMS)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (_svg(""), "no scorable primitives"),
        (_svg("<text/>"), "no scorable primitives"),
        (_svg('<g style="display:none">' + _LINE + "</g>"), "no scorable primitives"),
        (_svg(_LINE.replace('x2="90" y2="60"', 'x2="1" y2="1"')), "no scorable primitives"),
        (_svg(_LINE.replace("1.50", "1.49")), "stroke-width"),
        (_svg('<path d="M10 10 A10 10 0 0 1 20 20" stroke-width="1.50"/>'), "sweep=0"),
        (_svg(width=119), "Root width mismatch"),
        ("not xml", "Invalid XML"),
    ],
)
def test_verification_failure_never_publishes_bad_zip(tmp_path, source, content, reason):
    with pytest.raises(ValueError, match=reason):
        verify_submission_zip(_archive(tmp_path, content=content), 1, _DIMS)
    target = tmp_path / "out.zip"
    target.write_bytes(b"previous")
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        build_submission_zip(source.parent, target, 1, _DIMS)
    assert target.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.glob("*.zip")) == ["input.zip", "out.zip"]


def test_normalized_extensions_and_natural_order(tmp_path, source):
    (source.parent / "10.svg").write_text(_svg(width=100), encoding="utf-8")
    (source.parent / "2.SvG").write_text(_svg(), encoding="utf-8")
    dims = {**_DIMS, "2": (120, 80), "10": (100, 80)}
    archive = build_submission_zip(source.parent, tmp_path / "out.zip", 3, dims)
    assert verify_submission_zip(archive, 3, dims) == ["001.svg", "2.svg", "10.svg"]
    assert verify_submission_zip(_archive(tmp_path, ["001.SVG"]), 1, _DIMS) == ["001.SVG"]


def test_fixture_mode_requires_explicit_opt_out(tmp_path, source):
    archive = build_submission_zip(source.parent, tmp_path / "out.zip", None, strict=False)
    assert verify_submission_zip(archive, None, strict=False) == ["001.svg"]
    with pytest.raises(ValueError):
        verify_submission_zip(archive, None)
    with pytest.raises(ValueError, match="strict"):
        verify_submission_zip(archive, None, strict=None)


def test_cli_requires_original_dataset_and_checks_the_actual_png(tmp_path, source, capsys):
    out = tmp_path / "out.zip"
    args = ["package", "--svg-dir", str(source.parent), "--out-zip", str(out), "--expected-count", "1"]
    assert main(args) == 1
    assert "--dataset" in capsys.readouterr().err
    dataset = tmp_path / "original"
    drawing = dataset / "001" / "input" / "drawing.png"
    drawing.parent.mkdir(parents=True)
    args.extend(["--dataset", str(dataset)])
    assert main(args) == 1
    assert "Missing original PNG" in capsys.readouterr().err
    Image.new("RGB", (121, 80)).save(drawing)
    assert main(args) == 1
    assert "width mismatch" in capsys.readouterr().err
    Image.new("RGB", (120, 80)).save(drawing, format="JPEG")
    assert main(args) == 1
    assert "PNG" in capsys.readouterr().err
    Image.new("RGB", (120, 80)).save(drawing)
    for count in ["0", "-1"]:
        assert main([*args, "--expected-count", count]) == 1
        assert "--expected-count" in capsys.readouterr().err
    assert not out.exists()
    assert main(args) == 0
    assert verify_submission_zip(out, 1, _DIMS) == ["001.svg"]
