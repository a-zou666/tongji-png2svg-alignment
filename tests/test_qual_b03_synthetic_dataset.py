"""Regression checks for the synthetic CAD benchmark delivered to the pipeline."""

import re
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from png2svg.contracts import (
    ALLOWED_SVG_TAGS,
    ARCHITECTURAL_ONLY_CLASSES,
    STRUCTURAL_ONLY_CLASSES,
    VALID_SEMANTIC_NAMES,
)
from png2svg.synthetic_dataset import generate_benchmark_dataset, render_svg_to_png
from png2svg.validator import SVG_NS, parse_svg_root, validate_document

_SHEETS = (("001", "architectural"), ("002", "structural"), ("003", "architectural"))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("synthetic")
    created = generate_benchmark_dataset(directory, count=len(_SHEETS), seed=0)
    assert created == [directory / problem_id for problem_id, _ in _SHEETS]
    return directory


@pytest.mark.parametrize("problem_id, discipline", _SHEETS)
def test_generated_sheet_is_valid(dataset: Path, problem_id: str, discipline: str) -> None:
    sheet = dataset / problem_id
    with Image.open(sheet / "input/drawing.png") as image:
        assert image.format == "PNG"
        assert image.size == (1200, 900)
        width, height = image.size
        darkest, lightest = image.convert("L").getextrema()
        assert darkest < lightest

    instruction = (sheet / "instruction.md").read_text(encoding="utf-8")
    assert f"# Drawing {problem_id} ({discipline.title()})" in instruction
    assert f"`input/drawing.png` ({width}x{height})" in instruction
    assert f'viewBox="0 0 {width} {height}"' in instruction

    report, root = validate_document(sheet / "reference.svg", width, height)
    assert not report.zero_score_fatal, report.errors
    assert report.valid, report.errors
    assert root is not None
    assert {child.tag for child in root} <= {f"{{{SVG_NS}}}{tag}" for tag in ALLOWED_SVG_TAGS}
    assert all(len(child) == 0 for child in root)
    for tag in ("line", "circle", "text"):
        assert report.counts[tag] > 0
    if discipline == "architectural":
        assert report.counts["path"] > 0


@pytest.mark.parametrize("problem_id, discipline", _SHEETS)
def test_semantic_labels_match_discipline(dataset: Path, problem_id: str, discipline: str) -> None:
    sheet = dataset / problem_id
    if discipline == "architectural":
        allowed = VALID_SEMANTIC_NAMES - STRUCTURAL_ONLY_CLASSES
        required = {"wall", "glass", "single_leaf_door", "double_leaf_door"}
    else:
        allowed = VALID_SEMANTIC_NAMES - ARCHITECTURAL_ONLY_CLASSES
        required = {"foundation", "pile", "concrete_beam", "rebar"}

    instruction = (sheet / "instruction.md").read_text(encoding="utf-8")
    declaration = re.search(r"Allowed `data-semantic-name` labels: (.+)\.$", instruction, re.MULTILINE)
    assert declaration is not None
    declared = {label.strip() for label in declaration[1].split(",")}
    assert declared == allowed

    root = parse_svg_root(sheet / "reference.svg")
    labels = set(root.xpath("//@data-semantic-name"))
    assert labels <= declared
    assert required | {"grid", "annotation", "concrete_column"} <= labels


def test_same_seed_reproduces_dataset_prefix(dataset: Path, tmp_path: Path) -> None:
    repeated = generate_benchmark_dataset(tmp_path, count=2, seed=0)
    assert len(repeated) == 2
    for sheet in repeated:
        for relative in ("input/drawing.png", "reference.svg", "instruction.md"):
            assert (sheet / relative).read_bytes() == (dataset / sheet.name / relative).read_bytes()


def test_different_seed_changes_both_plans(dataset: Path, tmp_path: Path) -> None:
    changed = generate_benchmark_dataset(tmp_path, count=2, seed=42)
    assert len(changed) == 2
    for sheet in changed:
        for relative in ("input/drawing.png", "reference.svg"):
            assert (sheet / relative).read_bytes() != (dataset / sheet.name / relative).read_bytes()


@pytest.mark.parametrize("count", [0, -1])
def test_nonpositive_count_creates_empty_directory(tmp_path: Path, count: int) -> None:
    directory = tmp_path / "empty"
    assert generate_benchmark_dataset(directory, count=count) == []
    assert not any(directory.iterdir())


def test_single_sheet_without_reference_preserves_inputs(dataset: Path, tmp_path: Path) -> None:
    directory = tmp_path / "nested" / "inputs"
    created = generate_benchmark_dataset(directory, count=1, include_reference=False, seed=0)
    assert created == [directory / "001"]
    sheet = created[0]
    assert not (sheet / "reference.svg").exists()
    for relative in ("input/drawing.png", "instruction.md"):
        assert (sheet / relative).read_bytes() == (dataset / "001" / relative).read_bytes()


def test_noise_changes_pixels_without_resizing_small_canvas(tmp_path: Path) -> None:
    svg = (
        f'<svg xmlns="{SVG_NS}" width="47" height="23" viewBox="0 0 47 23">'
        '<line x1="3" y1="10" x2="42" y2="10" stroke="black" stroke-width="1"/>'
        '</svg>'
    )
    clean = tmp_path / "clean.png"
    noisy = tmp_path / "noisy.png"
    render_svg_to_png(svg, clean)
    render_svg_to_png(svg, noisy, add_realistic_noise=True)
    with Image.open(clean) as original, Image.open(noisy) as perturbed:
        assert original.size == perturbed.size == (47, 23)
        assert original.getpixel((20, 10)) == (0, 0, 0)
        assert original.getpixel((20, 5)) == (255, 255, 255)
        assert ImageChops.difference(original, perturbed).getbbox() is not None
