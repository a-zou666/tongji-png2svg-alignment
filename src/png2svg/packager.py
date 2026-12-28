"""Flat ZIP submission packager and strict verifier for Tianchi 532537."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from .pipeline import natural_sort_key
from .validator import _parse_dim, parse_svg_root, valid_png_dimensions, validate_svg


def _normalize_problem_id(raw_id: str) -> str:
    """Strip one case-insensitive extension, preserving the exact dataset ID."""
    if not isinstance(raw_id, str):
        raise TypeError("Problem IDs must be strings.")
    pid = raw_id[:-4] if raw_id.lower().endswith(".svg") else raw_id
    if (
        not pid or pid != pid.strip() or pid.endswith(".") or ".." in pid
        or any(char in pid for char in ("/", "\\", ":", "\x00"))
        or pid.lower().endswith(".svg")
    ):
        raise ValueError(f"Invalid flat problem ID for ZIP root: {raw_id!r}")
    return pid


def _check_manifest(
    ids: list[str],
    expected_count: int | None,
    expected_dims: dict[str, tuple[int, int]] | None,
    *,
    strict: bool,
) -> None:
    if type(strict) is not bool:
        raise ValueError("strict must be a boolean.")
    if strict and not expected_dims:
        raise ValueError("Formal submission requires non-empty expected_dims from the PNG dataset.")
    if expected_count is None:
        if strict:
            raise ValueError("Formal submission cannot disable expected_count.")
    elif type(expected_count) is not int or expected_count <= 0:
        raise ValueError("expected_count must be a positive integer.")

    seen: set[str] = set()
    for pid in ids:
        key = pid.casefold()
        if key in seen:
            raise ValueError(f"Duplicate SVG problem ID: {pid!r}")
        seen.add(key)

    if expected_dims is not None:
        for pid, dims in expected_dims.items():
            if _normalize_problem_id(pid) != pid:
                raise ValueError(f"Expected bare dataset ID, got {pid!r}.")
            if not valid_png_dimensions(dims):
                raise ValueError(f"Expected positive integer PNG dimensions for {pid!r}.")
        actual = set(ids)
        expected = set(expected_dims)
        if actual != expected:
            raise ValueError(
                f"Problem ID mismatch: missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}."
            )
    if expected_count is not None and len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} SVG files, found {len(ids)}.")


def _collect_svg_entries(svg_dir_or_map: Path | dict[str, Path]) -> list[tuple[str, Path]]:
    if isinstance(svg_dir_or_map, dict):
        sources = svg_dir_or_map.items()
    else:
        svg_dir = Path(svg_dir_or_map)
        if not svg_dir.is_dir():
            raise ValueError(f"SVG directory does not exist: {svg_dir}")
        sources = (
            (p.name, p) for p in svg_dir.iterdir() if p.is_file() and p.suffix.lower() == ".svg"
        )

    entries = []
    for raw_pid, path in sources:
        pid = _normalize_problem_id(raw_pid)
        source = Path(path)
        if not source.is_file():
            raise ValueError(f"SVG file does not exist for problem {pid!r}: {source}")
        entries.append((pid, source))
    return sorted(entries, key=lambda entry: natural_sort_key(entry[0]))


def _infer_fixture_canvas(svg_text: str) -> tuple[int, int]:
    """Infer a canvas only for explicitly non-submission fixtures."""
    root = parse_svg_root(svg_text)
    width = _parse_dim(root.get("width"))
    height = _parse_dim(root.get("height"))
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError("Expected positive SVG canvas dimensions.")
    return round(width), round(height)


def verify_submission_zip(
    zip_path: Path,
    expected_count: int | None = 20,
    expected_dims: dict[str, tuple[int, int]] | None = None,
    *,
    strict: bool = True,
) -> list[str]:
    """Verify the exact PNG manifest and every SVG. Only tests may opt out with strict=False."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise ValueError(f"Submission ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        infos = zf.infolist()
        ids = []
        for info in infos:
            name = info.filename
            if info.is_dir() or "/" in name or "\\" in name:
                raise ValueError(f"Submission ZIP must be flat with no nested folders; found {name!r}.")
            if not name.lower().endswith(".svg"):
                raise ValueError(f"Submission ZIP must contain only .svg files; found {name!r}.")
            ids.append(_normalize_problem_id(name))

        _check_manifest(ids, expected_count, expected_dims, strict=strict)
        for pid, info in zip(ids, infos):
            svg_text = zf.read(info).decode("utf-8-sig")
            # Never pass arbitrary member contents to the validator as a filesystem path.
            if not svg_text.lstrip().startswith("<"):
                raise ValueError(f"Invalid XML in {info.filename}.")
            dims = expected_dims[pid] if expected_dims is not None else _infer_fixture_canvas(svg_text)
            val = validate_svg(svg_text, *dims)
            if not val.valid or val.zero_score_fatal:
                detail = "; ".join(val.errors) or "unknown validation error"
                raise ValueError(f"Validation failed for {info.filename}: {detail}")

        return [info.filename for info in infos]


def build_submission_zip(
    svg_dir_or_map: Path | dict[str, Path],
    out_zip_path: Path,
    expected_count: int | None = 20,
    expected_dims: dict[str, tuple[int, int]] | None = None,
    *,
    strict: bool = True,
) -> Path:
    """Publish a flat archive only after its actual bytes pass submission verification."""
    entries = _collect_svg_entries(svg_dir_or_map)
    _check_manifest([pid for pid, _ in entries], expected_count, expected_dims, strict=strict)
    out_zip_path = Path(out_zip_path)
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(dir=out_zip_path.parent, suffix=".zip", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with zipfile.ZipFile(staged, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pid, svg_path in entries:
                zf.write(svg_path, arcname=f"{pid}.svg")
        verify_submission_zip(staged, expected_count, expected_dims, strict=strict)
        staged.replace(out_zip_path)
    finally:
        staged.unlink(missing_ok=True)
    return out_zip_path


__all__ = [
    "build_submission_zip",
    "verify_submission_zip",
]
