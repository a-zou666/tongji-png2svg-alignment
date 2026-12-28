"""End-to-end PNG-to-SVG reconstruction pipeline for Tianchi 532537."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

from PIL import Image

from .contracts import (
    TARGET_SEMANTIC_CLASSES,
    VALID_SEMANTIC_NAMES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    IntranetVLMConfig,
    LinePrimitive,
    ReconstructionResult,
    TextPrimitive,
    TopologyContext,
    ValidationResult,
)
from .drawing_frame import estimate_drawing_frames
from .geometry import extract_geometric_primitives
from .instruction_parser import parse_instruction
from .ocr_engine import recognize_texts
from .preprocess import preprocess_drawing
from .semantics import classify_semantics
from .svg_writer import write_canonical_svg
from .topology import refine_topology
from .validator import validate_svg

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Sort strings naturally so '001', '002', '010', '2', '10' order intuitively."""
    parts = _NATURAL_SPLIT_RE.split(str(text))
    key: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part.lower()))
    return tuple(key)


def _clean_semantic(name: str | None) -> str | None:
    if isinstance(name, str) and name in VALID_SEMANTIC_NAMES:
        return name
    return None


def _is_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _sanitize_primitives(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    texts: list[TextPrimitive],
    width: int,
    height: int,
) -> tuple[list[LinePrimitive], list[ArcPrimitive], list[CirclePrimitive], list[TextPrimitive]]:
    """Defensively sanitize primitives so generated SVG cannot trigger validation errors."""
    w = float(max(1, width))
    h = float(max(1, height))

    clean_lines: list[LinePrimitive] = []
    for ln in lines:
        if not all(_is_finite(v) for v in (ln.x1, ln.y1, ln.x2, ln.y2)):
            continue
        x1 = _clamp(float(ln.x1), 0.0, w)
        y1 = _clamp(float(ln.y1), 0.0, h)
        x2 = _clamp(float(ln.x2), 0.0, w)
        y2 = _clamp(float(ln.y2), 0.0, h)
        if math.hypot(x2 - x1, y2 - y1) < 1e-2:
            continue
        sw = float(ln.stroke_width) if _is_finite(ln.stroke_width) and float(ln.stroke_width) > 0.0 else 1.5
        clean_lines.append(
            LinePrimitive(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                semantic=_clean_semantic(ln.semantic),
                confidence=float(ln.confidence) if _is_finite(ln.confidence) else 1.0,
                ink_width=ln.ink_width if _is_finite(ln.ink_width) else None,
                stroke_width=max(0.1, sw),
                is_dashed=bool(ln.is_dashed),
            )
        )

    clean_arcs: list[ArcPrimitive] = []
    for arc in arcs:
        if not all(_is_finite(v) for v in (arc.x1, arc.y1, arc.x2, arc.y2, arc.rx, arc.ry)):
            continue
        x1 = _clamp(float(arc.x1), 0.0, w)
        y1 = _clamp(float(arc.y1), 0.0, h)
        x2 = _clamp(float(arc.x2), 0.0, w)
        y2 = _clamp(float(arc.y2), 0.0, h)
        chord = math.hypot(x2 - x1, y2 - y1)
        if chord < 1e-2:
            continue
        r = 0.5 * (abs(float(arc.rx)) + abs(float(arc.ry)))
        if r <= 1e-2:
            continue
        if r < 0.5 * chord:
            r = 0.5 * chord + 1e-2
        sw = (
            float(arc.stroke_width) if _is_finite(arc.stroke_width) and float(arc.stroke_width) > 0.0 else 1.5
        )
        clean_arcs.append(
            ArcPrimitive(
                x1=x1,
                y1=y1,
                rx=r,
                ry=r,
                large_arc=1 if int(arc.large_arc) else 0,
                sweep=1 if int(arc.sweep) else 0,
                x2=x2,
                y2=y2,
                cx=float(arc.cx) if _is_finite(arc.cx) else 0.0,
                cy=float(arc.cy) if _is_finite(arc.cy) else 0.0,
                semantic=_clean_semantic(arc.semantic),
                confidence=float(arc.confidence) if _is_finite(arc.confidence) else 1.0,
                ink_width=arc.ink_width if _is_finite(arc.ink_width) else None,
                stroke_width=max(0.1, sw),
            )
        )

    clean_circles: list[CirclePrimitive] = []
    for cir in circles:
        if not all(_is_finite(v) for v in (cir.cx, cir.cy, cir.r)):
            continue
        r = float(cir.r)
        if r <= 1e-2:
            continue
        sw = (
            float(cir.stroke_width) if _is_finite(cir.stroke_width) and float(cir.stroke_width) > 0.0 else 1.5
        )
        clean_circles.append(
            CirclePrimitive(
                cx=_clamp(float(cir.cx), 0.0, w),
                cy=_clamp(float(cir.cy), 0.0, h),
                r=r,
                semantic=_clean_semantic(cir.semantic),
                confidence=float(cir.confidence) if _is_finite(cir.confidence) else 1.0,
                ink_width=cir.ink_width if _is_finite(cir.ink_width) else None,
                stroke_width=max(0.1, sw),
            )
        )

    clean_texts: list[TextPrimitive] = []
    for txt in texts:
        if not isinstance(txt.content, str):
            continue
        content = _XML_ILLEGAL_RE.sub("", txt.content)
        if not content.strip():
            continue
        if not all(_is_finite(v) for v in (txt.x, txt.y, txt.font_size)):
            continue
        rot = float(txt.rotate_deg) if _is_finite(txt.rotate_deg) else 0.0
        rcx = float(txt.rotate_cx) if txt.rotate_cx is not None and _is_finite(txt.rotate_cx) else None
        rcy = float(txt.rotate_cy) if txt.rotate_cy is not None and _is_finite(txt.rotate_cy) else None
        placements = []
        for glyph, x, y, size, angle in txt.glyph_placements:
            if not isinstance(glyph, str) or not all(_is_finite(v) for v in (x, y, size)):
                continue
            glyph = _XML_ILLEGAL_RE.sub("", glyph)
            if glyph.strip():
                placements.append(
                    (
                        glyph,
                        _clamp(float(x), 0.0, w),
                        _clamp(float(y), 0.0, h),
                        max(1.0, float(size)),
                        float(angle) if _is_finite(angle) else 0.0,
                    )
                )
        clean_texts.append(
            TextPrimitive(
                x=_clamp(float(txt.x), 0.0, w),
                y=_clamp(float(txt.y), 0.0, h),
                content=content,
                font_size=max(1.0, float(txt.font_size)),
                glyph_placements=tuple(placements),
                rotate_deg=rot,
                rotate_cx=rcx,
                rotate_cy=rcy,
                confidence=float(txt.confidence) if _is_finite(txt.confidence) else 1.0,
            )
        )

    return clean_lines, clean_arcs, clean_circles, clean_texts


def _read_png_dimensions(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as img:
        if img.format != "PNG":
            raise ValueError(f"Expected a PNG drawing: {image_path}")
        return img.size


class PNG2SVGPipeline:
    """End-to-end engineering drawing PNG-to-SVG reconstruction pipeline."""

    def __init__(
        self,
        vlm_config: IntranetVLMConfig | None = None,
        *,
        oof_exclude_id: str | None = None,
        enable_primitive_ml: bool = True,
    ) -> None:
        self.vlm_config = vlm_config
        self.oof_exclude_id = oof_exclude_id
        self.enable_primitive_ml = enable_primitive_ml

    def reconstruct_image(
        self,
        image_path: Path,
        instruction_path_or_text: str | Path | None = None,
        problem_id: str = "001",
        out_svg_path: Path | None = None,
    ) -> ReconstructionResult:
        """Reconstruct a single PNG drawing into a validated canonical SVG."""
        t0 = time.perf_counter()
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Input drawing PNG not found: {image_path}")

        artifacts = preprocess_drawing(image_path)
        width, height = int(artifacts.width), int(artifacts.height)

        if instruction_path_or_text is not None:
            context = parse_instruction(
                instruction_path_or_text,
                problem_id=problem_id,
                width=width,
                height=height,
            )
        else:
            context = DrawingContext(
                problem_id=str(problem_id),
                width=width,
                height=height,
                discipline="mixed",
                allowed_semantics=TARGET_SEMANTIC_CLASSES,
            )

        lines, arcs, circles = extract_geometric_primitives(artifacts)
        frameset = estimate_drawing_frames(
            lines,
            arcs,
            circles,
            width=width,
            height=height,
            ink_mask=artifacts.ink_mask,
            glyph_components=artifacts.glyph_components,
        )
        snap_rads = tuple(frame.theta_rad for frame in frameset.frames)
        topo_ctx = TopologyContext(
            ink_mask=artifacts.ink_mask,
            text_mask=artifacts.text_mask,
            hard_stop_mask=None,
        )
        lines, arcs, circles = refine_topology(
            lines,
            arcs,
            circles,
            width,
            height,
            snap_angles_rad=snap_rads,
            context=topo_ctx,
        )
        # Re-estimate scale and orientations from the snapped, joined geometry.
        frameset = estimate_drawing_frames(
            lines,
            arcs,
            circles,
            width=width,
            height=height,
            ink_mask=artifacts.ink_mask,
            glyph_components=artifacts.glyph_components,
        )
        extra_angles = frameset.non_cardinal_angles_deg(min_weight=0.05)
        # Keep OCR positions in drawing coordinates. Nearby column numbers
        # protect circular supports during table review (see CirclePrimitive).
        texts = recognize_texts(artifacts, context=context, extra_angles_deg=extra_angles)
        lines, arcs, circles = classify_semantics(
            lines,
            arcs,
            circles,
            texts,
            context,
            artifacts=artifacts,
            vlm_config=self.vlm_config,
            frameset=frameset,
            oof_exclude_id=self.oof_exclude_id,
            enable_primitive_ml=self.enable_primitive_ml,
        )

        result = ReconstructionResult(
            context=context,
            lines=lines,
            arcs=arcs,
            circles=circles,
            texts=texts,
        )
        svg_text = write_canonical_svg(result)
        validation = validate_svg(svg_text, width, height)

        if not validation.valid and not validation.zero_score_fatal:
            clean_lines, clean_arcs, clean_circles, clean_texts = _sanitize_primitives(
                lines, arcs, circles, texts, width, height
            )
            result = ReconstructionResult(
                context=context,
                lines=clean_lines,
                arcs=clean_arcs,
                circles=clean_circles,
                texts=clean_texts,
            )
            svg_text = write_canonical_svg(result)
            validation = validate_svg(svg_text, width, height)

        if validation.zero_score_fatal or not validation.valid:
            detail = "; ".join(validation.errors) or "invalid SVG"
            raise ValueError(f"SVG validation failed for problem {problem_id!r}: {detail}")

        result.svg_text = svg_text
        result.elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if out_svg_path is not None:
            out_svg_path = Path(out_svg_path)
            out_svg_path.parent.mkdir(parents=True, exist_ok=True)
            out_svg_path.write_text(svg_text, encoding="utf-8")

        return result

    def reconstruct_problem(
        self,
        problem_dir: Path,
        out_svg_path: Path | None = None,
    ) -> ReconstructionResult:
        """Reconstruct a single competition problem directory.

        Strictly reads ONLY ``problem_dir / "input" / "drawing.png"`` and
        optional ``problem_dir / "instruction.md"``. Never accesses ``reference.svg``.
        """
        problem_dir = Path(problem_dir)
        image_path = problem_dir / "input" / "drawing.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Expected drawing image not found: {image_path}")

        instruction_path = problem_dir / "instruction.md"
        inst_arg: Path | None = instruction_path if instruction_path.is_file() else None
        problem_id = problem_dir.name

        return self.reconstruct_image(
            image_path=image_path,
            instruction_path_or_text=inst_arg,
            problem_id=problem_id,
            out_svg_path=out_svg_path,
        )

    def reconstruct_batch(
        self,
        dataset_dir: Path,
        out_dir: Path,
    ) -> list[tuple[str, Path, ValidationResult]]:
        """Reconstruct all valid problem subdirectories under ``dataset_dir``."""
        dataset_dir = Path(dataset_dir)
        out_dir = Path(out_dir)
        if not dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

        out_dir.mkdir(parents=True, exist_ok=True)
        problem_dirs = [
            p for p in dataset_dir.iterdir() if p.is_dir() and (p / "input" / "drawing.png").is_file()
        ]
        problem_dirs.sort(key=lambda p: natural_sort_key(p.name))

        results: list[tuple[str, Path, ValidationResult]] = []
        for prob_dir in problem_dirs:
            pid = prob_dir.name
            out_svg = out_dir / f"{pid}.svg"
            recon = self.reconstruct_problem(prob_dir, out_svg_path=out_svg)
            validation = validate_svg(out_svg, recon.context.width, recon.context.height)
            results.append((pid, out_svg, validation))

        return results


def discover_expected_dims(dataset_dir: Path) -> dict[str, tuple[int, int]]:
    """Collect exact ``(width, height)`` tuples from each ``input/drawing.png``."""
    dataset_dir = Path(dataset_dir)
    dims: dict[str, tuple[int, int]] = {}
    for prob_dir in dataset_dir.iterdir():
        inputs = prob_dir / "input"
        if not inputs.is_dir():
            continue
        png = inputs / "drawing.png"
        if not png.is_file():
            raise ValueError(f"Missing original PNG for problem {prob_dir.name!r}: {png}")
        dims[prob_dir.name] = _read_png_dimensions(png)
    return dims


__all__ = [
    "PNG2SVGPipeline",
    "discover_expected_dims",
    "natural_sort_key",
]
