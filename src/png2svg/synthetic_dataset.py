"""Synthetic CAD benchmark generator and SVG-to-PNG renderer for tongji-png2svg."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw, ImageFont

from .contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    ReconstructionResult,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_CLASSES,
    TextPrimitive,
)
from .evaluator import sample_arc_points, sample_circle_points
from .svg_writer import write_canonical_svg
from .validator import parse_constant_radius_arc

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    "arial.ttf",
    "DejaVuSans.ttf",
)


@lru_cache(maxsize=64)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(8, int(round(size)))
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[1] if tag.startswith("{") else tag


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int = 1,
    dash_len: float = 14.0,
    gap_len: float = 6.0,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> None:
    dx = x2 - x1
    dy = y2 - y1
    total = math.hypot(dx, dy)
    if total < 1e-3:
        return
    ux, uy = dx / total, dy / total
    pos = 0.0
    step = dash_len + gap_len
    while pos < total:
        end = min(total, pos + dash_len)
        draw.line(
            [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += step


def _draw_text_on_canvas(
    img: Image.Image,
    text: str,
    x: float,
    y: float,
    font_size: float,
    rotate_deg: float,
    rotate_cx: float,
    rotate_cy: float,
) -> None:
    if not text:
        return
    font = _load_font(int(round(font_size)))
    if abs(rotate_deg) <= 0.5:
        draw = ImageDraw.Draw(img)
        try:
            draw.text((x, y), text, fill=(0, 0, 0), font=font, anchor="ls")
        except (TypeError, ValueError):
            draw.text((x, y - font_size), text, fill=(0, 0, 0), font=font)
        return

    # Render unrotated text on a transparent patch, then rotate clockwise (SVG convention)
    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    try:
        bbox = dummy.textbbox((0, 0), text, font=font, anchor="ls")
    except (TypeError, ValueError):
        bbox = dummy.textbbox((0, 0), text, font=font)
    pad = max(8, int(math.ceil(font_size * 0.6)))
    patch_w = max(16, int(math.ceil(bbox[2] - bbox[0])) + 2 * pad)
    patch_h = max(16, int(math.ceil(bbox[3] - bbox[1])) + 2 * pad)
    ox = pad - bbox[0]
    oy = pad - bbox[1]

    patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(patch)
    try:
        pdraw.text((ox, oy), text, fill=(0, 0, 0, 255), font=font, anchor="ls")
    except (TypeError, ValueError):
        pdraw.text((ox, oy - font_size), text, fill=(0, 0, 0, 255), font=font)

    # PIL rotate() is CCW for positive angles; SVG rotate() is CW in y-down coords.
    rad = math.radians(rotate_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    # Compute final destination of text origin (x, y) after SVG rotate around (rotate_cx, rotate_cy)
    dx0 = x - rotate_cx
    dy0 = y - rotate_cy
    target_x = rotate_cx + dx0 * cos_a - dy0 * sin_a
    target_y = rotate_cy + dx0 * sin_a + dy0 * cos_a

    # Compute where (ox, oy) inside patch lands after patch.rotate(-rotate_deg, expand=True)
    # Using PIL's expanded rotation mapping around patch center:
    cx_p, cy_p = patch_w * 0.5, patch_h * 0.5
    rotated = patch.rotate(-rotate_deg, resample=Image.BICUBIC, expand=True)
    rcx_p, rcy_p = rotated.width * 0.5, rotated.height * 0.5
    vx = ox - cx_p
    vy = oy - cy_p
    land_x = rcx_p + vx * cos_a - vy * sin_a
    land_y = rcy_p + vx * sin_a + vy * cos_a

    paste_x = int(round(target_x - land_x))
    paste_y = int(round(target_y - land_y))
    img.paste(rotated, (paste_x, paste_y), rotated)


def render_svg_to_png(
    svg_text: str,
    out_png_path: Path,
    add_realistic_noise: bool = False,
) -> None:
    """Render a canonical SVG string into a crisp CAD PNG image."""
    import re

    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    width = max(1, int(round(float(root.get("width", "1200")))))
    height = max(1, int(round(float(root.get("height", "900")))))

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    rot_re = re.compile(
        r"rotate\(\s*([+-]?(?:\d+\.?\d*|\.\d+))"
        r"(?:[\s,]+([+-]?(?:\d+\.?\d*|\.\d+))[\s,]+([+-]?(?:\d+\.?\d*|\.\d+)))?\s*\)",
        re.IGNORECASE,
    )

    for el in root:
        if not isinstance(el.tag, str):
            continue
        lname = _local_name(el.tag)
        sw = max(1, int(round(float(el.get("stroke-width", "1.5")))))
        sem = el.get("data-semantic-name")

        if lname == "line":
            x1 = float(el.get("x1", "0"))
            y1 = float(el.get("y1", "0"))
            x2 = float(el.get("x2", "0"))
            y2 = float(el.get("y2", "0"))
            if sem == "grid":
                _draw_dashed_line(draw, x1, y1, x2, y2, width=max(1, sw))
            else:
                draw.line([(x1, y1), (x2, y2)], fill=(0, 0, 0), width=sw)
        elif lname == "path":
            parsed = parse_constant_radius_arc(el.get("d", ""))
            if parsed is not None:
                x1, y1, r, large_arc, sweep, x2, y2 = parsed
                pts = sample_arc_points(x1, y1, r, large_arc, sweep, x2, y2, step=1.5)
                if pts.shape[0] >= 2:
                    draw.line([tuple(p) for p in pts], fill=(0, 0, 0), width=sw)
        elif lname == "circle":
            cx = float(el.get("cx", "0"))
            cy = float(el.get("cy", "0"))
            r = float(el.get("r", "0"))
            if r > 0:
                pts = sample_circle_points(cx, cy, r, step=1.5)
                closed = [tuple(p) for p in pts] + [tuple(pts[0])]
                draw.line(closed, fill=(0, 0, 0), width=sw)
        elif lname == "text":
            content = "".join(el.itertext())
            x = float(el.get("x", "0"))
            y = float(el.get("y", "0"))
            fs = float(el.get("font-size", "12"))
            rot = 0.0
            rcx, rcy = x, y
            m = rot_re.search(el.get("transform", ""))
            if m:
                rot = float(m.group(1))
                if m.group(2) is not None and m.group(3) is not None:
                    rcx = float(m.group(2))
                    rcy = float(m.group(3))
            _draw_text_on_canvas(img, content, x, y, fs, rot, rcx, rcy)

    if add_realistic_noise:
        arr = np.asarray(img, dtype=np.float32)
        rng = np.random.default_rng(abs(hash(svg_text)) % (2**32))
        noise = rng.normal(0.0, 4.0, size=arr.shape)
        arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png_path, format="PNG")


def _add_rect(
    lines: list[LinePrimitive],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    semantic: str | None = None,
    stroke_width: float = 1.5,
) -> None:
    lines.append(LinePrimitive(x0, y0, x1, y0, semantic=semantic, stroke_width=stroke_width))
    lines.append(LinePrimitive(x1, y0, x1, y1, semantic=semantic, stroke_width=stroke_width))
    lines.append(LinePrimitive(x1, y1, x0, y1, semantic=semantic, stroke_width=stroke_width))
    lines.append(LinePrimitive(x0, y1, x0, y0, semantic=semantic, stroke_width=stroke_width))


def _add_frame_and_title_block(
    lines: list[LinePrimitive],
    texts: list[TextPrimitive],
    width: int,
    height: int,
    title: str,
    code: str,
) -> None:
    # Outer drawing border and inner frame
    _add_rect(lines, 16, 16, width - 16, height - 16, semantic=None, stroke_width=2.0)
    _add_rect(lines, 28, 28, width - 28, height - 28, semantic=None, stroke_width=1.2)

    # Bottom-right title block
    tb_w, tb_h = 260, 78
    tx0, ty0 = width - 28 - tb_w, height - 28 - tb_h
    tx1, ty1 = width - 28, height - 28
    _add_rect(lines, tx0, ty0, tx1, ty1, semantic=None, stroke_width=1.5)
    lines.append(LinePrimitive(tx0, ty0 + 40, tx1, ty0 + 40, semantic=None, stroke_width=1.0))
    lines.append(LinePrimitive(tx0 + 130, ty0 + 40, tx0 + 130, ty1, semantic=None, stroke_width=1.0))

    texts.append(TextPrimitive(tx0 + 14, ty0 + 27, title, font_size=16.0))
    texts.append(TextPrimitive(tx0 + 14, ty0 + 65, code, font_size=13.0))
    texts.append(TextPrimitive(tx0 + 144, ty0 + 65, "1:100", font_size=13.0))


def _add_grid_and_dimensions(
    lines: list[LinePrimitive],
    circles: list[CirclePrimitive],
    texts: list[TextPrimitive],
    xs: list[float],
    ys: list[float],
    x_spans_mm: list[int],
    y_spans_mm: list[int],
) -> None:
    x_min, x_max = xs[0], xs[-1]
    y_min, y_max = ys[0], ys[-1]
    ext = 56.0
    bubble_r = 14.0

    # Vertical grid lines + bottom bubbles (1, 2, 3, ...)
    for idx, x in enumerate(xs, start=1):
        lines.append(
            LinePrimitive(x, y_min - ext, x, y_max + ext, semantic="grid", stroke_width=1.0, is_dashed=True)
        )
        cy = y_max + ext + bubble_r
        circles.append(CirclePrimitive(x, cy, bubble_r, semantic=None, stroke_width=1.2))
        texts.append(TextPrimitive(x - 4.5, cy + 5.5, str(idx), font_size=14.0))

    # Horizontal grid lines + left bubbles (A, B, C, ...)
    for idx, y in enumerate(ys):
        label = chr(ord("A") + idx)
        lines.append(
            LinePrimitive(x_min - ext, y, x_max + ext, y, semantic="grid", stroke_width=1.0, is_dashed=True)
        )
        cx = x_min - ext - bubble_r
        circles.append(CirclePrimitive(cx, y, bubble_r, semantic=None, stroke_width=1.2))
        texts.append(TextPrimitive(cx - 5.0, y + 5.5, label, font_size=14.0))

    # Horizontal dimension line above building
    dim_y = y_min - 36.0
    lines.append(LinePrimitive(x_min, dim_y, x_max, dim_y, semantic="annotation", stroke_width=1.0))
    for i, x in enumerate(xs):
        lines.append(LinePrimitive(x, dim_y - 6, x, dim_y + 6, semantic="annotation", stroke_width=1.0))
        if i < len(x_spans_mm):
            mid_x = 0.5 * (xs[i] + xs[i + 1])
            texts.append(TextPrimitive(mid_x - 16, dim_y - 6, str(x_spans_mm[i]), font_size=13.0))

    # Overall horizontal dimension
    dim_y2 = y_min - 68.0
    lines.append(LinePrimitive(x_min, dim_y2, x_max, dim_y2, semantic="annotation", stroke_width=1.0))
    lines.append(LinePrimitive(x_min, dim_y2 - 6, x_min, dim_y2 + 6, semantic="annotation", stroke_width=1.0))
    lines.append(LinePrimitive(x_max, dim_y2 - 6, x_max, dim_y2 + 6, semantic="annotation", stroke_width=1.0))
    texts.append(
        TextPrimitive(0.5 * (x_min + x_max) - 20, dim_y2 - 6, str(sum(x_spans_mm)), font_size=13.0)
    )

    # Vertical rotated dimension line on the right
    dim_x = x_max + 36.0
    lines.append(LinePrimitive(dim_x, y_min, dim_x, y_max, semantic="annotation", stroke_width=1.0))
    for i, y in enumerate(ys):
        lines.append(LinePrimitive(dim_x - 6, y, dim_x + 6, y, semantic="annotation", stroke_width=1.0))
        if i < len(y_spans_mm):
            mid_y = 0.5 * (ys[i] + ys[i + 1])
            texts.append(
                TextPrimitive(
                    dim_x - 6,
                    mid_y + 16,
                    str(y_spans_mm[i]),
                    font_size=13.0,
                    rotate_deg=-90.0,
                    rotate_cx=dim_x - 6,
                    rotate_cy=mid_y + 16,
                )
            )


def _add_single_leaf_door(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    hx: float,
    hy: float,
    radius: float,
) -> None:
    """Add single-leaf door hinged at (hx, hy), leaf extending UP, swinging right to (hx+r, hy)."""
    lines.append(
        LinePrimitive(hx, hy, hx, hy - radius, semantic="single_leaf_door", stroke_width=1.5)
    )
    arcs.append(
        ArcPrimitive(
            x1=hx,
            y1=hy - radius,
            rx=radius,
            ry=radius,
            large_arc=0,
            sweep=1,
            x2=hx + radius,
            y2=hy,
            cx=hx,
            cy=hy,
            semantic="single_leaf_door",
            stroke_width=1.2,
        )
    )


def _add_double_leaf_door(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    cx: float,
    y: float,
    half_width: float,
) -> None:
    """Add symmetrical double-leaf door centered at (cx, y) opening upward."""
    lx = cx - half_width
    rx = cx + half_width
    lines.append(
        LinePrimitive(lx, y, lx, y - half_width, semantic="double_leaf_door", stroke_width=1.5)
    )
    arcs.append(
        ArcPrimitive(
            x1=lx,
            y1=y - half_width,
            rx=half_width,
            ry=half_width,
            large_arc=0,
            sweep=1,
            x2=cx,
            y2=y,
            cx=lx,
            cy=y,
            semantic="double_leaf_door",
            stroke_width=1.2,
        )
    )
    lines.append(
        LinePrimitive(rx, y, rx, y - half_width, semantic="double_leaf_door", stroke_width=1.5)
    )
    arcs.append(
        ArcPrimitive(
            x1=cx,
            y1=y,
            rx=half_width,
            ry=half_width,
            large_arc=0,
            sweep=1,
            x2=rx,
            y2=y - half_width,
            cx=rx,
            cy=y,
            semantic="double_leaf_door",
            stroke_width=1.2,
        )
    )


def _add_window_3line(
    lines: list[LinePrimitive],
    x0: float,
    x1: float,
    yc: float,
    half_thick: float = 5.0,
) -> None:
    lines.append(LinePrimitive(x0, yc - half_thick, x1, yc - half_thick, semantic="glass", stroke_width=1.2))
    lines.append(LinePrimitive(x0, yc, x1, yc, semantic="glass", stroke_width=1.0))
    lines.append(LinePrimitive(x0, yc + half_thick, x1, yc + half_thick, semantic="glass", stroke_width=1.2))


def _build_architectural_drawing(problem_id: str, rng: random.Random) -> ReconstructionResult:
    width, height = 1200, 900
    n_x_bays = rng.choice([3, 4])
    x_spans_mm = [rng.choice([3600, 4200, 4500]) for _ in range(n_x_bays)]
    y_spans_mm = [rng.choice([3600, 4200]) for _ in range(2)]

    # Scale grid comfortably into canvas
    avail_w, avail_h = 780.0, 500.0
    scale_x = avail_w / sum(x_spans_mm)
    scale_y = avail_h / sum(y_spans_mm)
    scale = min(scale_x, scale_y)
    xs = [180.0]
    for s in x_spans_mm:
        xs.append(xs[-1] + s * scale)
    ys = [155.0]
    for s in y_spans_mm:
        ys.append(ys[-1] + s * scale)

    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []
    circles: list[CirclePrimitive] = []
    texts: list[TextPrimitive] = []

    _add_frame_and_title_block(
        lines, texts, width, height, f"Floor Plan {problem_id}", f"A-{problem_id}"
    )
    _add_grid_and_dimensions(lines, circles, texts, xs, ys, x_spans_mm, y_spans_mm)

    wt = 6.0  # Wall half-thickness
    x0, x1 = xs[0], xs[-1]
    y0, y1 = ys[0], ys[-1]

    # Outer double-line walls with window openings on top wall and double-leaf door on bottom wall
    win1_a = 0.5 * (xs[0] + xs[1]) - 42.0
    win1_b = 0.5 * (xs[0] + xs[1]) + 42.0
    win2_a = 0.5 * (xs[1] + xs[2]) - 42.0
    win2_b = 0.5 * (xs[1] + xs[2]) + 42.0

    # Top wall segments (leaving window gaps)
    for seg_a, seg_b in [(x0, win1_a), (win1_b, win2_a), (win2_b, x1)]:
        lines.append(LinePrimitive(seg_a, y0 - wt, seg_b, y0 - wt, semantic="wall", stroke_width=2.0))
        lines.append(LinePrimitive(seg_a, y0 + wt, seg_b, y0 + wt, semantic="wall", stroke_width=2.0))
    _add_window_3line(lines, win1_a, win1_b, y0, half_thick=wt)
    _add_window_3line(lines, win2_a, win2_b, y0, half_thick=wt)

    # Bottom wall with double-leaf entrance door
    door_cx = 0.5 * (xs[0] + xs[1])
    door_hw = 34.0
    for seg_a, seg_b in [(x0, door_cx - door_hw), (door_cx + door_hw, x1)]:
        lines.append(LinePrimitive(seg_a, y1 - wt, seg_b, y1 - wt, semantic="wall", stroke_width=2.0))
        lines.append(LinePrimitive(seg_a, y1 + wt, seg_b, y1 + wt, semantic="wall", stroke_width=2.0))
    _add_double_leaf_door(lines, arcs, door_cx, y1, door_hw)

    # Left and right outer double-line walls
    for x in (x0, x1):
        lines.append(LinePrimitive(x - wt, y0, x - wt, y1, semantic="wall", stroke_width=2.0))
        lines.append(LinePrimitive(x + wt, y0, x + wt, y1, semantic="wall", stroke_width=2.0))

    # Interior horizontal wall along ys[1] with single-leaf door opening in bay 1
    in_door_x = xs[0] + 65.0
    in_door_r = 38.0
    for seg_a, seg_b in [(x0, in_door_x), (in_door_x + in_door_r, x1)]:
        lines.append(LinePrimitive(seg_a, ys[1] - 4.0, seg_b, ys[1] - 4.0, semantic="wall", stroke_width=1.6))
        lines.append(LinePrimitive(seg_a, ys[1] + 4.0, seg_b, ys[1] + 4.0, semantic="wall", stroke_width=1.6))
    _add_single_leaf_door(lines, arcs, in_door_x, ys[1], in_door_r)

    # Interior vertical walls
    for ix in xs[1:-1]:
        lines.append(LinePrimitive(ix - 4.0, y0, ix - 4.0, y1, semantic="wall", stroke_width=1.6))
        lines.append(LinePrimitive(ix + 4.0, y0, ix + 4.0, y1, semantic="wall", stroke_width=1.6))

    # Concrete columns at every grid intersection
    col_hw = 10.0
    for x in xs:
        for y in ys:
            _add_rect(lines, x - col_hw, y - col_hw, x + col_hw, y + col_hw, semantic="concrete_column", stroke_width=2.0)

    # Stairs in top-right bay
    st_x0 = xs[-2] + 28.0
    st_x1 = xs[-1] - 28.0
    st_y0 = ys[0] + 24.0
    st_y1 = ys[1] - 24.0
    _add_rect(lines, st_x0, st_y0, st_x1, st_y1, semantic="stairs", stroke_width=1.4)
    n_treads = 8
    for i in range(1, n_treads):
        ty = st_y0 + (st_y1 - st_y0) * (i / n_treads)
        lines.append(LinePrimitive(st_x0, ty, st_x1, ty, semantic="stairs", stroke_width=1.0))

    # Elevator shaft in bottom-right bay with X diagonals
    el_x0 = xs[-2] + 38.0
    el_x1 = xs[-1] - 38.0
    el_y0 = ys[1] + 32.0
    el_y1 = ys[2] - 32.0
    _add_rect(lines, el_x0, el_y0, el_x1, el_y1, semantic="elevator", stroke_width=1.6)
    lines.append(LinePrimitive(el_x0, el_y0, el_x1, el_y1, semantic="elevator", stroke_width=1.2))
    lines.append(LinePrimitive(el_x1, el_y0, el_x0, el_y1, semantic="elevator", stroke_width=1.2))

    # Room labels
    texts.append(TextPrimitive(xs[0] + 55.0, 0.5 * (ys[0] + ys[1]), "OFFICE", font_size=14.0))
    texts.append(TextPrimitive(xs[1] + 55.0, 0.5 * (ys[1] + ys[2]), "LOBBY", font_size=14.0))
    texts.append(TextPrimitive(el_x0 + 18.0, el_y0 - 8.0, "EL", font_size=12.0))

    allowed = tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in STRUCTURAL_ONLY_CLASSES)
    ctx = DrawingContext(
        problem_id=problem_id,
        width=width,
        height=height,
        discipline="architectural",
        allowed_semantics=allowed,
        notes="Architectural floor plan with grid, walls, columns, doors, windows, stairs, elevator.",
    )
    return ReconstructionResult(context=ctx, lines=lines, arcs=arcs, circles=circles, texts=texts)


def _build_structural_drawing(problem_id: str, rng: random.Random) -> ReconstructionResult:
    width, height = 1200, 900
    n_x_bays = rng.choice([3, 4])
    x_spans_mm = [rng.choice([4500, 5000, 5400]) for _ in range(n_x_bays)]
    y_spans_mm = [rng.choice([4200, 4800]) for _ in range(2)]

    avail_w, avail_h = 780.0, 500.0
    scale = min(avail_w / sum(x_spans_mm), avail_h / sum(y_spans_mm))
    xs = [180.0]
    for s in x_spans_mm:
        xs.append(xs[-1] + s * scale)
    ys = [155.0]
    for s in y_spans_mm:
        ys.append(ys[-1] + s * scale)

    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []
    circles: list[CirclePrimitive] = []
    texts: list[TextPrimitive] = []

    _add_frame_and_title_block(
        lines, texts, width, height, f"Framing Plan {problem_id}", f"S-{problem_id}"
    )
    _add_grid_and_dimensions(lines, circles, texts, xs, ys, x_spans_mm, y_spans_mm)

    col_hw = 12.0
    beam_hw = 6.0
    fnd_hw = 30.0
    pile_r = 7.0
    rebar_choices = ["6B25", "4B20", "6Φ25", "8B22"]

    # Foundations + piles + concrete columns at grid intersections
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            _add_rect(lines, x - fnd_hw, y - fnd_hw, x + fnd_hw, y + fnd_hw, semantic="foundation", stroke_width=1.4)
            _add_rect(lines, x - col_hw, y - col_hw, x + col_hw, y + col_hw, semantic="concrete_column", stroke_width=2.0)
            for px in (x - 18.0, x + 18.0):
                for py in (y - 18.0, y + 18.0):
                    circles.append(CirclePrimitive(px, py, pile_r, semantic="pile", stroke_width=1.2))
            if ix == 0 and iy == 0:
                texts.append(TextPrimitive(x + fnd_hw + 5, y + 5, "JC1", font_size=12.0))
            elif ix == 1 and iy == 1:
                texts.append(TextPrimitive(x + fnd_hw + 5, y + 5, "ZH", font_size=12.0))

    # Horizontal concrete beams + labels + rebar callouts
    for iy, y in enumerate(ys):
        for ix in range(len(xs) - 1):
            xa = xs[ix] + col_hw
            xb = xs[ix + 1] - col_hw
            lines.append(LinePrimitive(xa, y - beam_hw, xb, y - beam_hw, semantic="concrete_beam", stroke_width=1.6))
            lines.append(LinePrimitive(xa, y + beam_hw, xb, y + beam_hw, semantic="concrete_beam", stroke_width=1.6))
            mid_x = 0.5 * (xa + xb)
            if iy == 0:
                texts.append(TextPrimitive(mid_x - 18, y - 14, f"KL{ix + 1}", font_size=13.0))
            if iy == 1 and ix == 0:
                lines.append(LinePrimitive(xa + 18, y + 26, xb - 18, y + 26, semantic="rebar", stroke_width=1.8))
                texts.append(TextPrimitive(mid_x - 20, y + 44, rng.choice(rebar_choices), font_size=13.0))

    # Vertical concrete beams
    for ix, x in enumerate(xs):
        for iy in range(len(ys) - 1):
            ya = ys[iy] + col_hw
            yb = ys[iy + 1] - col_hw
            lines.append(LinePrimitive(x - beam_hw, ya, x - beam_hw, yb, semantic="concrete_beam", stroke_width=1.6))
            lines.append(LinePrimitive(x + beam_hw, ya, x + beam_hw, yb, semantic="concrete_beam", stroke_width=1.6))
            if ix == 1 and iy == 0:
                mid_y = 0.5 * (ya + yb)
                texts.append(
                    TextPrimitive(
                        x - 14,
                        mid_y + 14,
                        "KL2",
                        font_size=13.0,
                        rotate_deg=-90.0,
                        rotate_cx=x - 14,
                        rotate_cy=mid_y + 14,
                    )
                )

    allowed = tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in ARCHITECTURAL_ONLY_CLASSES)
    ctx = DrawingContext(
        problem_id=problem_id,
        width=width,
        height=height,
        discipline="structural",
        allowed_semantics=allowed,
        notes="Structural framing plan with grid, columns, beams, foundations, piles, rebar.",
    )
    return ReconstructionResult(context=ctx, lines=lines, arcs=arcs, circles=circles, texts=texts)


def _write_instruction(path: Path, result: ReconstructionResult) -> None:
    ctx = result.context
    classes_str = ", ".join(ctx.allowed_semantics)
    content = (
        f"# Drawing {ctx.problem_id} ({ctx.discipline.title()})\n\n"
        f"Convert `input/drawing.png` ({ctx.width}x{ctx.height}) into a flat canonical SVG "
        f"containing only `<line>`, `<path>` (constant-radius arc), `<circle>`, and `<text>` elements.\n\n"
        f"- Root must declare `xmlns=\"http://www.w3.org/2000/svg\"`, "
        f"`width=\"{ctx.width}\"`, `height=\"{ctx.height}\"`, "
        f"`viewBox=\"0 0 {ctx.width} {ctx.height}\"`.\n"
        f"- Allowed `data-semantic-name` labels: {classes_str}, annotation.\n"
        f"- Discipline notes: {ctx.notes}\n"
    )
    path.write_text(content, encoding="utf-8")


def generate_benchmark_dataset(
    out_dir: Path,
    count: int = 10,
    include_reference: bool = True,
    seed: int = 42,
) -> list[Path]:
    """Generate a synthetic benchmark dataset alternating architectural and structural plans."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for idx in range(1, count + 1):
        problem_id = f"{idx:03d}"
        rng = random.Random(seed * 1009 + idx)
        if idx % 2 == 1:
            result = _build_architectural_drawing(problem_id, rng)
        else:
            result = _build_structural_drawing(problem_id, rng)

        svg_text = write_canonical_svg(result)
        prob_dir = out_dir / problem_id
        input_dir = prob_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)

        render_svg_to_png(svg_text, input_dir / "drawing.png", add_realistic_noise=False)
        _write_instruction(prob_dir / "instruction.md", result)
        if include_reference:
            (prob_dir / "reference.svg").write_text(svg_text, encoding="utf-8")
        created.append(prob_dir)

    return created
