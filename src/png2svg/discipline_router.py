"""Independent architectural and structural evidence for a drawing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from statistics import median
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)

DomainType = Literal["thin_mono_cad", "colorful_or_thick_cad"]
_FULL_SHEET_EDGE = 2500
_THIN_WIDTH = 2.5

# A short zone prefix can be joined to a steel beam code (e.g. XZGL4).
# Keep the left boundary on single-letter codes so LEVEL2 is not a beam.
_BEAM = re.compile(
    r"(?<![A-Z])(?:(?:[A-Z]{1,2})?G\s*[XK]?\s*L|[WD]?K\s*L|KZL|JZL|LL|WL|XL|GG|L|梁)"
    r"\s*[-(]?\s*\d"
    r"|梁平法|框架梁|连梁|钢梁|混凝土梁"
)
_FOUNDATION = re.compile(r"(?<![A-Z])(?:JC|DJ[JP]?|CT|TJ|FD|ZJ|J)\s*[-(]?\s*\d|基础|承台|筏板")
_REBAR = re.compile(
    r"(?:[ΦØФ⌀]|%%131)\s*\d+|\d+\s*[ABCE]\s*\d{1,2}(?!\d)|\d+\s*@\s*\d{2,3}(?!\d)"
    r"|(?<![A-Z0-9])[ABCE]\s*\d{1,2}\s*@\s*\d{2,3}(?!\d)"
)
_ROOM = re.compile(r"卧室|客厅|卫生间|厨房|阳台|起居室|办公室|\b(?:BEDROOM|KITCHEN|BATHROOM|WC)\b")
_CJK_ROOM = re.compile(r"[\u3400-\u9fff]")
_STRUCT_TITLE = re.compile(r"结构平面|梁平法|柱平法|配筋图|基础平面|结构改造|改造平面图")
_ARCH_TITLE = re.compile(
    r"建筑(?:平面|设计|施工)|建筑图|户型|房型|楼层平面|建筑方案|"
    r"ARCHITECT(?:URAL)?\s+(?:PLAN|DRAWING)|FLOOR\s+PLAN"
)
_ARCH_FUNCTION = re.compile(
    r"餐厅|书房|门厅|玄关|储藏|衣帽|设备间|走廊|大厅|会议室|车库|商铺|客房|厕所|"
    r"\b(?:LIVING|DINING|OFFICE|CORRIDOR|GARAGE|ROOM|TOILET|LOBBY)\b"
)
_ELEVATION_SECTION = re.compile(
    r"标高|剖面|立面|详图|大样|SECTION|ELEVATION|DETAIL|(?:^|[^A-Z])EL\s*[-+]?\d|[▲△▽▼]"
)

# Evidence is intentionally accepted under a small set of spelling variants.
# Callers in the pipeline use different names for detector summaries, while a
# profile is a public, low-level contract and must remain useful to all of them.
_EVIDENCE_ALIASES: dict[str, tuple[str, ...]] = {
    "architectural": (
        "architectural",
        "architecture",
        "arch_evidence",
        "architectural_evidence",
        "arch_score",
    ),
    "structural": (
        "structural",
        "structure",
        "struct_evidence",
        "structural_evidence",
        "struct_score",
    ),
    "doors": (
        "door",
        "doors",
        "door_count",
        "physical_door_count",
        "physical_doors",
        "verified_door_count",
        "door_evidence",
    ),
    "rooms": (
        "room",
        "rooms",
        "room_count",
        "room_names",
        "room_name_count",
        "room_labels",
        "room_name_evidence",
    ),
    "architectural_probe": (
        "architectural_probe",
        "architecture_probe",
        "arch_probe",
        "arch_probe_evidence",
    ),
    "stairs": (
        "stair",
        "stairs",
        "stair_probe",
        "stairs_probe",
        "stair_evidence",
        "stairs_evidence",
        "stairs_probe_evidence",
    ),
    "elevator": (
        "elevator",
        "lift",
        "elevator_probe",
        "lift_probe",
        "elevator_probe_evidence",
        "elevator_evidence",
    ),
    "plumbing": (
        "plumbing",
        "plumbing_probe",
        "fixture",
        "fixtures",
        "plumbing_fixture",
        "plumbing_probe_evidence",
        "sink",
        "toilet",
        "urinal",
        "bathtub",
        "squat_toilet",
        "drain",
    ),
    "furniture": (
        "furniture",
        "furniture_probe",
        "furniture_probe_evidence",
        "table",
        "chair",
        "sofa",
    ),
    "bed": ("bed", "beds", "bed_probe", "bed_evidence", "bed_probe_evidence"),
    "parking": (
        "parking",
        "parking_space",
        "parking_probe",
        "parking_probe_evidence",
        "car_park",
    ),
    "elevation_section": (
        "elevation",
        "section",
        "elevation_section",
        "elevation_probe",
        "section_probe",
        "elevation_triangle",
        "section_symbol",
    ),
    "architectural_title": (
        "architectural_title",
        "architecture_title",
        "arch_title",
        "title_architectural",
        "architectural_title_evidence",
    ),
    "room_enclosure": ("room_enclosure", "enclosure", "enclosed_rooms", "room_boundary"),
    "beam_labels": (
        "beam",
        "beams",
        "beam_label",
        "beam_labels",
        "beam_count",
        "beam_label_count",
        "beam_callouts",
    ),
    "foundation_labels": (
        "foundation",
        "foundations",
        "foundation_label",
        "foundation_labels",
        "foundation_count",
        "foundation_callouts",
    ),
    "rebar_labels": (
        "rebar",
        "reinforcement",
        "rebar_label",
        "rebar_labels",
        "rebar_count",
        "rebar_spec_count",
        "rebar_callouts",
    ),
    "parallel_beam_pairs": (
        "parallel_beam_pair",
        "parallel_beam_pairs",
        "beam_pair",
        "beam_pairs",
        "independent_beam_pairs",
        "independent_parallel_beam_pairs",
        "parallel_pairs",
        "beam_pair_count",
        "parallel_beam_pair_evidence",
    ),
    "beam_nodes": (
        "beam_node",
        "beam_nodes",
        "beam_node_count",
        "structural_node",
        "structural_nodes",
        "node_count",
        "nodes",
        "node_evidence",
    ),
    "structural_title": (
        "structural_title",
        "structure_title",
        "struct_title",
        "title_structural",
        "structural_title_evidence",
    ),
    "structural_probe": (
        "structural_probe",
        "structure_probe",
        "struct_probe",
        "structural_probe_evidence",
    ),
}


@dataclass(frozen=True)
class DrawingProfile:
    domain_type: DomainType
    arch_evidence: float
    struct_evidence: float
    beam_label_count: int
    foundation_label_count: int
    rebar_spec_count: int
    has_room_enclosure: bool
    is_full_sheet: bool
    verified_door_count: int = 0
    structural_mode: bool = False
    mode: Literal["architectural", "structural", "hybrid"] = "architectural"
    mode_confidence: float = 0.0
    evidence_flags: tuple[str, ...] = ()


def _median_ink_run(ink: np.ndarray) -> float:
    """Measure transverse stroke runs in both directions at native resolution."""
    runs = []
    for view in (ink, ink.T):
        # Subsample scan lines, never pixels along a scan line. Padding keeps
        # edge strokes paired and prevents runs wrapping into the next row.
        rows = view[:: max(1, len(view) // 512)]
        edges = np.flatnonzero(np.diff(rows, axis=1, prepend=False, append=False))
        runs.append(edges[1::2] - edges[::2])
    widths = np.concatenate(runs)
    return float(np.median(widths)) if widths.size else 0.0


def infer_domain_type(
    width: int,
    height: int,
    *,
    primitives: Iterable[LinePrimitive | ArcPrimitive | CirclePrimitive] = (),
    artifacts: PreprocessArtifacts | None = None,
    rgb: np.ndarray | None = None,
) -> DomainType:
    """Share the same scale, color and stroke criteria with the neural entry point."""
    if max(width, height) < _FULL_SHEET_EDGE:
        return "colorful_or_thick_cad"

    if artifacts is not None:
        for layer, mask in artifacts.color_layer_masks.items():
            if layer != "gray_dark" and np.any(mask):
                return "colorful_or_thick_cad"
        if rgb is None:
            rgb = artifacts.rgb

    if rgb is not None:
        # Some colors (e.g. yellow) have no dedicated preprocessing layer.
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        if np.any(chroma > 30):
            return "colorful_or_thick_cad"

    widths = [p.ink_width if p.ink_width is not None else p.stroke_width for p in primitives]
    if widths:
        ink_width = median(widths)
    elif artifacts is not None and artifacts.ink_mask is not None:
        ink_width = _median_ink_run(np.asarray(artifacts.ink_mask, dtype=bool))
    elif rgb is not None:
        # Channels are effectively equal here. Support either background polarity.
        ink = rgb[..., 0] < 128
        if np.count_nonzero(ink) > ink.size // 2:
            ink = ~ink
        ink_width = _median_ink_run(ink)
    else:
        # Without geometry or pixels there is no evidence of thick strokes.
        ink_width = 0.0
    return "thin_mono_cad" if ink_width <= _THIN_WIDTH else "colorful_or_thick_cad"


def _has_room_enclosure(lines: Sequence[LinePrimitive], width: int, height: int) -> bool:
    """Look for bounded room-sized free space, excluding frames and narrow wall gaps."""
    if len(lines) < 3:
        return False
    scale = min(1.0, 1024 / max(width, height))
    size = (round(width * scale) + 5, round(height * scale) + 5)
    canvas = Image.new("L", size, 1)
    draw = ImageDraw.Draw(canvas)
    for line in lines:
        if line.is_dashed or line.semantic in {"annotation", "grid"}:
            continue
        draw.line(
            (line.x1 * scale + 2, line.y1 * scale + 2, line.x2 * scale + 2, line.y2 * scale + 2),
            fill=0,
            width=2,
        )
    labels, count = ndimage.label(np.asarray(canvas))
    if count < 2:
        return False
    areas = np.bincount(labels.ravel())
    min_span = max(32 * scale, 0.02 * max(size))
    for index, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        if index == labels[0, 0]:
            continue
        h, w = rows.stop - rows.start, cols.stop - cols.start
        if min(h, w) >= min_span and 0.3 * h * w <= areas[index] <= 0.75 * labels.size:
            return True
    return False


def _normalise_evidence_key(key: object) -> str:
    """Make detector-summary keys comparable without changing their meaning."""
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().casefold()).strip("_")


def _evidence_values(evidence: Mapping[str, float] | None, name: str) -> list[float]:
    if evidence is None:
        return []
    aliases = {_normalise_evidence_key(alias) for alias in _EVIDENCE_ALIASES[name]}
    values: list[float] = []
    for key, raw in evidence.items():
        if _normalise_evidence_key(key) not in aliases:
            continue
        if isinstance(raw, bool):
            value = float(raw)
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"evidence[{key!r}] must be a finite number") from exc
        if not np.isfinite(value):
            raise ValueError(f"evidence[{key!r}] must be a finite number")
        values.append(value)
    return values


def _evidence_score(evidence: Mapping[str, float] | None, name: str) -> float:
    """Return the strongest direct score, with counts saturating at one."""
    return min(1.0, max((max(0.0, value) for value in _evidence_values(evidence, name)), default=0.0))


def _evidence_count(evidence: Mapping[str, float] | None, name: str) -> float:
    """Return a count-like cue while still accepting detector probabilities."""
    values = _evidence_values(evidence, name)
    if not values:
        return 0.0
    return max(0.0, max(values))


def _line_length(line: LinePrimitive) -> float:
    return float(np.hypot(line.x2 - line.x1, line.y2 - line.y1))


def _parallel_beam_pairs(lines: Sequence[LinePrimitive]) -> int:
    """Count independent, long, parallel rails with a shared projected span.

    This is deliberately a conservative geometric cue. A rectangle can have
    parallel sides, but its short sides do not form a repeated beam pair and
    are excluded by the length and overlap requirements below.
    """
    candidates = [(index, line, _line_length(line)) for index, line in enumerate(lines)]
    candidates = [item for item in candidates if item[2] >= 18.0 and not item[1].is_dashed]
    if len(candidates) > 1500:
        candidates = sorted(candidates, key=lambda item: item[2], reverse=True)[:1500]
    pairs = 0
    for left, (index, first, first_length) in enumerate(candidates):
        ux = (first.x2 - first.x1) / first_length
        uy = (first.y2 - first.y1) / first_length
        for other_index, second, second_length in candidates[left + 1 :]:
            if other_index == index:
                continue
            dot = abs(ux * (second.x2 - second.x1) / second_length + uy * (second.y2 - second.y1) / second_length)
            if dot < 0.9986:
                continue
            dx, dy = second.x1 - first.x1, second.y1 - first.y1
            gap = abs(dx * uy - dy * ux)
            if gap < 3.5 or gap > 95.0:
                continue
            first_projection = [
                0.0,
                (second.x1 - first.x1) * ux + (second.y1 - first.y1) * uy,
                (second.x2 - first.x1) * ux + (second.y2 - first.y1) * uy,
            ]
            lo = max(0.0, min(first_projection[1:]))
            hi = min(first_length, max(first_projection[1:]))
            overlap = hi - lo
            if overlap >= 0.7 * min(first_length, second_length) and overlap >= 2.5 * gap:
                pairs += 1
                if pairs >= 8:
                    return pairs
    return pairs


def _beam_nodes(lines: Sequence[LinePrimitive]) -> int:
    """Count endpoint-to-line junctions as a weak structural topology cue."""
    segments = [(line, _line_length(line)) for line in lines]
    segments = [(line, length) for line, length in segments if length >= 18.0 and not line.is_dashed]
    if len(segments) > 1500:
        segments = sorted(segments, key=lambda item: item[1], reverse=True)[:1500]
    nodes: set[tuple[int, int]] = set()
    for i, (line, length) in enumerate(segments):
        for x, y in ((line.x1, line.y1), (line.x2, line.y2)):
            for j, (other, other_length) in enumerate(segments):
                if i == j:
                    continue
                ox, oy = other.x2 - other.x1, other.y2 - other.y1
                t = ((x - other.x1) * ox + (y - other.y1) * oy) / (other_length * other_length)
                if 0.08 <= t <= 0.92:
                    distance = abs((x - other.x1) * oy - (y - other.y1) * ox) / other_length
                    if distance <= 4.0:
                        nodes.add((round(x), round(y)))
                        if len(nodes) >= 8:
                            return len(nodes)
                        break
    return len(nodes)


def _count_from_text(values: Sequence[int], evidence: Mapping[str, float] | None, name: str) -> int:
    """Merge observed counts with optional detector counts without double-counting."""
    observed = max(values, default=0)
    supplied = _evidence_count(evidence, name)
    return max(observed, int(round(supplied)))


def profile_drawing(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    context: DrawingContext,
    artifacts: PreprocessArtifacts | None = None,
    verified_door_count: int = 0,
    evidence: Mapping[str, float] | None = None,
) -> DrawingProfile:
    """Build a joint architectural/structural profile without mutating inputs.

    ``evidence`` contains optional detector summaries. It is additive to cues
    observed here, so older callers that do not provide it retain the same
    profile fields and receive a deterministic geometric/text-only decision.
    Scores are evidence strengths, not calibrated probabilities.
    """
    if verified_door_count < 0:
        raise ValueError("verified_door_count must be nonnegative")
    width, height = context.width, context.height
    domain = infer_domain_type(
        width, height, primitives=chain(lines, arcs, circles), artifacts=artifacts
    )
    tokens = [unicodedata.normalize("NFKC", t.content).upper().replace("−", "-") for t in texts]
    # A member callout can include its reinforcement. Count that run only
    # once towards the full-sheet threshold, even if it matches both cues.
    beam_tokens = {i for i, token in enumerate(tokens) if _BEAM.search(token)}
    rebar_tokens = {i for i, token in enumerate(tokens) if _REBAR.search(token)}
    foundation_tokens = {i for i, token in enumerate(tokens) if _FOUNDATION.search(token)}
    beams = _count_from_text([len(beam_tokens)], evidence, "beam_labels")
    rebar = _count_from_text([len(rebar_tokens)], evidence, "rebar_labels")
    foundations = _count_from_text([len(foundation_tokens)], evidence, "foundation_labels")
    rooms = _count_from_text(
        [sum(bool(_ROOM.search(token)) for token in tokens)], evidence, "rooms"
    )
    room_tokens = [token for token in tokens if _ROOM.search(token)]
    has_cjk_room_word = any(_CJK_ROOM.search(token) for token in room_tokens)
    function_words = sum(bool(_ARCH_FUNCTION.search(token)) for token in tokens)
    full_sheet = max(width, height) >= _FULL_SHEET_EDGE
    discipline = (context.discipline or "").strip().lower()
    enclosed = _has_room_enclosure(lines, width, height)
    parallel_pairs = int(
        max(_parallel_beam_pairs(lines), round(_evidence_count(evidence, "parallel_beam_pairs")))
    )
    beam_nodes = int(max(_beam_nodes(lines), round(_evidence_count(evidence, "beam_nodes"))))

    structural_title = any(_STRUCT_TITLE.search(token) for token in tokens) or bool(
        _evidence_score(evidence, "structural_title")
    )
    architectural_title = any(_ARCH_TITLE.search(token) for token in tokens) or bool(
        _evidence_score(evidence, "architectural_title")
    )
    elevation_section = any(_ELEVATION_SECTION.search(token) for token in tokens) or bool(
        _evidence_score(evidence, "elevation_section")
    )

    # Detector summaries are independent probes. Their individual weights are
    # intentionally modest, while several agreeing probes accumulate.
    probe_values = {
        name: _evidence_score(evidence, name)
        for name in ("stairs", "elevator", "plumbing", "furniture", "bed", "parking")
    }
    architectural_probe = min(
        1.0,
        _evidence_score(evidence, "architectural_probe")
        + 0.20 * sum(value > 0.0 for value in probe_values.values()),
    )
    structural_probe = _evidence_score(evidence, "structural_probe")
    if structural_probe == 0.0:
        structural_probe = min(
            1.0,
            0.25 * sum(
                _evidence_score(evidence, name) > 0.0
                for name in ("beam_labels", "foundation_labels", "rebar_labels")
            ),
        )

    # Physical doors are meaningful architectural evidence, but a few stray
    # detections on a dense framing sheet should not outweigh independent
    # structural callouts. Four verified doors saturate the door cue.
    door_score = min(1.0, verified_door_count / 4.0)
    supplied_doors = _evidence_values(evidence, "doors")
    if supplied_doors:
        supplied_door = max(0.0, max(supplied_doors))
        supplied_door = supplied_door / 4.0 if supplied_door > 1.0 else supplied_door
        door_score = max(door_score, min(1.0, supplied_door))
    room_score = min(1.0, rooms / 2.0)
    function_score = min(1.0, function_words / 2.0)
    enclosure_score = max(float(enclosed), _evidence_score(evidence, "room_enclosure"))
    probe_contribution = 0.16 * architectural_probe
    elevation_contribution = 0.10 * float(elevation_section)
    enclosure_contribution = 0.22 * enclosure_score
    arch = (
        0.28 * door_score
        + 0.24 * room_score
        + 0.10 * function_score
        + probe_contribution
        + elevation_contribution
        + 0.20 * float(architectural_title)
        + enclosure_contribution
        + 0.22 * float(discipline == "architectural")
        + 0.12 * _evidence_score(evidence, "architectural")
    )

    structural_token_count = len(beam_tokens | rebar_tokens | foundation_tokens)
    supplied_structural_count = sum(
        _evidence_count(evidence, name)
        for name in ("beam_labels", "foundation_labels", "rebar_labels")
    )
    structural_token_count = max(structural_token_count, int(round(supplied_structural_count)))
    structural_density = min(1.0, structural_token_count / 4.0)
    struct = min(
        1.0,
        0.25 * min(1.0, beams / 4.0)
        + 0.22 * min(1.0, foundations / 2.0)
        + 0.22 * min(1.0, rebar / 3.0)
        + 0.20 * structural_density
        + 0.25 * min(1.0, parallel_pairs / 2.0)
        + 0.15 * min(1.0, beam_nodes / 4.0)
        + 0.22 * float(structural_title)
        + 0.25 * float(discipline in {"structural", "structure", "struct"})
        + 0.20 * structural_probe
        + 0.12 * _evidence_score(evidence, "structural"),
    )
    direct_architectural = _evidence_score(evidence, "architectural")
    direct_structural = _evidence_score(evidence, "structural")
    struct = max(struct, direct_structural)
    explicit_structural = discipline in {"structural", "structure", "struct"}
    if explicit_structural:
        # The instruction is itself a structural detector result. Keep the
        # historical explicit-discipline route usable even before OCR labels
        # or primitive geometry are available.
        struct = max(struct, 0.50)

    # An architectural key cue is deliberately separate from its aggregate
    # score. Room/function names, enclosure, title, and detector probes are
    # strong keys. A small number of doors alone remains weak enough to allow
    # the legacy framing-sheet route, while four doors form a clear key cue.
    supplied_door_count = int(round(max(supplied_doors))) if supplied_doors and max(supplied_doors) > 1.0 else 0
    door_observation_count = max(verified_door_count, supplied_door_count)
    door_key = 1.0 if door_observation_count >= 4 else 0.10 * door_observation_count
    if rooms >= 2 or has_cjk_room_word or (rooms >= 1 and door_observation_count >= 1):
        room_key = 0.60
    elif rooms >= 1 and door_observation_count == 0 and not has_cjk_room_word:
        room_key = 0.35
    else:
        room_key = 0.0
    door_threshold = 6 if structural_token_count >= 12 else 2
    strong_arch_text_or_door = bool(
        door_observation_count >= door_threshold
        or room_key >= 0.56
        or function_words > 0
        or architectural_title
    )

    # The margin is explicit so callers and future tuning can reason about why
    # a sheet crossed into structural mode. Hybrid is retained whenever both
    # disciplines have substantial support or the winner is close.
    margin = 0.18
    structural_signal_count = structural_token_count + parallel_pairs
    evidence_structural_present = bool(
        direct_structural >= 0.42
        or structural_probe >= 0.42
        or supplied_structural_count > 0.0
        or parallel_pairs > 0
        or beam_nodes > 0
    )
    structural_ready = (
        (full_sheet or explicit_structural or evidence_structural_present)
        and (
            structural_signal_count >= 4
            or (parallel_pairs >= 1 and beam_nodes >= 2)
            or (structural_title and structural_signal_count >= 3)
            or direct_structural >= 0.42
            or explicit_structural
        )
        and struct >= 0.42
    )
    explicit_structural_sheet = bool(
        structural_ready
        and not strong_arch_text_or_door
        and (structural_token_count >= 4 or structural_title or explicit_structural)
    )
    has_arch_text_or_door = bool(
        door_observation_count > 0
        or rooms > 0
        or function_words > 0
        or architectural_title
    )
    architectural_probe_key = (
        min(architectural_probe, 0.45)
        if structural_ready and not has_arch_text_or_door
        else architectural_probe
    )
    geometry_key = max(architectural_probe_key, float(elevation_section), enclosure_score)
    if explicit_structural_sheet:
        # Framing grids can enclose bays and carry elevations or detail labels.
        # On dense framing sheets with no room/function/title cues, a handful of
        # stray door matches should not override the structural label density.
        geometry_key = min(geometry_key, 0.35)
        geometry_contribution = probe_contribution + elevation_contribution + enclosure_contribution
        arch -= max(0.0, geometry_contribution - 0.12)
        if structural_token_count >= 12 and door_observation_count < 6:
            door_key = min(door_key, 0.35)
            arch -= max(0.0, 0.28 * door_score - 0.08)
    arch = max(0.0, min(1.0, arch))
    arch = max(arch, direct_architectural)
    architectural_key = max(
        door_key,
        room_key,
        0.5 if function_words else 0.0,
        geometry_key,
        float(architectural_title),
        direct_architectural,
    )
    architectural_present = arch >= 0.18 or architectural_key > 0.0
    # A small number of verified doors is often a stray architectural match
    # on a framing sheet. Preserve that distinction from a dense, doorless
    # framing sheet by retaining hybrid mode until the structural evidence is
    # independently dense or has a structural title.
    door_mixed = bool(
        verified_door_count and structural_token_count < 12 and not structural_title and not explicit_structural
    )
    if structural_ready and not door_mixed and struct - arch >= margin and architectural_key < 0.56:
        mode: Literal["architectural", "structural", "hybrid"] = "structural"
    elif structural_ready and architectural_present and (
        abs(struct - arch) <= margin
        or (struct >= 0.45 and arch >= 0.45)
        or (struct >= 0.42 and architectural_key >= 0.56)
    ):
        mode = "hybrid"
    else:
        mode = "architectural"

    evidence_flags: set[str] = set()
    if verified_door_count or supplied_doors:
        evidence_flags.add("door_count")
    if rooms:
        evidence_flags.add("room_names")
    if function_words:
        evidence_flags.add("architectural_function")
    if architectural_probe:
        evidence_flags.add("architectural_probe")
    for name, value in probe_values.items():
        if value:
            evidence_flags.add(f"{name}_probe")
    if elevation_section:
        evidence_flags.add("elevation_section")
    if architectural_title:
        evidence_flags.add("architectural_title")
    if enclosure_score:
        evidence_flags.add("room_enclosure")
    if beams:
        evidence_flags.add("beam_labels")
    if foundations:
        evidence_flags.add("foundation_labels")
    if rebar:
        evidence_flags.add("rebar_labels")
    if parallel_pairs:
        evidence_flags.add("parallel_beam_pairs")
    if beam_nodes:
        evidence_flags.add("beam_nodes")
    if structural_title:
        evidence_flags.add("structural_title")
    if structural_probe:
        evidence_flags.add("structural_probe")

    if mode == "hybrid":
        mode_confidence = min(1.0, min(arch, struct) + 0.5 * (1.0 - abs(struct - arch)))
    else:
        winner, loser = (arch, struct) if mode == "architectural" else (struct, arch)
        mode_confidence = max(0.0, min(1.0, winner * 0.65 + (winner - loser) * 0.35))
    return DrawingProfile(
        domain_type=domain,
        arch_evidence=arch,
        struct_evidence=struct,
        beam_label_count=beams,
        foundation_label_count=foundations,
        rebar_spec_count=rebar,
        has_room_enclosure=enclosed,
        is_full_sheet=full_sheet,
        verified_door_count=verified_door_count,
        structural_mode=mode == "structural",
        mode=mode,
        mode_confidence=mode_confidence,
        evidence_flags=tuple(sorted(evidence_flags)),
    )
