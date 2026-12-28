"""Unit tests for precision-first semantics classifier and intranet VLM adapter."""

from __future__ import annotations

import json

import httpx
import numpy as np

from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    STRUCTURAL_ONLY_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    IntranetVLMConfig,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.semantics import classify_semantics
from png2svg.vlm_adapter import IntranetVLMClient


def _rect_lines(x0: float, y0: float, x1: float, y1: float) -> list[LinePrimitive]:
    return [
        LinePrimitive(x0, y0, x1, y0),
        LinePrimitive(x1, y0, x1, y1),
        LinePrimitive(x1, y1, x0, y1),
        LinePrimitive(x0, y1, x0, y0),
    ]


def test_architectural_drawing_precision_and_recall() -> None:
    ctx = DrawingContext(
        problem_id="arch_01",
        width=1000,
        height=800,
        discipline="architectural",
    )
    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []
    circles: list[CirclePrimitive] = []
    texts: list[TextPrimitive] = []

    # Outer double-border frame (should stay None!)
    frame_start = len(lines)
    lines.extend(_rect_lines(20, 20, 980, 780))
    lines.extend(_rect_lines(30, 30, 970, 770))
    frame_end = len(lines)

    # Bottom-right title block grid inside [650..1000, 624..800] (should stay None!)
    tb_start = len(lines)
    lines.extend(_rect_lines(700, 660, 960, 760))
    lines.append(LinePrimitive(700, 710, 960, 710))
    lines.append(LinePrimitive(820, 660, 820, 760))
    tb_end = len(lines)

    # Grid axis circles + long lines (vertical x=200 labeled "1", horizontal y=200 labeled "A")
    circles.append(CirclePrimitive(200, 80, 14))
    texts.append(TextPrimitive(200, 80, "1", 12))
    grid_v_idx = len(lines)
    lines.append(LinePrimitive(200, 94, 200, 620, is_dashed=True))

    circles.append(CirclePrimitive(80, 200, 14))
    texts.append(TextPrimitive(80, 200, "A", 12))
    grid_h_idx = len(lines)
    lines.append(LinePrimitive(94, 200, 760, 200, is_dashed=True))

    # Concrete column box at grid intersection (200, 200)
    col_start = len(lines)
    lines.extend(_rect_lines(186, 186, 214, 214))
    col_end = len(lines)

    # Double-line horizontal wall (spacing 16px, len 220px)
    wall_start = len(lines)
    lines.append(LinePrimitive(220, 192, 440, 192))
    lines.append(LinePrimitive(220, 208, 440, 208))
    wall_end = len(lines)

    # Glass window 3-line pack (spacing 4px, len 80px)
    glass_start = len(lines)
    lines.append(LinePrimitive(460, 196, 540, 196))
    lines.append(LinePrimitive(460, 200, 540, 200))
    lines.append(LinePrimitive(460, 204, 540, 204))
    glass_end = len(lines)

    # Single-leaf door (arc r=50 centered at (260, 360) from (310, 360) to (260, 310)) + leaf
    s_arc_idx = len(arcs)
    arcs.append(ArcPrimitive(310, 360, 50, 50, large_arc=0, sweep=0, x2=260, y2=310, cx=260, cy=360))
    s_leaf_idx = len(lines)
    lines.append(LinePrimitive(260, 360, 260, 310))

    # Double-leaf door (two mirror 90-deg arcs r=45 meeting at midpoint (500, 360))
    d_arc1 = len(arcs)
    arcs.append(ArcPrimitive(500, 360, 45, 45, large_arc=0, sweep=0, x2=455, y2=315, cx=455, cy=360))
    d_leaf1 = len(lines)
    lines.append(LinePrimitive(455, 360, 455, 315))
    d_arc2 = len(arcs)
    arcs.append(ArcPrimitive(545, 315, 45, 45, large_arc=0, sweep=0, x2=500, y2=360, cx=545, cy=360))
    d_leaf2 = len(lines)
    lines.append(LinePrimitive(545, 360, 545, 315))

    # Stairs (6 parallel uniformly-spaced treads + 2 perpendicular stringers)
    stair_start = len(lines)
    for k in range(6):
        y = 440 + k * 14
        lines.append(LinePrimitive(160, y, 240, y))
    lines.append(LinePrimitive(160, 440, 160, 510))
    lines.append(LinePrimitive(240, 440, 240, 510))
    stair_end = len(lines)

    # Elevator shaft (closed 80x80 box with X diagonals)
    elev_start = len(lines)
    lines.extend(_rect_lines(640, 420, 720, 500))
    lines.append(LinePrimitive(640, 420, 720, 500))
    lines.append(LinePrimitive(720, 420, 640, 500))
    elev_end = len(lines)

    # Numeric dimension line + 45-degree ticks
    dim_line_idx = len(lines)
    lines.append(LinePrimitive(220, 145, 440, 145))
    tick1_idx = len(lines)
    lines.append(LinePrimitive(216, 149, 224, 141))
    tick2_idx = len(lines)
    lines.append(LinePrimitive(436, 149, 444, 141))
    texts.append(TextPrimitive(320, 138, "3600", 11))

    out_lines, out_arcs, out_circles = classify_semantics(lines, arcs, circles, texts, ctx)

    # Frame & title block MUST stay None
    for i in range(frame_start, frame_end):
        assert out_lines[i].semantic is None, f"frame line {i} got {out_lines[i].semantic}"
    for i in range(tb_start, tb_end):
        assert out_lines[i].semantic is None, f"title block line {i} got {out_lines[i].semantic}"

    # Grid
    assert all(c.semantic == "grid" for c in out_circles)
    assert out_lines[grid_v_idx].semantic == "grid"
    assert out_lines[grid_h_idx].semantic == "grid"

    # Concrete column
    assert all(out_lines[i].semantic == "concrete_column" for i in range(col_start, col_end))

    # Wall
    assert all(out_lines[i].semantic == "wall" for i in range(wall_start, wall_end))

    # Glass
    assert all(out_lines[i].semantic == "glass" for i in range(glass_start, glass_end))

    # Doors
    assert out_arcs[s_arc_idx].semantic == "single_leaf_door"
    assert out_lines[s_leaf_idx].semantic == "single_leaf_door"
    assert out_arcs[d_arc1].semantic == "double_leaf_door"
    assert out_arcs[d_arc2].semantic == "double_leaf_door"
    assert out_lines[d_leaf1].semantic == "double_leaf_door"
    assert out_lines[d_leaf2].semantic == "double_leaf_door"

    # Stairs
    assert all(out_lines[i].semantic == "stairs" for i in range(stair_start, stair_end))

    # Elevator
    assert all(out_lines[i].semantic == "elevator" for i in range(elev_start, elev_end))

    # Dimension annotation + ticks
    assert out_lines[dim_line_idx].semantic == "annotation"
    assert out_lines[tick1_idx].semantic == "annotation"
    assert out_lines[tick2_idx].semantic == "annotation"

    # ZERO structural-only classes predicted on architectural drawing!
    predicted = {
        p.semantic
        for p in (*out_lines, *out_arcs, *out_circles)
        if p.semantic is not None
    }
    assert predicted.isdisjoint(STRUCTURAL_ONLY_CLASSES)


def test_structural_drawing_precision_and_discipline_gate() -> None:
    ctx = DrawingContext(
        problem_id="struct_01",
        width=1000,
        height=800,
        discipline="structural",
    )
    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []
    circles: list[CirclePrimitive] = []
    texts: list[TextPrimitive] = []

    # Outer frame (None)
    lines.extend(_rect_lines(15, 15, 985, 785))

    # Grid lines & axis circle
    circles.append(CirclePrimitive(200, 90, 14))
    texts.append(TextPrimitive(200, 90, "1", 12))
    grid_v = len(lines)
    lines.append(LinePrimitive(200, 104, 200, 650, is_dashed=True))

    circles.append(CirclePrimitive(90, 300, 14))
    texts.append(TextPrimitive(90, 300, "A", 12))
    grid_h = len(lines)
    lines.append(LinePrimitive(104, 300, 820, 300, is_dashed=True))

    # Concrete column box at (200, 300)
    col_start = len(lines)
    lines.extend(_rect_lines(185, 285, 215, 315))
    col_end = len(lines)

    # Foundation pad around column labeled JC1
    fdn_start = len(lines)
    lines.extend(_rect_lines(145, 245, 255, 355))
    fdn_end = len(lines)
    texts.append(TextPrimitive(150, 238, "JC1", 11))

    # Pile circles inside foundation labeled ZH
    pile_idx1 = len(circles)
    circles.append(CirclePrimitive(165, 265, 12))
    pile_idx2 = len(circles)
    circles.append(CirclePrimitive(235, 335, 12))
    texts.append(TextPrimitive(240, 365, "ZH1", 11))

    # Concrete beam double line labeled KL1
    beam_start = len(lines)
    lines.append(LinePrimitive(260, 290, 560, 290))
    lines.append(LinePrimitive(260, 310, 560, 310))
    beam_end = len(lines)
    texts.append(TextPrimitive(400, 282, "KL1", 11))

    # Rebar bar + callout 6B25
    rebar_idx = len(lines)
    lines.append(LinePrimitive(300, 500, 480, 500, stroke_width=2.4))
    texts.append(TextPrimitive(360, 488, "6B25", 11))

    out_lines, out_arcs, out_circles = classify_semantics(lines, arcs, circles, texts, ctx)

    assert out_lines[grid_v].semantic == "grid"
    assert out_lines[grid_h].semantic == "grid"
    assert out_circles[0].semantic == "grid"
    assert out_circles[1].semantic == "grid"

    assert all(out_lines[i].semantic == "concrete_column" for i in range(col_start, col_end))
    assert all(out_lines[i].semantic == "foundation" for i in range(fdn_start, fdn_end))
    assert out_circles[pile_idx1].semantic == "pile"
    assert out_circles[pile_idx2].semantic == "pile"
    assert all(out_lines[i].semantic == "concrete_beam" for i in range(beam_start, beam_end))
    assert out_lines[rebar_idx].semantic == "rebar"

    # ZERO architectural-only classes predicted on structural drawing!
    predicted = {
        p.semantic
        for p in (*out_lines, *out_arcs, *out_circles)
        if p.semantic is not None
    }
    assert predicted.isdisjoint(ARCHITECTURAL_ONLY_CLASSES)


def test_vlm_adapter_disabled_and_mock_transport() -> None:
    ctx = DrawingContext(
        problem_id="vlm_test",
        width=200,
        height=200,
        discipline="architectural",
        allowed_semantics=("wall", "toilet", "grid"),
    )

    # Disabled mode returns {} immediately.
    disabled_client = IntranetVLMClient(IntranetVLMConfig(enabled=False, api_base=""))
    assert not disabled_client.is_available()
    assert disabled_client.refine_semantics(None, ctx, [{"index": 1, "kind": "line"}]) == {}

    # Mock transport returning mix of valid, disallowed, and unknown class names.
    captured_payload: dict = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:8000/v1/chat/completions"
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        reply = {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"1": "toilet", "2": "rebar", "3": "not_a_class", "4": "annotation"}\n```'
                    }
                }
            ]
        }
        return httpx.Response(200, json=reply)

    cfg = IntranetVLMConfig(
        enabled=True,
        api_base="http://127.0.0.1:8000/v1",
        api_key="dummy-local-token",
        model_name="mock-vl",
        timeout_sec=5.0,
        max_patches=2,
    )
    client = IntranetVLMClient(cfg, transport=httpx.MockTransport(_handler))
    assert client.is_available()

    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    result = client.refine_semantics(
        img,
        ctx,
        [
            {"index": 1, "kind": "line", "bbox": [10, 10, 40, 40]},
            {"index": 2, "kind": "line", "bbox": [50, 50, 80, 80]},
            {"index": 3, "kind": "line", "bbox": [5, 5, 20, 20]},
            {"index": 4, "kind": "line", "bbox": [60, 10, 90, 20]},
        ],
    )
    assert result == {1: "toilet", 4: "annotation"}
    assert "messages" in captured_payload
    user_parts = captured_payload["messages"][1]["content"]
    assert any(p.get("type") == "image_url" for p in user_parts)

    # Error fallback returns {} cleanly.
    def _error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    err_client = IntranetVLMClient(cfg, transport=httpx.MockTransport(_error_handler))
    assert err_client.refine_semantics(img, ctx, [{"index": 1, "kind": "line"}]) == {}


def test_unequal_door_and_arc_center_derivation_and_keywords() -> None:
    ctx = DrawingContext(
        problem_id="arch_02",
        width=800,
        height=600,
        discipline="architectural",
    )
    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []
    texts: list[TextPrimitive] = []

    # Unequal double door with cx=cy=0 (derived strictly from SVG arc endpoints)
    # Arc 1: r=60 center (200, 300), from (260, 300) to (200, 240), sweep=0, large_arc=0
    # Arc 2: r=36 center (296, 300), from (296, 264) to (260, 300), sweep=0, large_arc=0
    arcs.append(ArcPrimitive(260, 300, 60, 60, large_arc=0, sweep=0, x2=200, y2=240))
    lines.append(LinePrimitive(200, 300, 200, 240))
    arcs.append(ArcPrimitive(296, 264, 36, 36, large_arc=0, sweep=0, x2=260, y2=300))
    lines.append(LinePrimitive(296, 300, 296, 264))

    # Steel column H/I shape near GZ label
    sc_start = len(lines)
    lines.append(LinePrimitive(420, 280, 444, 280))  # top flange
    lines.append(LinePrimitive(420, 304, 444, 304))  # bottom flange
    lines.append(LinePrimitive(432, 280, 432, 304))  # web connecting midpoints
    sc_end = len(lines)
    texts.append(TextPrimitive(450, 292, "GZ1", 11))

    # Keyword-anchored sliding door (other_door) & toilet
    od_start = len(lines)
    lines.append(LinePrimitive(520, 200, 570, 200))
    lines.append(LinePrimitive(545, 205, 595, 205))
    od_end = len(lines)
    texts.append(TextPrimitive(545, 190, "推拉门", 11))

    toilet_start = len(lines)
    lines.extend(_rect_lines(640, 400, 670, 430))
    toilet_end = len(lines)
    texts.append(TextPrimitive(642, 392, "WC", 10))

    # Unrelated unassigned random line far from any keyword must stay None
    stray_idx = len(lines)
    lines.append(LinePrimitive(100, 520, 140, 520))

    out_lines, out_arcs, _out_circles = classify_semantics(lines, arcs, [], texts, ctx)

    assert all(a.semantic == "unequal_leaf_double_door" for a in out_arcs)
    assert out_lines[0].semantic == "unequal_leaf_double_door"
    assert out_lines[1].semantic == "unequal_leaf_double_door"
    assert all(out_lines[i].semantic == "steel_column" for i in range(sc_start, sc_end))
    assert all(out_lines[i].semantic == "other_door" for i in range(od_start, od_end))
    assert all(out_lines[i].semantic == "toilet" for i in range(toilet_start, toilet_end))
    assert out_lines[stray_idx].semantic is None

