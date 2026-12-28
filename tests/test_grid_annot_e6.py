"""Synthetic CAD conventions, independent of sheet IDs and dimensions."""

import math

import numpy as np
import pytest

from png2svg.contracts import CirclePrimitive, LinePrimitive, TextPrimitive
from png2svg.semantics_grid_annot import _Geometry, _rails_near, detect_grid_and_annotations


def detect(lines, texts=(), circles=()):
    return detect_grid_and_annotations(lines, [], circles, texts, None)


def test_finite_rail_index_preserves_brute_force_queries():
    rng = np.random.default_rng(23)
    geom = _Geometry([LinePrimitive(*p) for p in rng.uniform(-150, 150, (150, 4))])
    for point in rng.uniform(-160, 160, (60, 2)):
        rel = point - geom.mid
        good = ((geom.length >= 18) & (abs((rel * geom.normal).sum(1)) <= 7)
                & (abs((rel * geom.unit).sum(1)) <= .5 * geom.length + 3))
        assert list(_rails_near(geom, point, 7)) == list(np.flatnonzero(good))


def test_dimension_with_dual_arrowheads_excludes_single_direction_arrow():
    lines = [LinePrimitive(40, 90, 210, 90)]
    for x, direction in ((40, 1), (210, -1)):
        lines.extend(LinePrimitive(x, 90, x + 12 * direction, y) for y in (86, 94))
        lines.append(LinePrimitive(x, 84, x, 132))
    texts = [TextPrimitive(115, 85, "2800", 12)]
    assert detect(lines, texts).annotation_line_indices == set(range(7))
    assert not detect(lines[:4], texts).annotation_line_indices


def test_unlettered_terminal_slashes_need_two_one_sided_posts():
    lines = [LinePrimitive(60, 90, 190, 90)]
    for x in (60, 190):
        lines.extend([LinePrimitive(x + 3, 87, x - 3, 93), LinePrimitive(x, 85, x, 140)])
    assert detect(lines).annotation_line_indices == set(range(5))
    lines[-1] = LinePrimitive(190, 40, 190, 95)
    assert not detect(lines).annotation_line_indices


@pytest.mark.parametrize("angle", [0, 33, 90])
def test_dimension_post_clearance_is_rotation_invariant(angle):
    def rotate(x, y):
        a = math.radians(angle)
        return 300 + x*math.cos(a)-y*math.sin(a), 300 + x*math.sin(a)+y*math.cos(a)

    lines = [LinePrimitive(*rotate(30, 0), *rotate(200, 0))]
    lines.extend(LinePrimitive(*rotate(x, -12), *rotate(x, 60)) for x in (24, 206))
    assert detect(lines).annotation_line_indices == {0, 1, 2}
    lines[-1] = LinePrimitive(*rotate(206, -35), *rotate(206, 60))
    assert not detect(lines).annotation_line_indices


def test_equal_clearance_at_parallel_beams_is_not_a_dimension():
    lines = [LinePrimitive(30, y, 200, y) for y in (0, 14)]
    lines += [LinePrimitive(x, -12, x, 60) for x in (24, 206)]
    assert not detect(lines).annotation_line_indices


def test_axis_head_band_owns_dimension_strings_only():
    lines = [LinePrimitive(x, 65, x, 750) for x in (110, 350, 590)]
    lines += [LinePrimitive(50, y, 690, y) for y in (240, 450, 640)]
    circles = [CirclePrimitive(x, 50, 15) for x in (110, 350, 590)]
    lines += [LinePrimitive(110, y, 590, y) for y in (86, 112, 228, 252)]
    assert detect(lines, circles=circles).annotation_line_indices == {6, 7}


def test_single_total_must_align_with_axis_head_centres():
    lines = [LinePrimitive(x, 65, x, 750) for x in (110, 350, 590)]
    lines += [LinePrimitive(50, y, 690, y) for y in (240, 450, 640)]
    circles = [CirclePrimitive(x, 50, 15) for x in (110, 350, 590)]
    lines += [LinePrimitive(110, 90, 590, 90), LinePrimitive(84, 128, 610, 128)]
    assert detect(lines, circles=circles).annotation_line_indices == {6}


def test_band_posts_are_bounded_and_cross_two_confirmed_rails():
    lines = [LinePrimitive(x, 65, x, 750) for x in (110, 350, 590)]
    lines += [LinePrimitive(50, y, 690, y) for y in (240, 450, 640)]
    circles = [CirclePrimitive(x, 50, 15) for x in (110, 350, 590)]
    lines += [LinePrimitive(110, y, 590, y) for y in (86, 112)]
    lines += [LinePrimitive(240, 84, 240, 165), LinePrimitive(271, 117, 271, 360)]
    assert detect(lines, circles=circles).annotation_line_indices == {6, 7, 8}


def test_centered_number_needs_consistent_witnesses():
    lines = [LinePrimitive(90, 110, 240, 110)] + [LinePrimitive(x, 110, x, 145) for x in (90, 240)]
    assert detect(lines, [TextPrimitive(154, 105, "2700", 13)]).annotation_line_indices == {0, 1, 2}
    assert not detect(lines, [TextPrimitive(94, 105, "2700", 13)]).annotation_line_indices
    assert not detect(lines, [TextPrimitive(154, 105, "KL12", 13)]).annotation_line_indices


def test_non_axis_callouts_do_not_extend_grid_envelope():
    circles = [CirclePrimitive(200, 300, 14), CirclePrimitive(380, 200, 70)]
    lines = [LinePrimitive(214, 300, 275, 300)]
    texts = [TextPrimitive(196, 302, "A3", 12), TextPrimitive(373, 118, "N", 26)]
    result = detect(lines, texts, circles)
    assert result.annotation_circle_indices == {0, 1}
    assert result.annotation_line_indices == {0}
    assert not result.axis_bubbles and not result.axis_bubble_regions
    assert not detect(lines, circles=circles).annotation_circle_indices


def test_north_symbol_alone_needs_axial_label_above_rim():
    circles = [CirclePrimitive(120, 200, 80)]
    assert detect([], [TextPrimitive(112, 109, "北", 32)], circles).annotation_circle_indices == {0}
    assert not detect([], [TextPrimitive(150, 109, "N", 32)], circles).annotation_circle_indices


def test_printed_disc_with_broken_diameter_and_no_ocr():
    from types import SimpleNamespace

    mask = np.zeros((110, 110), bool)
    mask[55, 39:72] = True
    lines = [LinePrimitive(39, 55, 53, 55), LinePrimitive(57, 55, 71, 55)]
    circle = CirclePrimitive(55, 55, 16)

    def detect_disc():
        return detect_grid_and_annotations(lines, [], [circle], [], None, SimpleNamespace(ink_mask=mask))

    for y in (45, 60):
        mask[y:y+6, [50, 54, 58]] = True
        mask[y, 50:59] = True
    assert detect_disc().annotation_circle_indices == {0}
    assert detect_disc().annotation_line_indices == {0, 1}
    mask[39:72, 55] = True
    assert not detect_disc().annotation_circle_indices


def test_level_shelf_requires_diagonal_leg_and_decimal_text():
    lines = [LinePrimitive(50, 100, 130, 100), LinePrimitive(77, 100, 64, 113),
             LinePrimitive(43, 113, 78, 113)]
    texts = [TextPrimitive(86, 94, "+4.200", 13)]
    assert detect(lines, texts).annotation_line_indices == {0, 1, 2}
    assert not detect(lines[:2], texts).annotation_line_indices
    assert not detect(lines, [TextPrimitive(86, 94, "4200", 13)]).annotation_line_indices


def test_unconfirmed_inner_rail_inside_grid_transition_stays_free():
    lines = [LinePrimitive(x, 65, x, 750) for x in (110, 350, 590)]
    lines += [LinePrimitive(50, y, 690, y) for y in (240, 450, 640)]
    circles = [CirclePrimitive(x, 50, 15) for x in (110, 350, 590)]
    lines += [LinePrimitive(110, y, 590, y) for y in (101, 132)]
    assert detect(lines, circles=circles).annotation_line_indices == {6}


def test_three_tier_stack_with_aligned_extremes():
    lines = [LinePrimitive(x, 65, x, 750) for x in (110, 350, 590)]
    lines += [LinePrimitive(50, y, 690, y) for y in (240, 450, 640)]
    circles = [CirclePrimitive(x, 50, 15) for x in (110, 350, 590)]
    lines += [LinePrimitive(110, y, 590, y) for y in (80, 110, 140)]
    assert detect(lines, circles=circles).annotation_line_indices == {6, 7, 8}


def test_chain_continues_over_shared_clearance_to_split_post():
    lines = [LinePrimitive(30, 60, 200, 60), LinePrimitive(212, 60, 304, 60)]
    lines.extend(LinePrimitive(x, 48, x, 120) for x in (24, 206))
    assert detect(lines).annotation_line_indices == {0, 2, 3}
    lines.append(LinePrimitive(310, 60, 310, 120))
    assert detect(lines).annotation_line_indices == {0, 1, 2, 3}


def test_numbered_dimension_stack_with_interrupted_baseline():
    lines = [LinePrimitive(100, 60, 700, 60)]
    texts = [TextPrimitive(390, 53, "9000", 14)]
    for x in (100, 300, 500):
        lines.append(LinePrimitive(x+1, 100, x+199, 100))
        texts.append(TextPrimitive(x+90, 94, "3000", 14))
    lines.extend(LinePrimitive(x, 35, x, 250) for x in (100, 300, 500, 700))
    assert detect(lines, texts).annotation_line_indices == set(range(8))
    assert not detect(lines, texts[:2]).annotation_line_indices


def test_length_audit_assigns_each_sample_once_and_ignores_crossings():
    from scripts.analysis_unlabeled_lines import overlap

    pred = [LinePrimitive(0, 10, 100, 10)]
    ref = [LinePrimitive(0, 10, 50, 10), LinePrimitive(100, 10, 50, 10),
           LinePrimitive(0, 11, 100, 11), LinePrimitive(28, 0, 28, 20)]
    _, indices, widths = overlap(pred, ref)
    assert widths[indices == 0].sum() == widths[indices == 1].sum() == 50
    _, indices, widths = overlap(pred, ref[-1:])
    assert widths[indices == -1].sum() == 100
    assert not overlap([], ref)[0].size


def test_clearance_continuation_needs_repeated_reach_and_overhang():
    lines = [LinePrimitive(30, 60, 200, 60)]
    lines.extend(LinePrimitive(x, 48, x, 120) for x in (24, 206))
    # The next visible segment has one end exactly on a split post.
    lines.extend([LinePrimitive(350, 60, 490, 60), LinePrimitive(344, 48, 344, 120),
                  LinePrimitive(490, 60, 490, 120)])
    assert detect(lines).annotation_line_indices == {0, 1, 2, 3}
    lines[-1] = LinePrimitive(490, 60, 490, 145)
    assert detect(lines).annotation_line_indices == {0, 1, 2}


def test_numbered_tiers_allow_one_misread_digit_only_with_partition():
    lines = [LinePrimitive(80, 40, 680, 40), LinePrimitive(80, 80, 380, 80),
             LinePrimitive(380, 80, 680, 80)]
    texts = [TextPrimitive(368, 34, "1200O", 13)]
    texts += [TextPrimitive(x, 65, "3000", 13) for x in (140, 290, 440, 590)]
    assert detect(lines, texts).annotation_line_indices == {0, 1, 2}
    assert not detect(lines, texts[:-1]).annotation_line_indices
    lines[-1] = LinePrimitive(380, 80, 790, 80)
    assert not detect(lines, texts).annotation_line_indices


@pytest.mark.parametrize("reverse", [False, True])
def test_only_closed_complement_of_protected_axis_arc_is_owned(reverse):
    from png2svg.contracts import ArcPrimitive
    from png2svg.semantics_grid_annot import _complete_bubble_arcs

    major = ArcPrimitive(75, 50, 25, 25, 1, 0, 50, 75, cx=50, cy=50)
    minor = (ArcPrimitive(50, 75, 25, 25, 0, 0, 75, 50, cx=50, cy=50) if reverse
             else ArcPrimitive(75, 50, 25, 25, 0, 1, 50, 75, cx=50, cy=50))
    arcs = [major, minor]
    assert _complete_bubble_arcs(arcs, ()) == ()
    assert _complete_bubble_arcs(arcs, (0,)) == (0, 1)
    minor.sweep = 1 - minor.sweep
    assert _complete_bubble_arcs(arcs, (0,)) == (0,)
    minor.sweep = 1 - minor.sweep
    minor.x1 += 5
    assert _complete_bubble_arcs(arcs, (0,)) == (0,)


def test_circle_audit_counts_coincident_predictions_once():
    from scripts.analysis_unlabeled_lines import annotation_circles, ev

    def doc(names):
        return ev._ParsedSVG([], [], [ev._ParsedCircle(10, 15, 6, 1, name) for name in names], [])

    ref = doc(["annotation"])
    assert annotation_circles(doc([None]), ref) == (0, 1, 1)
    assert annotation_circles(doc(["annotation"]*2), ref) == (1, 1, 1)
    assert annotation_circles(doc([]), doc([])) == (0, 0, 0)
