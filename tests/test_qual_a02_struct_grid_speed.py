"""Structural spatial queries and disk recovery on deterministic synthetic drawings."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

import png2svg.semantics_structural as st
from png2svg.contracts import CirclePrimitive, LinePrimitive, PreprocessArtifacts


class _FullScan:
    """Supply every active segment to the unchanged geometric predicates."""

    def __init__(self, segments, size):
        self.ids = {s.i for s in segments}

    def query(self, a, b, pad):
        return self.ids


def _drawing(lines, mask=None):
    artifacts = None
    if mask is not None:
        h, w = mask.shape
        artifacts = PreprocessArtifacts(w, h, None, None, mask, None, None, [])
    return st._Drawing(lines, [], None, artifacts, None, None, True, 0)


def _ribbon(origin, length=96, gap=12, direction=1):
    end = origin + direction * length
    shift = 1j * direction * gap
    return [LinePrimitive(a.real, a.imag, b.real, b.imag) for a, b in (
        (origin, end), (origin + shift, end + shift),
        (origin, origin + shift), (end, end + shift),
    )]


def test_near_matches_linear_scan_across_signed_grid_boundaries():
    lines = [LinePrimitive(-1536, y - 1152, 1536, y + 1152)
             for y in range(-768, 769, 12)]
    lines += [LinePrimitive(-48, -960, -48, 960), LinePrimitive(-48, 0, -48, 0)]
    d = _drawing(lines)
    for x in (-1536, -144.01, -48, -.01, 0, 47.99, 48, 1536):
        point = complex(x, .75 * x)
        for radius in (0, 9.6, 49):
            expected = [s.i for s in d.segs if s.length and s.distance(point) <= radius]
            assert [s.i for s in d.near(point, radius)] == expected


@pytest.mark.parametrize("k", [.5, 1., 2.5])
def test_wall_grid_matches_all_pairs_and_first_cap_in_source_order(monkeypatch, k):
    lines = _ribbon(-64-64j, 132*k, 26*k)
    # A second valid left cap has a larger ID but comes first in the input.
    lines.append(LinePrimitive(-64 + k, -64, -64 + k, -64 + 26*k))
    lines += _ribbon(500+300j, 180*k, 12*k, .6+.8j)
    lines += _ribbon(1000+300j, 120*k, 12*k)
    lines += [LinePrimitive(1000 - 20*k, 300, 1000 + 20*k, 300)]
    lines += _ribbon(2000+300j, 120*k, 12*k)
    segs = _drawing(lines).segs
    segs[2], segs[4] = segs[4], segs[2]
    blocked = {segs[-1].i}
    actual = st._closed_cap_wall_edges(segs, k=k, blocked=blocked)
    monkeypatch.setattr(st, "_Grid", _FullScan)
    reference = st._closed_cap_wall_edges(segs, k=k, blocked=blocked)
    assert actual == reference == {0, 1, 3, 4, 5, 6, 7, 8}


def _dense_walls():
    lines, expected = [], set()
    for row in range(32):
        for col in range(48):
            edges = _ribbon(complex(128 * col, 48 * row))
            if (row + col) % 4 == 0:
                lines.extend(edges[:2])
            else:
                expected.update(range(len(lines), len(lines) + 4))
                lines.extend(edges)
    return lines, expected


def test_dense_walls_limit_pair_search_to_local_neighbors(monkeypatch):
    lines, expected = _dense_walls()
    geometry = st._wall_pair_geometry
    pairs = 0

    def counted(*args, **kwargs):
        nonlocal pairs
        pairs += 1
        return geometry(*args, **kwargs)

    monkeypatch.setattr(st, "_wall_pair_geometry", counted)
    start = perf_counter()
    actual = st.find_closed_cap_wall_edges(lines)
    elapsed = perf_counter() - start
    assert actual == expected
    assert pairs < 64 * len(lines)
    assert elapsed < 3.0


def _column_grid(n):
    size = n * 48
    axes = range(24, size, 48)
    lines = [LinePrimitive(0, y, size - 1, y) for y in axes]
    lines += [LinePrimitive(x, 0, x, size - 1) for x in axes]
    # The extra intersection is exactly 3 pixels away in the next bucket.
    lines.append(LinePrimitive(27, 24, 27, 30))
    y, x = np.ogrid[-24:24, -24:24]
    r2 = x*x + y*y
    cross = (abs(x) <= 1) | (abs(y) <= 1)
    mask = np.tile(cross, (n, n))
    tiles = mask.reshape(n, 48, n, 48).transpose(0, 2, 1, 3)
    tiles[1::2, 1::2] |= (9**2 <= r2) & (r2 <= 11**2)
    for row, col, radius in ((0, 0, 10), (0, 1, 10), (1, 0, 10), (n-1, n-1, 13)):
        tiles[row, col] |= r2 <= radius**2
    # Existing geometry and a blocked small circle veto two of the four disks.
    circles = [CirclePrimitive(72, 24, 10), CirclePrimitive(24, 72, 2)]
    return _drawing(lines, mask), circles


def _recover(d, circles):
    nodes = st._recover_filled_columns(d, [], circles, {1})
    return nodes, d.result.recovered_circles, d.result.suppressed_line_indices


def test_recovery_matches_all_segments_and_all_33_radii(monkeypatch):
    actual = _recover(*_column_grid(3))
    monkeypatch.setattr(st, "_Grid", _FullScan)
    monkeypatch.setattr(st, "_filled_disk_radii", lambda d, center, radii: radii)
    reference = _recover(*_column_grid(3))
    assert actual == reference
    nodes, circles, suppressed = actual
    assert [p for p, r in nodes] == [24+24j, 120+120j]
    assert [kind for circle, kind in circles] == ["concrete_column"] * 2
    assert suppressed == {6}


def test_dense_intersections_only_score_unclaimed_filled_disks(monkeypatch):
    d, circles = _column_grid(32)
    # Even the hollow rings and plain crossings reach the disk prefilter.
    patches = d.mask.reshape(32, 48, 32, 48)[:, 20:29, :, 20:29]
    assert np.all(patches.mean(axis=(1, 3)) >= .45)
    scored = []
    metrics = st._disk_metrics

    def record(drawing, center, radius):
        scored.append((center, radius))
        return metrics(drawing, center, radius)

    monkeypatch.setattr(st, "_disk_metrics", record)
    start = perf_counter()
    nodes, recovered, suppressed = _recover(d, circles)
    elapsed = perf_counter() - start
    centers = [24+24j, 1512+1512j]
    assert [p for p, r in nodes] == centers
    assert len(recovered) == 2
    assert suppressed == {64}
    assert {p for p, r in scored} == set(centers)
    assert len(scored) == len(set(scored)) < 2 * 33
    assert elapsed < 3.0


@pytest.mark.parametrize("radius", [4, 12])
def test_round_peers_match_greedy_distance_scan(radius):
    d = SimpleNamespace(eps=1.8)
    tol = max(2 * d.eps, .5 * radius)
    peers = [tol * complex(x, y) for x in range(-8, 9) for y in range(-4, 5)]
    peers += [p + tol * (.71 + .71j) for p in peers]
    expected = []
    for p in peers:
        if all(abs(p - q) > tol for q in expected):
            expected.append(p)
    assert st._distinct_round_peers(d, radius, peers) == expected


def test_dense_round_peers_preserve_first_center_per_cluster():
    d = SimpleNamespace(eps=1.8)
    centers = [complex(x, y) for x in range(-640, 640, 20) for y in range(-640, 640, 20)]
    peers = [p + delta for p in centers for delta in (0, 0, 3+4j, -5j)]
    start = perf_counter()
    actual = st._distinct_round_peers(d, 10, peers)
    elapsed = perf_counter() - start
    assert actual == centers
    assert elapsed < 2.0


def test_empty_inputs_have_no_grid_hits_or_structural_output():
    d = _drawing([], np.ones((48, 48), dtype=bool))
    assert d.grid.query(0j, 48+48j, 64) == set()
    assert st.find_closed_cap_wall_edges(d) == frozenset()
    assert st._distinct_round_peers(d, 10, []) == []
    assert st._round_columns(d, [], [], set()) == ([], set())
    assert st._recover_filled_columns(d, [], [], set()) == []
    assert d.result == st.StructuralResult()


@pytest.mark.parametrize("xs, supported", [
    ([0, 100, 100, 103, 105], False),
    ([0, 100, 200], True),
])
def test_collinear_circles_need_distinct_peers_for_rows_and_grid_spacing(xs, supported):
    # At radius 10, the detections from x=100 through x=105 form one peer.
    circles = [CirclePrimitive(x, 0, 10) for x in xs]
    shapes = [(complex(x, 0), 10, (), i) for i, x in enumerate(xs)]
    axes = _drawing([LinePrimitive(-40, 0, 40, 0), LinePrimitive(0, -40, 0, 40)])
    assert st._round_grid_support(axes, 0j, 10, shapes) is supported

    # Without axes or ink the only possible evidence is the row itself.
    blank = _drawing([])
    nodes, paired = st._round_columns(blank, [], circles, set())
    expected = [(complex(x, 0), 10) for x in xs] if supported else []
    assert nodes == expected
    assert not paired
    assert blank.result.circle_labels == dict.fromkeys(range(len(expected)), "concrete_column")


@pytest.mark.parametrize("direction, gap, closed", [
    (1, 26, True),
    (1, 26.001, False),
    (.6+.8j, 25.999, True),
    (.6+.8j, 26.001, False),
    (.6+.8j, 4096, False),
])
def test_long_rectangle_gap_limit_and_missing_cap(direction, gap, closed):
    lines = _ribbon(-4096-64j, 8192, gap, direction)
    expected = {0, 1, 2, 3} if closed else set()
    assert st.find_closed_cap_wall_edges(lines) == expected
    assert not st.find_closed_cap_wall_edges(lines, blocked_line_indices={3})


def test_long_rectangle_rejects_tilted_continuation_across_grid_cells():
    lines = _ribbon(-4096-64j, 8192, 12)
    # The continuation midpoint is aligned, but the left cap is 104 px off it.
    lines.append(LinePrimitive(-4100, 40, -1310, -168))
    assert not st.find_closed_cap_wall_edges(lines)
    assert st.find_closed_cap_wall_edges(lines, blocked_line_indices={4}) == {0, 1, 2, 3}
