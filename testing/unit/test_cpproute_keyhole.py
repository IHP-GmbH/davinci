# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""A polygon with many holes, exported to the product as one keyhole ring.

The route hands a polygon to the product as ONE ring, each hole joined by a
horizontal cut from its leftmost vertex to the nearest contour edge on its
left. Below 32 holes the holes are stitched one by one; from 32 the cuts are
found for all holes in one sweep and joined on a linked contour
(``src/kernel/bridge/keyhole.cpp``) -- the same cuts, so the same ring.

Hole by hole, the export cost grew with holes x contour: one polygon with a
grid of square holes took 0.21 s for 2,500 holes, 3.3 s for 10,000 and 54 s
for 40,000; a guard ring's hole minus the block's comp on a GF180 caravel
(`DF.10`, `(comp.holes() - comp)`) did not finish in 20 minutes.

The oracles: the ring read back and merged is the answer (xor empty, the
same holes), and for a grid of n x n square holes the ring's vertex count is
known exactly -- 4 for the hull, per hole its 4 vertices plus the second
visits of its leftmost vertex and of the cut's landing point, plus one
landing point inside the hull's left edge per row (every other hole's cut
lands on its left neighbour's corner): 4 + 6 n^2 + n, on both sides of 32.

A cut whose row crosses a sloped edge between grid points is not rounded
onto the edge any more: it turns to an end of the edge, runs straight to one,
or (where neither is clear) its hole is joined by a cut to a contour vertex
it sees. A rounded landing moved the polygon by up to half a dbu times the
edge's length; earlier still, landings taken on the pieces earlier rounded
landings left drifted 4 dbu off a near-vertical hull edge at 40 holes and
500 dbu at 4,000, and in double precision near 2^59 the edge's slope itself
was lost. Now every exported point is an input vertex, a point exactly on an
edge, or a turn point, the ring's own area is the answer's exactly, the ring
is KLayout 0.30.9's ``hull - holes`` (its XOR empty), and a translated
layout exports the translated ring.
"""

import klayout.db as kdb
import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _kernel
from davinci.settings import settings

# THE ROUTE IS THE HOST: the ring export is the C++ bridge's, read on the CPU.
pytestmark = pytest.mark.host

KEY = 1 << 16


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (sloped edges)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _diamond(cx, cy, r):
    """A square turned 45 degrees."""
    return [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]


def _region(rings):
    """A merged flat-engine region over plain rings.

    Returns
    -------
    davinci._kernel.Region
        The rings merged.
    """
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True)


def _exported(hull, holes):
    """``hull - holes``, its exported rings, and those rings read back merged.

    Returns
    -------
    tuple
        ``(answer, (x, y, sizes), read_back)``.
    """
    answer = _region(hull).boolean(_region(holes), "not")
    assert answer.exportable()
    rings = answer.rings()
    return answer, rings, _kernel.Region.from_rings(KEY, *rings, merge=True)


def _assert_round_trip(answer, read_back):
    """The exported rings cover exactly the answer, with the same polygons and holes."""
    assert read_back.boolean(answer, "xor").area() == 0
    assert read_back.area() == answer.area()
    assert read_back.count() == answer.count()
    assert read_back.holes().count() == answer.holes().count()


def _grid(n):
    """A hull holding an n x n grid of 10-dbu square holes at a 20-dbu pitch."""
    return ([_rect(0, 0, 20 * n + 10, 20 * n + 10)],
            [_rect(10 + 20 * i, 10 + 20 * j, 20 + 20 * i, 20 + 20 * j) for i in range(n) for j in range(n)])


class TestGridOfHoles:
    """Rows of holes sharing their y: each cut lands on the left neighbour."""

    @pytest.mark.parametrize("n", [5, 6, 12, 100])
    def test_one_ring_with_the_known_vertex_count(self, n):
        answer, (x, _y, sizes), read_back = _exported(*_grid(n))
        assert len(sizes) == 1
        assert len(x) == 4 + 6 * n * n + n
        assert answer.holes().count() == n * n
        _assert_round_trip(answer, read_back)

    def test_the_two_joins_agree_across_the_threshold(self):
        # 31 holes take the hole-by-hole stitch, 33 the sweep: both rings
        # follow the same formula, hole for hole.
        for holes in (31, 33):
            hull = [_rect(0, 0, 20 * holes + 10, 30)]
            boxes = [_rect(10 + 20 * i, 10, 20 + 20 * i, 20) for i in range(holes)]
            answer, (x, _y, sizes), read_back = _exported(hull, boxes)
            assert len(sizes) == 1
            assert len(x) == 4 + 6 * holes + 1
            _assert_round_trip(answer, read_back)


def _frames(count):
    """``count`` square frames 30 dbu wide around a 10 dbu hole, at a 40 dbu pitch, each as its four bars."""
    rings = []
    for k in range(count):
        x, y = 40 * (k % 100), 40 * (k // 100)
        rings += [_rect(x, y, x + 30, y + 10), _rect(x, y + 20, x + 30, y + 30),
                  _rect(x, y, x + 10, y + 30), _rect(x + 20, y, x + 30, y + 30)]
    return rings


class TestManyHullsWithHoles:
    """A merge's answer whose holes belong to thousands of hulls.

    Every rings and spans merge tests its answer for holes the export cannot
    place. Only the holes are visited, grouped by hull, and above 4,096 hulls
    with holes the hulls are tested across the threads: 5,000 frames, each
    merged from four bars, are 5,000 such hulls.
    """

    @pytest.mark.parametrize("count", [3, 5000])
    def test_the_frames_merge_export_and_read_back(self, count):
        answer = _region(_frames(count))
        assert answer.count() == count
        assert answer.holes().count() == count
        assert answer.exportable()
        _assert_round_trip(answer, _kernel.Region.from_rings(KEY, *answer.rings(), merge=True))

    def test_bars_alone_have_no_hole(self):
        # every other bar of the frames: no hole anywhere, so the test ends
        # after one scan of the owners
        answer = _region(_frames(5000)[::2])
        assert answer.holes().count() == 0
        assert answer.exportable()


class TestShapes:
    """Sloped edges, islands, and rings touching at a point."""

    def test_octagon_holes_in_an_octagon(self):
        n = 12
        hull = [_octagon(0, 0, 40 * n, 12 * n)]
        holes = [_octagon(-40 * n + 40 + 80 * i, -40 * n + 40 + 80 * j, 25, 8)
                 for i in range(n) for j in range(n) if abs(i - n / 2 + 0.5) + abs(j - n / 2 + 0.5) < n * 0.6]
        answer, (_x, _y, sizes), read_back = _exported(hull, holes)
        assert len(sizes) == 1
        assert answer.holes().count() == len(holes) > 32
        _assert_round_trip(answer, read_back)

    def test_islands_in_holes(self):
        # Square frames cut out of a plate: each frame is a hole of the
        # plate holding an island, its middle.
        n = 7
        frames = []
        for i in range(n):
            for j in range(n):
                x, y = 10 + 40 * i, 10 + 40 * j
                frames += [_rect(x, y, x + 30, y + 6), _rect(x, y + 24, x + 30, y + 30),
                           _rect(x, y + 6, x + 6, y + 24), _rect(x + 24, y + 6, x + 30, y + 24)]
        answer, (_x, _y, sizes), read_back = _exported([_rect(0, 0, 40 * n + 10, 40 * n + 10)], frames)
        assert len(sizes) == 1 + n * n
        assert answer.holes().count() == n * n
        _assert_round_trip(answer, read_back)

    def test_holes_touching_each_other_at_a_corner(self):
        n = 6
        holes = []
        for i in range(n):
            for j in range(n):
                x, y = 10 + 40 * i, 10 + 40 * j
                holes += [_rect(x, y, x + 10, y + 10), _rect(x + 10, y + 10, x + 20, y + 20)]
        answer, (_x, _y, sizes), read_back = _exported([_rect(0, 0, 40 * n + 10, 40 * n + 10)], holes)
        assert len(sizes) == 1
        assert answer.holes().count() == 2 * n * n
        _assert_round_trip(answer, read_back)

    @pytest.mark.parametrize("n", [2, 10])
    def test_holes_touching_their_hull_at_a_point(self, n):
        holes = [_diamond(10, 40 * j + 30, 10) for j in range(n)] + [_diamond(40 * i + 30, 10, 10) for i in range(n)]
        holes += [_rect(40 * i + 25, 40 * j + 25, 40 * i + 35, 40 * j + 35) for i in range(1, n) for j in range(1, n)]
        answer, (x, y, sizes), read_back = _exported([_rect(0, 0, 40 * n + 20, 40 * n + 20)], holes)
        assert len(sizes) == answer.count()
        for ring in np.split(np.column_stack((x, y)), np.cumsum(sizes)[:-1]):
            assert np.any(ring != np.roll(ring, 1, axis=0), axis=1).all()
        _assert_round_trip(answer, read_back)

    def test_cuts_landing_on_hull_vertices(self):
        # A staircase hull: the first hole of every row starts on the row of
        # a step, so its cut lands on the step's corner.
        n = 10
        stairs = [(10, 0), (10 * n + 400, 0), (10 * n + 400, 40 * n)]
        for k in range(n, 0, -1):
            stairs += [(10 * k, 40 * k), (10 * k, 40 * (k - 1))]
        stairs = stairs[:-1]  # (10, 0) again
        holes = [_rect(10 * (j + 1) + 5, 40 * j, 10 * (j + 1) + 15, 40 * j + 20) for j in range(1, n)]
        holes += [_rect(10 * n + 30 + 20 * i, 40 * j, 10 * n + 40 + 20 * i, 40 * j + 10)
                  for i in range(15) for j in range(1, n)]
        answer, (_x, _y, sizes), read_back = _exported([stairs], holes)
        assert len(sizes) == 1
        assert answer.holes().count() == len(holes)
        _assert_round_trip(answer, read_back)


def _sloped_hull(n, dx=0, dy=0):
    """A hull whose near-vertical left edge takes the cut of every one of its ``n`` box holes.

    The hull is ``(0, 0) (W, 0) (W, H) (1000, H)``; hole ``i`` is a 10-dbu
    box at ``(1100 + 60 i, 30 + 70 i)``, one per row, so each cut runs left
    to the sloped edge from ``(1000, H)`` to ``(0, 0)`` -- its only target.
    Everything is moved by ``(dx, dy)``.

    Returns
    -------
    tuple
        ``(hull rings, hole rings, the sloped edge's two ends)``.
    """
    height = 70 * n + 100
    width = 1200 + 60 * n
    hull = [[(dx, dy), (width + dx, dy), (width + dx, height + dy), (1000 + dx, height + dy)]]
    holes = [_rect(1100 + 60 * i + dx, 30 + 70 * i + dy, 1110 + 60 * i + dx, 40 + 70 * i + dy) for i in range(n)]
    return hull, holes, ((1000 + dx, height + dy), (dx, dy))


def _same_cycle(a, b):
    """Whether the vertex lists ``a`` and ``b`` are the same ring up to where it starts.

    Returns
    -------
    bool
        True when one is a rotation of the other.
    """
    if len(a) != len(b):
        return False
    return any(a[k:] + a[:k] == b for k in range(len(a)) if a[k] == b[0])


def _is_turn(rings, point, edge):
    """Whether ``point`` is a cut's turn point: within a dbu right of the
    edge along its row, and next to one of the edge's ends in the ring.

    A cut whose edge takes no other cut, and whose thin triangle to an end
    of the edge holds nothing, stops at the first grid point past the
    crossing and runs on to that end; the edge then stays whole.

    Returns
    -------
    bool
        True when the point is such a turn point.
    """
    (ax, ay), (bx, by) = edge
    px, py = point
    # 0 < x - x_edge(y) < 1, multiplied out by (by - ay) with its sign.
    off = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    span = by - ay
    if not (0 < off * (1 if span > 0 else -1) < abs(span)):
        return False
    x, y, _sizes = rings
    ring = list(zip(x.tolist(), y.tolist()))
    ends = {(ax, ay), (bx, by)}
    return any(ring[i] == point and (ring[i - 1] in ends or ring[(i + 1) % len(ring)] in ends)
               for i in range(len(ring)))  # loop-ok: one ring of a few thousand


def _twice_area(xs, ys):
    """Twice the signed area of one ring, exact (Python integers).

    Returns
    -------
    int
        The shoelace sum.
    """
    xs, ys = [int(v) for v in xs], [int(v) for v in ys]
    n = len(xs)
    return sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))  # loop-ok: one ring


def _unrounded(rings, hull, holes, edge):
    """The exported points that are neither an input vertex, nor exactly on the sloped edge, nor a turn point.

    Returns
    -------
    list
        ``(x, y)`` per such point -- a rounded landing.
    """
    (ax, ay), (bx, by) = edge
    inputs = {p for ring in hull + holes for p in ring}
    x, y, _sizes = rings
    points = {(int(px), int(py)) for px, py in zip(x.tolist(), y.tolist())}
    return sorted(p for p in points
                  if p not in inputs and (p[0] - ax) * (by - ay) != (p[1] - ay) * (bx - ax)
                  and not _is_turn(rings, p, edge))


class TestCutsOnOneSlopedEdge:
    """Many holes whose cuts meet ONE sloped edge between grid points: no cut
    is rounded, and the ring is the answer exactly."""

    @pytest.mark.parametrize("n", [24, 31, 40, 400, 4000])
    def test_no_cut_rounded_and_klayout_equal(self, n):
        # 24 and 31 holes take the hole-by-hole join, 40.. the sweep (whose
        # holes meeting the edge, refused a turn or a straight cut since the
        # edge takes many, are joined to it by cuts to vertices).
        hull, holes, edge = _sloped_hull(n)
        answer, rings, read_back = _exported(hull, holes)
        x, y, sizes = rings
        assert len(sizes) == 1
        rounded = _unrounded(rings, hull, holes, edge)
        assert not rounded, f"{len(rounded)} points off the input and off the edge, first {rounded[:3]}"
        _assert_round_trip(answer, read_back)
        assert read_back.count() == answer.count() == 1
        assert read_back.holes().count() == answer.holes().count() == n
        # The ring's own area is the answer's, exactly: hull less the holes.
        want = _twice_area(*zip(*hull[0])) - sum(abs(_twice_area(*zip(*h))) for h in holes)
        assert abs(_twice_area(x, y)) == abs(want)
        # KLayout 0.30.9's answer XOR the exported ring as it stands.
        reference = (kdb.Region(kdb.Polygon([kdb.Point(px, py) for px, py in hull[0]]))
                     - kdb.Region([kdb.Polygon([kdb.Point(px, py) for px, py in h]) for h in holes]))
        ring = kdb.Region()
        ring.insert(kdb.SimplePolygon([kdb.Point(int(px), int(py)) for px, py in zip(x, y)], True))
        assert (ring ^ reference).is_empty()

    @pytest.mark.parametrize("n", [24, 40])
    @pytest.mark.parametrize("offset", [0, 1 << 52, 1 << 59])
    def test_far_from_the_origin_the_ring_is_the_near_ring_moved(self, n, offset):
        # Exact arithmetic places every cut where it lies near the origin; a
        # double holds 53 bits and near 2^59 loses the slope.
        hull, holes, edge = _sloped_hull(n, offset, -offset)
        _answer, rings, _read_back = _exported(hull, holes)
        assert not _unrounded(rings, hull, holes, edge)
        near_hull, near_holes, _edge = _sloped_hull(n)
        _near, (nx, ny, _nsizes), _back = _exported(near_hull, near_holes)
        x, y, _sizes = rings
        moved = [(int(px) - offset, int(py) + offset) for px, py in zip(x.tolist(), y.tolist())]
        assert _same_cycle(moved, list(zip(nx.tolist(), ny.tolist())))


@pytest.mark.parametrize("route", ["cpp"])
def test_the_guard_ring_idiom_on_both_routes(route, tmp_path):
    """`(comp.holes() - comp)`: a frame whose hole holds a grid of boxes answers
    one polygon with a hole per box."""
    n = 12
    inner = (2 * n + 2) * 1000
    body = g.boundary(1, 0, [(-2000, -2000), (inner + 2000, -2000), (inner + 2000, inner + 2000),
                             (-2000, inner + 2000), (-2000, 0), (0, 0), (0, inner), (inner, inner),
                             (inner, 0), (-2000, 0)])
    for i in range(n):
        for j in range(n):
            x, y = 1500 + 2000 * i, 1500 + 2000 * j
            body += g.boundary(1, 0, [(x, y), (x + 1000, y), (x + 1000, y + 1000), (x, y + 1000)])
    path = _layoutgen.write(str(tmp_path / "frame.gds"), g.library(g.structure("TOP", body)))
    comp = davinci.Layout(path).read_layer(1, 0)
    diff = comp.holes() - comp
    assert diff.size == 1
    assert diff.holes().size == n * n
    assert int(diff.area().value) == inner * inner - n * n * 1000 * 1000
