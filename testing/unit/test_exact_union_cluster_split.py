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
"""A union's cluster is split by what can share a point, not by boxes alone.

The exact boolean clusters its items by touching boxes. In a union of two
merged operands a box is a poor witness: a power mesh's box covers every
fill square of its metal, so on basilisk's Metal1 the mesh (16.9 M
vertices) and all 545,992 squares were one cluster -- one single-threaded
Clipper2 call of 51 s with 29 threads idle -- though no square touches
drawn metal and the answer was the operands' polygons as they stood. Now a
union's cluster is split into groups of polygons that can share a point
(``split_union_cluster``): an A polygon with the B polygons an edge of it
reaches or that lie inside it, groups joined where a B polygon links two A
polygons; a group of one side is copied, a mixed one is one Clipper2 call.

Held here on a mesh of bars with a square in every window: the far squares
and the mesh reach no Clipper2 pass at all; a square abutting a bar, one
crossing a bar, one inside a bar, one bridging the mesh and an island bar,
and a ring of B around an island of A are united exactly -- the same point
set as the merge of every input rectangle (our own merge, a different
pass) and KLayout's area and count; and the rows are the same at every
thread count.
"""

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16
BARS = 13            # bars per direction; 12 x 12 windows
PITCH = 1000
BAR = 100            # bar width
SPAN = (BARS - 1) * PITCH + BAR
SQUARE = 300


def _box(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _mesh():
    """The bars of a power mesh: BARS vertical and BARS horizontal strips."""
    bars = []
    for k in range(BARS):                                 # loop-ok: fixture
        bars.append(_box(k * PITCH, 0, k * PITCH + BAR, SPAN))
        bars.append(_box(0, k * PITCH, SPAN, k * PITCH + BAR))
    return bars


def _window(i, j):
    """The interior of window (i, j): (x0, y0, x1, y1), open between the bars."""
    return (i * PITCH + BAR, j * PITCH + BAR, (i + 1) * PITCH, (j + 1) * PITCH)


def _far_squares(skip=()):
    """A SQUARE in the middle of every window not in `skip`, touching nothing."""
    out = []
    for i in range(BARS - 1):                             # loop-ok: fixture
        for j in range(BARS - 1):                         # loop-ok: fixture
            if (i, j) in skip:
                continue
            x0, y0, _, _ = _window(i, j)
            m = (PITCH - BAR - SQUARE) // 2
            out.append(_box(x0 + m, y0 + m, x0 + m + SQUARE, y0 + m + SQUARE))
    return out


# The special windows and what B does there.
ABUTTING = (0, 0)    # a square sharing an edge with the left bar
INSIDE = (2, 0)      # a square inside the vertical bar's material
CROSSING = (3, 0)    # a square overlapping the bar
BRIDGE = (5, 5)      # an island bar of A, and a square touching it and the mesh
RING = (7, 7)        # an island of A inside a ring of B


def _island_bars():
    """A's polygons besides the mesh: the island of BRIDGE and the island of RING."""
    x0, y0, _, _ = _window(*BRIDGE)
    bridge_island = _box(x0 + 300, y0 + 200, x0 + 600, y0 + 300)
    x0, y0, _, _ = _window(*RING)
    ring_island = _box(x0 + 350, y0 + 350, x0 + 450, y0 + 450)
    return [bridge_island, ring_island]


def _special_squares():
    """B's polygons in the special windows."""
    out = []
    x0, y0, _, _ = _window(*ABUTTING)
    out.append(_box(x0, y0 + 300, x0 + SQUARE, y0 + 300 + SQUARE))         # abuts the bar at x0
    x0, y0, _, _ = _window(*INSIDE)
    out.append(_box(x0 - 90, y0 + 350, x0 - 10, y0 + 450))                 # inside the bar x0-100..x0
    x0, y0, _, _ = _window(*CROSSING)
    out.append(_box(x0 - 50, y0 + 300, x0 + 250, y0 + 600))                # across the bar's edge at x0
    x0, y0, _, _ = _window(*BRIDGE)
    out.append(_box(x0, y0 + 200, x0 + 300, y0 + 500))                     # touches the wall at x0 and the island at x0+300
    x0, y0, _, _ = _window(*RING)
    out += [_box(x0 + 200, y0 + 200, x0 + 600, y0 + 300),                  # a ring of four strips around the island
            _box(x0 + 200, y0 + 500, x0 + 600, y0 + 600),
            _box(x0 + 200, y0 + 300, x0 + 300, y0 + 500),
            _box(x0 + 500, y0 + 300, x0 + 600, y0 + 500)]
    return out


SPECIAL = (ABUTTING, INSIDE, CROSSING, BRIDGE, RING)


def _region(rings):
    """Our exact merge of ``rings``."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)       # loop-ok: fixture
    return _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)


def _klayout(rings):
    """KLayout's merge of the same rectangles."""
    region = kdb.Region()
    for r in rings:                                       # loop-ok: fixture
        region.insert(kdb.Polygon([kdb.Point(*p) for p in r]))
    return region.merged()


def _rows(region):
    """The region's rows exactly as answered: every ring, in order, vertex for vertex."""
    x, y, sizes = region.rings()
    return (x.tolist(), y.tolist(), sizes.tolist())


def _union(a_rings, b_rings):
    """``(pieces, merged view, Clipper2 tasks run, vertices they were given)`` of A | B."""
    a, b = _region(a_rings), _region(b_rings)
    before = _kernel._boolean_task_counts()
    pieces, merged = a.boolean_split(b, "or")
    after = _kernel._boolean_task_counts()
    return pieces, merged, after[0] - before[0], after[1] - before[1]


def _same_point_set(pieces, reference):
    """Whether two regions cover the same points: their xor is empty."""
    xor, _ = pieces.boolean_split(reference, "xor")
    return xor.count() == 0


class TestFarSquares:
    """The mesh and squares it comes nowhere near: no Clipper2 pass at all."""

    def test_no_clipper_pass(self):
        pieces, merged, tasks, vertices = _union(_mesh(), _far_squares())
        assert (tasks, vertices) == (0, 0)
        assert merged is None
        assert pieces.count() == 1 + (BARS - 1) ** 2

    def test_the_answer_is_the_operands_as_they_stand(self):
        a, b = _region(_mesh()), _region(_far_squares())
        pieces, _ = a.boolean_split(b, "or")
        assert pieces.exact_area() == a.exact_area() + b.exact_area()
        assert _same_point_set(pieces, _region(_mesh() + _far_squares()))
        theirs = _klayout(_mesh() + _far_squares())
        assert (pieces.count(), pieces.exact_area()) == (theirs.count(), theirs.area())


class TestSquaresTheMeshReaches:
    """Abutting, inside, crossing, bridging and ringed squares are united exactly."""

    def test_the_point_set_is_the_merge_of_every_rectangle(self):
        a_rings = _mesh() + _island_bars()
        b_rings = _far_squares(skip=SPECIAL) + _special_squares()
        pieces, merged, tasks, vertices = _union(a_rings, b_rings)
        assert merged is None
        assert _same_point_set(pieces, _region(a_rings + b_rings))
        theirs = _klayout(a_rings + b_rings)
        assert (pieces.count(), pieces.exact_area()) == (theirs.count(), theirs.area())

    def test_only_the_groups_the_mesh_reaches_run_a_clipper_pass(self):
        a_rings = _mesh() + _island_bars()
        b_rings = _far_squares(skip=SPECIAL) + _special_squares()
        _, _, tasks, vertices = _union(a_rings, b_rings)
        # one group: the mesh with the abutting, inside, crossing and bridging
        # squares and the bridge island; another: the ring around its island
        assert tasks == 2
        mesh = 4 + 4 * (BARS - 1) ** 2          # the hull and one hole per window
        squares = 4 * 4                          # abutting, inside, crossing, bridging
        ring = 4 + 4                             # the ring's hull and its hole
        islands = 4 + 4
        assert vertices == mesh + squares + ring + islands   # and not one far square

    def test_the_rows_are_the_same_at_every_thread_count(self):
        a_rings = _mesh() + _island_bars()
        b_rings = _far_squares(skip=SPECIAL) + _special_squares()
        a, b = _region(a_rings), _region(b_rings)
        threads_before = _kernel.max_threads()
        answers = {}
        try:
            for threads in (1, 2, 8):                     # loop-ok: three thread counts
                _kernel.set_threads(threads)
                pieces, merged = a.boolean_split(b, "or")
                answers[threads] = (_rows(pieces), merged is None, pieces.exact_area())
        finally:
            _kernel.set_threads(threads_before)
        assert answers[2] == answers[1]
        assert answers[8] == answers[1]


@pytest.mark.parametrize("op", ["and", "not"])
def test_the_other_booleans_keep_their_split(op):
    """``&`` and ``-`` of the same operands still answer the merge's point set."""
    a_rings = _mesh() + _island_bars()
    b_rings = _far_squares(skip=SPECIAL) + _special_squares()
    a, b = _region(a_rings), _region(b_rings)
    pieces, _ = a.boolean_split(b, op)
    theirs = _klayout(a_rings) & _klayout(b_rings) if op == "and" else _klayout(a_rings) - _klayout(b_rings)
    assert pieces.exact_area() == theirs.area()
