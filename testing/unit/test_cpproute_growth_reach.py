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
"""A growth's box shortcut takes another row's reach from its corner mode.

The route's sizer answers a rectangle grown by ``d`` as the grown
rectangle -- no swept ring, no union -- when nothing another row's answer
can reach meets it. That reach used to be 11 offsets from every other
row's box in every mode (the no_limit miter, the farthest any mode
builds). In a dense metal layer that kept almost every rectangle beside
an L-shaped wire on the swept path: the growth half of the wide-line
opening of greyhound_09's Metal1 (2.5 M rows, nearly all rectangles) took
42 s. ``bridge/sizer.cpp`` (``growth_reach``) now bounds an isotropic
growth's reach by its mode: ``(d + 1) sqrt(1 + max(k, 1)^2) + 80`` dbu, k
the mode's miter reach.

Held here, rectangles placed at, just inside and just outside every
mode's bound around polygons whose corners build the farthest points --
right-angle and acute convex corners, concave notches, 45-degree edges
beside axis ones, near-45-degree turns whose miters slide -- grown in
every mode:

- the rows are the same with the bound and without it (the switch
  ``_kernel._tight_growth_reach``): a rectangle answered alone is never
  one a neighbour's ring reaches;
- the answer is KLayout 0.30.9's: exactly for rectilinear and 45-degree
  sets, within a dbu otherwise (as point sets: the rows are compared with
  the 11-offset answer's, not KLayout's polygon count).
"""

import math

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 10 << 16
MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit")
#: the miter reach k of each mode (bridge/sizer.cpp, reach_of)
REACH = (0.0, math.sqrt(2) - 1, 1.0, math.sqrt(2) + 1, 10.0)

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _bound(d, mode):
    """The reach the sizer now assumes for an isotropic growth by ``d``."""
    k = max(1.0, REACH[MODES.index(mode)])
    return math.ceil((d + 1) * math.sqrt(1 + k * k) + 80)


#: polygons whose grown corners reach farthest, each at the origin's side
CORES = {
    "L": [(0, 0), (4000, 0), (4000, 1000), (1000, 1000), (1000, 4000), (0, 4000)],
    "acute": [(0, 0), (4000, 0), (0, 600)],
    "spike_45": [(0, 0), (4000, 0), (4000, 4000)],
    "notch": [(0, 0), (4000, 0), (4000, 4000), (2000, 1500), (0, 4000)],
    "octagon_45": [(1000, 0), (3000, 0), (4000, 1000), (4000, 3000), (3000, 4000),
                   (1000, 4000), (0, 3000), (0, 1000)],
    # a 45-degree edge beside one 0.58 degrees off it, turning either way:
    # outside the straight band (sine 0.0101), so the miter slides by the
    # 45-degree edge's rounding
    "near_45": [(0, 0), (6000, 0), (6000, 600), (3000, 3600), (60, 6600), (0, 6600)],
    "near_45_b": [(0, 0), (6000, 0), (6000, 600), (3000, 3600), (0, 6540)],
}
#: the cores with axis and 45-degree edges only: KLayout's answer exactly
EXACT = {"L", "spike_45", "octagon_45"}


def _field(core, d, mode):
    """The core polygon with rectangles around it at gaps from its box just
    under, at and just over the bound (and twice the offset, and 12
    offsets), on every side and off two corners; each rectangle apart from
    the others even once grown."""
    xs = [p[0] for p in core]
    ys = [p[1] for p in core]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    rings = [core]
    reach = _bound(d, mode)
    pitch = 700 + 2 * d + 400
    gaps = (2 * d - 1, 2 * d + 1, reach + d - 2, reach + d, reach + d + 2, 12 * d)
    for i, gap in enumerate(gaps):  # loop-ok: fixture
        along = i * pitch
        rings.append(_rect(x1 + gap, y0 + along, x1 + gap + 300, y0 + along + 700))
        rings.append(_rect(x0 - gap - 300, y0 + along, x0 - gap, y0 + along + 700))
        rings.append(_rect(x0 + along, y1 + gap, x0 + along + 700, y1 + gap + 300))
        rings.append(_rect(x0 + along, y0 - gap - 300, x0 + along + 700, y0 - gap))
    # off two corners, where a miter points
    for gap in (reach + d - 2, reach + d + 2):  # loop-ok: fixture
        rings.append(_rect(x1 + gap, y1 + gap, x1 + gap + 300, y1 + gap + 300))
        rings.append(_rect(x0 - gap - 300, y0 - gap - 300, x0 - gap, y0 - gap))
    return rings


def _region(rings):
    """Our merged region of the rings (counter-clockwise hulls), each
    reversed to the product's clockwise convention."""
    product = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in product for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in product for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in product], dtype=np.int64)
    return _kernel.Region.from_spans(KEY, xs, ys, sizes, clockwise=True)


def _klayout_region(rings):
    """KLayout's merged region of the same rings: a clockwise ring is a hole
    of the counter-clockwise ring before it."""
    polygons = []
    for ring in rings:  # loop-ok: test oracle
        points = [kdb.Point(x, y) for x, y in ring]
        area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                   in zip(ring, ring[1:] + ring[:1]))
        if area > 0:
            polygons.append(kdb.Polygon(points, True))
        else:
            polygons[-1].insert_hole(points, True)
    out = kdb.Region()
    for poly in polygons:  # loop-ok: test oracle
        out.insert(poly)
    return out.merged()


def _as_klayout(region):
    """Our region's polygons as a KLayout region (one polygon per row)."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _rows(region):
    """A region's rows as a sorted list of vertex cycles, each started at its
    smallest vertex (a box sized as a box and the same box out of a union
    start their rings at different corners)."""
    x, y, sizes = region.rings()
    rows, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        first = ring.index(min(ring))
        rows.append(tuple(ring[first:] + ring[:first]))
        at += n
    return sorted(rows)


def _grown(rings, d, mode, tight):
    """Our growth of ``rings`` by ``d`` with the bound on or off."""
    before = _kernel._tight_growth_reach(tight)  # pylint: disable=protected-access
    try:
        out, refusal = _region(rings).sized(d, d, MODES.index(mode))
    finally:
        _kernel._tight_growth_reach(before)  # pylint: disable=protected-access
    assert refusal == 0
    return out


@pytest.mark.parametrize("d", [150, 195, 1000])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(CORES))
def test_the_mode_reach_gives_the_same_rows(name, mode, d):
    """Same rows with the mode's bound and with 11 offsets, and both are
    KLayout's growth (exact for rectilinear / 45-degree cores, within a
    dbu for the others)."""
    rings = _field(CORES[name], d, mode)
    tight = _grown(rings, d, mode, True)
    loose = _grown(rings, d, mode, False)
    assert _rows(tight) == _rows(loose)
    theirs = _klayout_region(rings).sized(d, d, MODES.index(mode))
    xor = _as_klayout(tight).merged() ^ theirs
    if name in EXACT:
        assert xor.is_empty()
    else:
        assert xor.sized(-1).is_empty()


def test_a_dense_field_answers_most_rectangles_as_rectangles():
    """Rectangles 0.48 um apart around L-shaped wires, grown by 0.15 um in
    square mode: with the bound, a rectangle 0.5 um from an L is answered
    alone; the rows equal the 11-offset answer's."""
    rings = []
    for i in range(30):  # loop-ok: fixture
        for j in range(30):  # loop-ok: fixture
            x, y = i * 1000, j * 1000
            if (i + j) % 7 == 0:
                rings.append([(x, y), (x + 600, y), (x + 600, y + 200), (x + 200, y + 200),
                              (x + 200, y + 600), (x, y + 600)])
            else:
                rings.append(_rect(x, y, x + 520, y + 520))
    tight = _grown(rings, 150, "square_limit", True)
    loose = _grown(rings, 150, "square_limit", False)
    assert _rows(tight) == _rows(loose)
    theirs = _klayout_region(rings).sized(150)
    assert (_as_klayout(tight).merged() ^ theirs).is_empty()


def _frame(x0, y0, x1, y1, wall, teeth):
    """A hollow frame (hull and hole) whose inner side carries ``teeth``
    small notches, so both rings have many vertices: a power ring around a
    block."""
    hull = _rect(x0, y0, x1, y1)
    hole = [(x0 + wall, y0 + wall)]
    step = (x1 - x0 - 2 * wall) // (2 * teeth + 1)
    x = x0 + wall
    for _ in range(teeth):  # loop-ok: fixture
        x += step
        hole += [(x, y0 + wall), (x, y0 + wall + 200), (x + step, y0 + wall + 200),
                 (x + step, y0 + wall)]
        x += step
    hole += [(x1 - wall, y0 + wall), (x1 - wall, y1 - wall), (x0 + wall, y1 - wall)]
    return [hull, hole[::-1]]


@pytest.mark.parametrize("teeth", [0, 12])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("d", [150, 600])
def test_rectangles_inside_a_frame_are_tested_against_its_edges(mode, d, teeth):
    """A frame whose box covers every rectangle of a field -- a plain one
    (a four-vertex hull and hole, as a power ring comes out of a shrink)
    and a toothed one: with the frame indexed edge by edge, rectangles far
    from its walls are answered alone, those within its reach of a wall
    are not; the rows equal the whole-box answer's and the growth is
    KLayout's."""
    rings = _frame(-3000, -3000, 33000, 33000, 1000, teeth)
    for i in range(16):  # loop-ok: fixture
        for j in range(16):  # loop-ok: fixture
            x, y = -1700 + i * 2000, -1700 + j * 2000
            rings.append(_rect(x, y, x + 520, y + 520))
    tight = _grown(rings, d, mode, True)
    loose = _grown(rings, d, mode, False)
    assert _rows(tight) == _rows(loose)
    theirs = _klayout_region(rings).sized(d, d, MODES.index(mode))
    xor = _as_klayout(tight).merged() ^ theirs
    assert xor.is_empty() if mode in ("square_limit", "acute_limit", "no_limit") \
        else xor.sized(-1).is_empty()
