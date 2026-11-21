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
"""Merges far from the origin answer what they answer at the origin; totals past int64 fail cleanly.

The C++ route accepts coordinates within +-2^60. Every orientation test in
its merges reads the sign of a ring's area, and that area used to be summed
as ``(y1 + y2) * (x2 - x1)`` in doubles: once |y| passed about 2^51 the y sums
lost their low bits and the sign was noise. Measured before the fix, on these
scenes moved along y: a triangle at y = -2^52 wound negative and cancelled out
of the union (``rand12``), a box over a triangle at y = 2^54 gained a phantom
hole (``triangle``), two boxes at y = -2^58 came back wound the wrong way
(``two_boxes``), a figure-8's covered lobe was cut out again at y = 2^58
(``fig8_box``). Moves along x never mattered (x enters only as a difference),
and nothing changed within +-2^50.

What is pinned: each scene merged at the origin equals KLayout 0.30.9's merge
(stored below: hulls clockwise, holes counter-clockwise, each ring compared
from its lowest vertex with its direction kept, so a ring wound the wrong way
fails), and the same scene moved along y, along x, or both, up to 2^59, merged
and moved back, is the same answer -- through the rings merge, the spans merge
and the keyhole export. The antenna totals (area and boundary per component)
of the Manhattan scenes are KLayout's area and perimeter wherever the scene
lies, with the C++ sweep.

THE TOTALS PAST INT64. A component's area or boundary length is an int64. A
box of 2^31 x 2^31 dbu (area 2^62) came out of the merge path as -2^62 (twice
its area wrapped, then its absolute value wrapped again), and a box of
2^32 x 2^32 (area 2^64) raised ``index -1 is out of bounds`` from inside the
area sum. The first is now exact; the second raises OverflowError, saying why.
"""

import numpy as np
import pytest

from davinci import _kernel

# THE ROUTE IS THE HOST: the merges and the totals are the C++ route's.
pytestmark = pytest.mark.host

# rings as drawn (either winding: each input polygon is filled by itself)
SCENES = {
    "fig8_box": [[(0, 10), (30, 10), (30, 0), (20, 0), (20, 30), (0, 30)], [(15, -5), (35, -5), (35, 15), (15, 15)]],
    "frame_holes": [[(0, 0), (30, 0), (30, 30), (0, 30)], [(5, 10), (10, 10), (10, 5), (5, 5)]],
    "keyhole": [[(0, 0), (10, 0), (10, 10), (0, 10), (0, 3), (3, 3), (3, 7), (7, 7), (7, 3), (0, 3)]],
    "rand10": [[(2, 49), (12, 48), (2, 48)], [(39, 21), (56, 21), (56, 33), (39, 33)],
               [(17, 7), (27, 7), (27, 18), (22, 18), (22, 29), (17, 29)], [(22, 71), (26, 71), (26, 51), (22, 51)],
               [(14, 67), (38, 67), (38, 54), (62, 54), (62, 41), (14, 41)],
               [(28, 69), (40, 69), (40, 57), (52, 57), (52, 45), (28, 45)]],
    "rand12": [[(30, 15), (47, 16), (26, 14)], [(1, 4), (25, 5), (5, 12)], [(48, 22), (70, 23), (51, 36)],
               [(7, 62), (24, 62), (24, 45), (7, 45)]],
    "thin": [[(0, 0), (1000, 0), (1000, 1), (0, 1)], [(500, 0), (1500, 0), (1500, 1), (500, 1)]],
    "triangle": [[(0, 0), (10, 0), (0, 7)], [(3, 1), (9, 1), (9, 4), (3, 4)]],
    "two_boxes": [[(0, 0), (10, 0), (10, 10), (0, 10)], [(5, 5), (15, 5), (15, 15), (5, 15)]],
}

# KLayout 0.30.9: the rings of each scene inserted into one Region and merged -- (hull, [holes]) per polygon
KLAYOUT = {
    "fig8_box": [([(15, -5), (15, 10), (0, 10), (0, 30), (20, 30), (20, 15), (35, 15), (35, -5)], [])],
    "frame_holes": [([(0, 0), (0, 30), (30, 30), (30, 0)], [])],
    "keyhole": [([(0, 0), (0, 10), (10, 10), (10, 0)], [[(3, 3), (7, 3), (7, 7), (3, 7)]])],
    "rand10": [([(2, 48), (2, 49), (12, 48)], []),
               ([(14, 41), (14, 67), (22, 67), (22, 71), (26, 71), (26, 67), (28, 67), (28, 69), (40, 69), (40, 57),
                 (52, 57), (52, 54), (62, 54), (62, 41)], []),
               ([(17, 7), (17, 29), (22, 29), (22, 18), (27, 18), (27, 7)], []),
               ([(39, 21), (39, 33), (56, 33), (56, 21)], [])],
    "rand12": [([(1, 4), (5, 12), (25, 5)], []), ([(7, 45), (7, 62), (24, 62), (24, 45)], []),
               ([(26, 14), (30, 15), (47, 16)], []), ([(48, 22), (51, 36), (70, 23)], [])],
    "thin": [([(0, 0), (0, 1), (1500, 1), (1500, 0)], [])],
    "triangle": [([(0, 0), (0, 7), (4, 4), (9, 4), (9, 1), (10, 0)], [])],
    "two_boxes": [([(0, 0), (0, 10), (5, 10), (5, 15), (15, 15), (15, 5), (10, 5), (10, 0)], [])],
}

MANHATTAN = ["fig8_box", "frame_holes", "keyhole", "thin", "two_boxes"]

# (dx, dy): along y both ways, along x, and both; every scene stays within +-2^60
MOVES = [(0, 1 << 52), (0, -(1 << 52)), (0, 1 << 56), (0, -(1 << 56)), (0, (1 << 59) - 128), (0, -(1 << 59)),
         ((1 << 59) - 128, 0), ((1 << 59) - 128, (1 << 59) - 128), (-(1 << 59), -(1 << 59))]


def _stream(rings, dx=0, dy=0):
    """int64 (x, y, sizes) columns of a scene moved by (dx, dy)."""
    x = np.array([p[0] + dx for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] + dy for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)           # loop-ok: fixture
    return x, y, sizes


def _canonical(x, y, sizes, dx=0, dy=0):
    """The rings moved back by (dx, dy), each from its lowest vertex with its direction kept, sorted."""
    rings, at = [], 0
    for n in sizes.tolist():
        ring = [(int(a) - dx, int(b) - dy) for a, b in zip(x[at:at + n].tolist(), y[at:at + n].tolist())]
        at += n
        k = ring.index(min(ring))
        rings.append(tuple(ring[k:] + ring[:k]))
    return sorted(rings)


def _klayout_canonical(name):
    """KLayout's answer for a scene in the same form (hulls clockwise, holes counter-clockwise)."""
    rings = []
    for hull, holes in KLAYOUT[name]:
        for ring in [hull] + holes:
            k = ring.index(min(ring))
            rings.append(tuple(ring[k:] + ring[:k]))
    return sorted(rings)


def _merged(route, rings, dx, dy):
    """A scene moved by (dx, dy) merged by one route."""
    x, y, sizes = _stream(rings, dx, dy)
    if route == "spans":
        return _kernel.Region.from_spans(0, x, y, sizes, clockwise=False)
    return _kernel.Region.from_rings(0, x, y, sizes, merge=True)


@pytest.mark.parametrize("route", ["rings", "spans"])
@pytest.mark.parametrize("name", sorted(SCENES))
def test_the_merge_at_the_origin_is_klayouts(name, route):
    merged = _merged(route, SCENES[name], 0, 0)
    assert _canonical(*merged.hull_and_hole_rings()) == _klayout_canonical(name)


@pytest.mark.parametrize("dx, dy", MOVES)
@pytest.mark.parametrize("route", ["rings", "spans"])
@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_moved_scene_merges_to_the_same_rings(name, route, dx, dy):
    """Hulls clockwise and holes counter-clockwise wherever the scene lies: KLayout's answer, moved."""
    merged = _merged(route, SCENES[name], dx, dy)
    assert _canonical(*merged.hull_and_hole_rings(), dx, dy) == _klayout_canonical(name)


@pytest.mark.parametrize("dx, dy", MOVES)
@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_moved_scene_exports_the_same_keyhole_rings(name, dx, dy):
    want = _canonical(*_merged("rings", SCENES[name], 0, 0).rings())
    assert _canonical(*_merged("rings", SCENES[name], dx, dy).rings(), dx, dy) == want


def _klayout_totals(name):
    """KLayout's merged area and perimeter of a Manhattan scene, from its stored rings."""
    area2 = perimeter = 0
    for hull, holes in KLAYOUT[name]:
        for ring in [hull] + holes:
            pairs = list(zip(ring, ring[1:] + ring[:1]))
            area2 += sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairs)
            perimeter += sum(abs(x1 - x0) + abs(y1 - y0) for (x0, y0), (x1, y1) in pairs)
    return [abs(area2) // 2], [perimeter]


def _totals(rings, dx=0, dy=0):
    """A scene's totals as one component: the compiled component sweep
    itself (``_kernel.component_totals``, host columns)."""
    x, y, sizes = _stream(rings, dx, dy)
    got = _kernel.component_totals(x, y, sizes, np.zeros(len(rings), dtype=np.int64), 1, True)
    if isinstance(got, str):
        return "declined", got          # the sweep hands the scene to the general merge
    return np.asarray(got[0]).tolist(), np.asarray(got[1]).tolist()


@pytest.mark.parametrize("dx, dy", [(0, 0)] + MOVES)
@pytest.mark.parametrize("sweep", [True])
@pytest.mark.parametrize("name", MANHATTAN)
def test_totals_of_a_moved_scene_are_klayouts(name, sweep, dx, dy):
    got = _totals(SCENES[name], dx, dy)
    if name == "fig8_box":
        # a ring crossing itself is not the sweep's: it declines, and the
        # general merge answers it
        assert got == ("declined", "ring crosses itself")
        return
    assert got == _klayout_totals(name)


@pytest.mark.parametrize("sweep", [True])
def test_an_area_of_two_to_the_62_is_exact(sweep):
    """A box of 2^31 x 2^31 dbu: the merge path answered -2^62 (twice the area wrapped to -2^63)."""
    side = 1 << 31
    assert _totals([[(0, 0), (side, 0), (side, side), (0, side)]]) == ([1 << 62], [4 * side])


@pytest.mark.parametrize("sweep", [True])
def test_an_area_past_int64_raises_overflow_error(sweep):
    """A box of 2^32 x 2^32 dbu (area 2^64): no int64 holds it -- an OverflowError, not a crash or a wrap."""
    half = 1 << 31
    with pytest.raises(OverflowError, match="int64"):
        _totals([[(-half, -half), (half, -half), (half, half), (-half, half)]])
