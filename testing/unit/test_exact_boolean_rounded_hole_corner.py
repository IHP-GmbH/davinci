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
"""A hole corner a rounded crossing puts outside its outer is put on the outer.

A = a box with its lower-left corner cut by a sloped edge; B = a frame
whose lower-left corner lies 0.4 dbu OUTSIDE that sloped edge. In exact
geometry ``A - B``'s thin border strip is cut at that corner by a sliver
thinner than a dbu. Both crossings of the frame's edges with the sloped
edge round onto the frame's corner, and the exact boolean answered A's
outline unchanged with the frame as its hole -- a hole whose corner lies
outside its hull: exporting it raised "a hole has no contour edge to its
left", and inside a larger scene the hole was lost and the answer kept the
frame's whole area (21,892 dbu^2 too much).

What is pinned: the answer's outer passes through the frame's corner (the
strip pinched to that point, KLayout's answer), the export works, the area
is KLayout's 4,181 dbu^2 (the exact value is 4,180.6), and the frame's own
hole comes back as an island; ``and`` keeps its answer, and a Manhattan
twin of the scene is answered as before.
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 1 << 16
A = [(-2240, 1626), (-2244, 1631), (-2244, 1815), (-2106, 1815), (-2106, 1626)]
FRAME = [(-2242, 1628), (-2242, 1813), (-2108, 1813), (-2108, 1628)]
FRAME_HOLE = [(-2198, 1689), (-2152, 1689), (-2152, 1752), (-2198, 1752)]


def _region(rings, holes=()):
    """A merged region: each ring an outer, then ``holes`` wound against them (read by from_spans)."""
    def wound(ring, clockwise):
        a2 = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1]))  # loop-ok: fixture
        return ring if (a2 < 0) == clockwise else ring[::-1]

    all_rings = [wound(r, True) for r in rings] + [wound(h, False) for h in holes]  # loop-ok: fixture
    x = np.array([p[0] for r in all_rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in all_rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in all_rings], dtype=np.int64)        # loop-ok: fixture
    return _kernel.Region.from_spans(KEY, x, y, sizes, clockwise=True)


def _rings(region):
    """The region's hull-and-hole rings as lists of (x, y)."""
    x, y, sizes = region.hull_and_hole_rings()[:3]
    out, at = [], 0
    for n in sizes.tolist():                              # loop-ok: fixture
        out.append(list(zip(x[at:at + n].tolist(), y[at:at + n].tolist())))
        at += n
    return out


@pytest.mark.parametrize("split", [False, True])
def test_the_outer_passes_through_the_rounded_hole_corner(split):
    a, b = _region([A]), _region([FRAME], [FRAME_HOLE])
    got = a.boolean_split(b, "not")[0] if split else a.boolean(b, "not")
    got.rings()                                           # the export no longer refuses the hole
    assert got.exact_area() == 4181
    assert got.count() == 2, "the pinched border strip and the frame's hole as an island"
    rings = _rings(got)
    hulls = [r for r in rings if len(r) == 6]             # A's five corners and the frame's corner
    assert len(hulls) == 1 and (-2242, 1628) in hulls[0]
    assert sorted(len(r) for r in rings) == [4, 4, 6], "the hull, the frame as its hole, the island"


def test_and_keeps_its_answer():
    a, b = _region([A]), _region([FRAME], [FRAME_HOLE])
    got = a.boolean(b, "and")
    assert got.exact_area() == (134 * 185) - (46 * 63)
    assert sorted(len(r) for r in _rings(got)) == [4, 4]


def test_a_manhattan_twin_is_answered_as_before():
    """A's corner cut square instead of sloped: no crossing rounds, the frame is a plain hole of A."""
    square = [(-2244, 1626), (-2244, 1815), (-2106, 1815), (-2106, 1626)]
    got = _region([square]).boolean(_region([FRAME], [FRAME_HOLE]), "not")
    got.rings()
    assert got.exact_area() == 138 * 189 - 134 * 185 + 46 * 63
    assert sorted(len(r) for r in _rings(got)) == [4, 4, 4]
