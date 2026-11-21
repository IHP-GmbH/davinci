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
"""Merges of rings that cross themselves: each polygon filled by itself, then the union -- and never a raise.

A ring that crosses itself (a figure-8) winds -1 in its smaller lobe once it
is oriented by its signed area. KLayout fills each polygon by itself (a point
is inside a polygon when the polygon winds around it at all) and then unions
the polygons, so the lobe is material wherever it lies. A single non-zero
union of every ring SUMS the windings instead: where another ring (+1) covers
the lobe (-1) the sum is 0 and that part of the lobe was cut out. The merge of
rings (``Region.from_rings(merge=True)``) did that -- the answer then held a
"hole" its hull does not surround, and reading its rings raised ``a hole has
no contour edge to its left``; where the lobe stuck out of the other ring the
merge answered without raising but lost the covered area (``lobe_cut_out``:
37 dbu^2). The merge of spans already resolved such a ring by itself first;
both merges now do.

``stranded_hole`` is the rarer case behind the same raise: with the lobes
resolved, rounding the crossings of several sloped edges within one pixel
leaves a hole vertex a pixel outside its hull. The merge now places such a
hole at once, as a command's answer already did, so no later reader of its
rings raises.

The oracles are KLayout 0.30.9's merges of the same rings, stored (hull and
holes per polygon). Two engines round off-grid crossings differently, so the
test asks what the deck gate asks of an exact rule: inside and outside agree
at every point more than 1 dbu from both answers' boundaries (a difference
thinner than 2 dbu is a rounding sliver), sampled on a quarter-dbu lattice.
Nothing below is derived from this engine's own output.
"""

import math

import numpy as np
import pytest

from davinci import _kernel

# THE ROUTE IS THE HOST: both merges are the C++ route's.
pytestmark = pytest.mark.host

KEY = 1 << 16

# counter-clockwise rings, as drawn (fuzzed random quads and triangles on a small lattice, reduced)
CASES = {
    "lobe_under_triangle": [[(1, 4), (2, 1), (7, 2), (0, 2)], [(1, 0), (5, 5), (0, 4)]],
    "lobe_under_triangle_swapped": [[(1, 0), (5, 5), (0, 4)], [(1, 4), (2, 1), (7, 2), (0, 2)]],
    "two_figure8": [[(4, 1), (0, 2), (1, 6), (1, 0)], [(0, 5), (2, 0), (5, 0)], [(1, 0), (5, 1), (0, 4)],
                    [(1, 0), (3, 5), (0, 3), (2, 4)]],
    "figure8_fan": [[(3, 9), (10, 10), (1, 9), (7, 9)], [(0, 2), (10, 3), (1, 7), (4, 10)], [(6, 2), (8, 1), (2, 8)],
                    [(2, 10), (0, 1), (3, 9)]],
    "stranded_hole": [[(6, 9), (5, 12), (1, 9), (9, 1)], [(0, 3), (11, 2), (5, 0), (14, 15)],
                      [(7, 14), (5, 7), (1, 4), (2, 0)], [(14, 6), (3, 16), (4, 12)]],
    "lobe_cut_out": [[(17, 29), (7, 10), (25, 6)], [(29, 22), (16, 2), (20, 18), (26, 6)]],
    "figure8_alone": [[(1, 4), (2, 1), (7, 2), (0, 2)]],
    "figure8_apart": [[(1, 4), (2, 1), (7, 2), (0, 2)], [(20, 0), (25, 5), (19, 4)]],
    # a Manhattan figure-8 (lobes 20x20 and 10x10, crossing at (20, 10)) whose -1 lobe a box covers, the box also
    # overlapping the +1 lobe: the summed winding is 0 on the covered lobe (area 675, boundary 180), KLayout's merge
    # 775 / 140
    "covered_lobe_box_over_both": [[(0, 10), (30, 10), (30, 0), (20, 0), (20, 30), (0, 30)],
                                   [(15, -5), (35, -5), (35, 15), (15, 15)]],
    "covered_lobe_eight_reversed": [[(0, 30), (20, 30), (20, 0), (30, 0), (30, 10), (0, 10)],
                                    [(15, -5), (35, -5), (35, 15), (15, 15)]],
}

# KLayout 0.30.9: the rings of each case inserted into one Region and merged -- (hull, [holes]) per polygon
KLAYOUT = {
    "covered_lobe_box_over_both": [([(15, -5), (15, 10), (0, 10), (0, 30), (20, 30), (20, 15), (35, 15), (35, -5)],
                                    [])],
    "covered_lobe_eight_reversed": [([(15, -5), (15, 10), (0, 10), (0, 30), (20, 30), (20, 15), (35, 15), (35, -5)],
                                     [])],
    "figure8_alone": [([(2, 1), (2, 2), (0, 2), (1, 4), (2, 2), (7, 2)], [])],
    "figure8_apart": [([(2, 1), (2, 2), (0, 2), (1, 4), (2, 2), (7, 2)], []), ([(20, 0), (19, 4), (25, 5)], [])],
    "figure8_fan": [([(8, 1), (6, 2), (6, 3), (0, 2), (0, 3), (1, 5), (1, 7), (2, 8), (2, 9), (3, 9), (4, 10), (4, 9),
                      (3, 9), (3, 7), (2, 7), (2, 6), (4, 6), (10, 3), (7, 3)], [])],
    "lobe_cut_out": [([(16, 2), (17, 8), (7, 10), (17, 29), (23, 13), (29, 22), (26, 6), (23, 12), (25, 6),
                       (19, 7)], [])],
    "lobe_under_triangle": [([(1, 0), (0, 2), (0, 4), (5, 5), (3, 2), (7, 2), (2, 1)], [])],
    "lobe_under_triangle_swapped": [([(1, 0), (0, 2), (0, 4), (5, 5), (3, 2), (7, 2), (2, 1)], [])],
    "stranded_hole": [([(2, 0), (1, 3), (1, 4), (2, 5), (4, 6), (1, 9), (5, 12), (4, 12), (3, 16), (7, 13), (9, 11),
                        (14, 15), (11, 9), (14, 6), (10, 8), (8, 4), (8, 2), (11, 2), (9, 1), (5, 0), (6, 2), (3, 3)],
                       [[(6, 2), (8, 2), (7, 3)], [(6, 9), (8, 10), (6, 10)], [(6, 10), (6, 11), (5, 11)]])],
    "two_figure8": [([(1, 0), (1, 2), (0, 2), (0, 4), (1, 4), (1, 3), (2, 3), (2, 2), (4, 1), (5, 0)], [])],
}


def _clockwise_stream(rings):
    """The product ring stream of counter-clockwise rings: each reversed (clockwise is material), int64."""
    x = np.array([p[0] for r in rings for p in reversed(r)], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in reversed(r)], dtype=np.int64)
    s = np.array([len(r) for r in rings], dtype=np.int64)
    return x, y, s


def _split(x, y, sizes):
    """A ring stream as a list of point lists."""
    out, at = [], 0
    for n in sizes.tolist():
        out.append(list(zip(x[at:at + n].tolist(), y[at:at + n].tolist())))
        at += n
    return out


def _inside(rings, px, py):
    """Even-odd point-in-region over every ring (a hull and its holes alike): the region's point set."""
    inside = False
    for ring in rings:
        n = len(ring)
        for k in range(n):
            (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % n]
            if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
                inside = not inside
    return inside


def _distance(rings, px, py):
    """The distance from a point to the nearest edge of any ring."""
    best = math.inf
    for ring in rings:
        n = len(ring)
        for k in range(n):
            (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / length2))
            best = min(best, math.hypot(px - x0 - t * dx, py - y0 - t * dy))
    return best


def _disagreements(ours, theirs):
    """Lattice points (quarter dbu, offset off the grid) more than 1 dbu from both boundaries where the answers differ."""
    every = [p for r in ours + theirs for p in r]
    x_lo, x_hi = min(p[0] for p in every) - 2, max(p[0] for p in every) + 2
    y_lo, y_hi = min(p[1] for p in every) - 2, max(p[1] for p in every) + 2
    bad = []
    for i in range(int((x_hi - x_lo) * 4)):
        px = x_lo + 0.125 + i * 0.25
        for j in range(int((y_hi - y_lo) * 4)):
            py = y_lo + 0.125 + j * 0.25
            if _inside(ours, px, py) == _inside(theirs, px, py):
                continue
            if _distance(ours, px, py) > 1.0 and _distance(theirs, px, py) > 1.0:
                bad.append((px, py))
    return bad


def _klayout_rings(name):
    """KLayout's answer for a case as one list of rings (hulls and holes)."""
    return [ring for hull, holes in KLAYOUT[name] for ring in [hull] + holes]


def _merged(route, rings):
    """The merge of a case by one route: ``rings`` (from_rings, merge=True) or ``spans`` (from_spans)."""
    x, y, s = _clockwise_stream(rings)
    if route == "rings":
        return _kernel.Region.from_rings(KEY, x, y, s, merge=True)
    return _kernel.Region.from_spans(KEY, x, y, s, clockwise=True)


@pytest.mark.parametrize("route", ["rings", "spans"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_merge_fills_each_ring_by_itself(name, route):
    """Inside and outside as KLayout's merge, beyond 1 dbu of either boundary; the rings export (no raise)."""
    merged = _merged(route, CASES[name])
    assert merged.exportable()
    merged.rings()  # raised "a hole has no contour edge to its left" on lobe_under_triangle and stranded_hole
    ours = _split(*merged.hull_and_hole_rings())
    # no polygon count: in lobe_cut_out KLayout's rounding joins a lobe's tip to the triangle through a 1-dbu
    # neck that this merge leaves a fraction of a dbu apart -- the same point set within the gate's 1 dbu
    assert _disagreements(ours, _klayout_rings(name)) == []


def test_lobe_cut_out_keeps_the_covered_lobe():
    """The covered lobe's 37 dbu^2 are material: the doubled area is KLayout's within the rounding of crossings."""
    merged = _merged("rings", CASES["lobe_cut_out"])
    ours = _split(*merged.hull_and_hole_rings())
    ours_area2 = abs(sum(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(r, r[1:] + r[:1])) for r in ours))
    hull = KLAYOUT["lobe_cut_out"][0][0]
    klayout_area2 = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1])))
    assert abs(ours_area2 - klayout_area2) < 20
