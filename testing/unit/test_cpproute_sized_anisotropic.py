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
"""An anisotropic sizing takes its corner mode like an isotropic one.

The route's sizer (``Region.sized(dx, dy, mode)``) used to square every
corner of an offset with ``dx != dy``, whatever the mode. KLayout 0.30.9
cuts it by the mode: a cut corner runs on by the mode's reach times the
edge's own offset, so a diamond bevels a box's corners from one moved end
to the other, and an octagon chamfers them until one axis' offset is
2.414 times the other's, when the shorter run-on reaches the corner and the
box stays a box. Held here against KLayout's flat ``sized`` of the same
polygons, every mode, growth and shrink, both axes moving, one axis tiny,
one axis zero:

- rectilinear and 45-degree polygons EXACTLY (empty XOR, equal counts) --
  boxes alone and together, L, U, T, a comb, a donut, triangles, a
  hexagon, a 45-degree notch;
- sloped polygons within 1 dbu (the XOR opened by 1 dbu is empty): their
  vertices are constructed points, rounded once, and a crossing the union
  makes of two such edges may land a dbu from KLayout's;
- a crack whose apex turns by less than the straight band, where KLayout
  adds no corner when the offset's stretch is small ((-100, -1)) and cuts
  it when it is not ((-60, -25)).
"""

import math

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16
MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit")

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _polygon(n, radius, phase):
    """A regular n-gon (counter-clockwise) on the grid."""
    return [(round(radius * math.cos(phase + 2 * math.pi * k / n)),
             round(radius * math.sin(phase + 2 * math.pi * k / n)))
            for k in range(n)]  # loop-ok: fixture


EXACT_SHAPES = {
    "box": [_rect(0, 0, 1000, 500)],
    "two_boxes": [_rect(0, 0, 1000, 500), _rect(5000, 0, 5300, 2000)],
    "L": [[(0, 0), (600, 0), (600, 200), (200, 200), (200, 600), (0, 600)]],
    "U": [[(0, 0), (1000, 0), (1000, 1000), (600, 1000), (600, 300),
           (400, 300), (400, 1000), (0, 1000)]],
    "T": [[(0, 0), (900, 0), (900, 200), (550, 200), (550, 800), (350, 800),
           (350, 200), (0, 200)]],
    "comb": [[(0, 0), (3000, 0), (3000, 400), (2600, 400), (2600, 200),
              (2400, 200), (2400, 400), (1600, 400), (1600, 133), (1400, 133),
              (1400, 400), (0, 400)]],
    "donut": [_rect(0, 0, 1000, 1000), _rect(300, 300, 700, 700)[::-1]],
    "triangle_45": [[(0, 0), (1000, 0), (0, 1000)]],
    "hexagon_45": [[(0, 300), (300, 0), (700, 0), (1000, 300), (1000, 700),
                    (700, 1000), (300, 1000), (0, 700)]],
    "notch_45": [[(0, 0), (1000, 0), (1000, 1000), (500, 500), (0, 1000)]],
    "crack": [[(0, 0), (2000, 0), (2000, 1000), (1003, 1000), (1000, 200),
               (997, 1000), (0, 1000)]],
}

SLOPED_SHAPES = {
    "triangle_acute": [[(0, 0), (2000, 0), (0, 700)]],
    "polygon_64": [_polygon(64, 2000, 0.0)],
    "polygon_16": [_polygon(16, 1500, 0.05)],
    "ring_8": [_polygon(8, 2000, math.pi / 8),
               _polygon(8, 1200, math.pi / 8)[::-1]],
    "sloped_hole": [_rect(0, 0, 3000, 3000),
                    [(800, 800), (1500, 2200), (2200, 900)][::-1]],
    "random": [[(1525, 279), (391, 1031), (-614, 1186), (-1384, 344),
                (-1063, -1160), (290, -1688), (1210, -683)]],
}

OFFSETS = [(-100, -40), (-40, -100), (100, 40), (40, 100), (-60, -25),
           (-37, -50), (100, 1), (-100, -1), (300, 120), (-250, -100),
           (100, 0), (0, -45)]


def _region(rings):
    """Our merged region of ``rings`` (hulls written counter-clockwise, holes
    clockwise), each reversed to the product's clockwise hulls."""
    product = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in product for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in product for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in product], dtype=np.int64)
    return _kernel.Region.from_spans(KEY, xs, ys, sizes, clockwise=True)


def _klayout_region(rings):
    """KLayout's merged region of the same rings."""
    hulls = kdb.Region()
    holes = kdb.Region()
    for ring in rings:  # loop-ok: test oracle
        poly = kdb.Polygon([kdb.Point(x, y) for x, y in ring], True)
        area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                   in zip(ring, ring[1:] + ring[:1]))
        (hulls if area > 0 else holes).insert(poly)
    return (hulls - holes).merged()


def _as_klayout(region):
    """Our region's polygons as a KLayout region (one polygon per row)."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _both(rings, dx, dy, mode):
    """(ours, KLayout's) answers of ``sized(dx, dy, mode)`` on ``rings``."""
    code = MODES.index(mode)
    out, refusal = _region(rings).sized(dx, dy, code)
    assert refusal == 0
    return _as_klayout(out), _klayout_region(rings).sized(dx, dy, code)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dx,dy", OFFSETS)
@pytest.mark.parametrize("name", sorted(EXACT_SHAPES))
def test_rectilinear_and_45_degree_shapes_are_klayouts_exactly(name, dx, dy,
                                                               mode):
    """Every mode, every offset: the same polygons as KLayout, exactly."""
    mine, theirs = _both(EXACT_SHAPES[name], dx, dy, mode)
    assert mine.count() == theirs.count()
    assert (mine.merged() ^ theirs).is_empty()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dx,dy", OFFSETS)
@pytest.mark.parametrize("name", sorted(SLOPED_SHAPES))
def test_sloped_shapes_are_klayouts_within_a_dbu(name, dx, dy, mode):
    """Every mode, every offset: KLayout's answer up to vertices rounded a
    dbu apart -- nothing of the XOR survives an opening by 1 dbu."""
    mine, theirs = _both(SLOPED_SHAPES[name], dx, dy, mode)
    assert (mine.merged() ^ theirs).sized(-1).is_empty()


@pytest.mark.parametrize("dx,dy,square", [(230, 100, False), (241, 100, None),
                                          (242, 100, True), (100, 230, False),
                                          (100, 241, None), (100, 242, True)])
def test_an_octagon_box_squares_past_the_ratio(dx, dy, square):
    """An octagon growth chamfers a box until one offset is more than
    1 / (sqrt 2 - 1) times the other; past it the box stays a box. Two
    boxes far apart, so each is sized as a box where it qualifies. Just
    below the ratio (241: a chamfer of 0.17 dbu) the answer is KLayout's
    whichever way its corners round."""
    rings = [_rect(0, 0, 1000, 500), _rect(10000, 0, 10300, 3000)]
    mine, theirs = _both(rings, dx, dy, "octagon_limit")
    assert (mine.merged() ^ theirs).is_empty()
    if square is not None:
        assert all((p.num_points() == 4) == square for p in mine.each())


@pytest.mark.parametrize("mode", MODES)
def test_a_diamond_bevels_and_the_other_modes_differ(mode):
    """The mode reaches the answer: a box grown by (100, 60) loses 4 x 3,000
    dbu^2 at its corners under diamond (a bevel from one moved end to the
    other), less under octagon, nothing under the others -- as KLayout's."""
    boxes = [_rect(0, 0, 1000, 500), _rect(10000, 0, 10300, 3000)]
    mine, theirs = _both(boxes, 100, 60, mode)
    full = 1200 * 620 + 500 * 3120
    lost = full - mine.area()
    assert lost == full - theirs.area()
    assert (lost > 0) == (mode in ("diamond_limit", "octagon_limit"))
    if mode == "diamond_limit":
        assert lost == 2 * 4 * (100 * 60 // 2)
