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
"""Pieces touching where a vertex lies inside a SLOPED edge merge into one.

The exact merge joins pieces that touch at a point: a vertex shared by both,
or a vertex of one lying on an axis-parallel edge of the other. A vertex on
the interior of a sloped edge was never linked, so the pieces stayed
separate polygons where KLayout 0.30.9 merges them into one -- and an
intra-polygon check then missed what lies across the touch: on a 45-degree
body with an arm whose corner sits on the body's diagonal, ``width(0.03)``
missed the acute wedge between the diagonal and the arm's bottom edge
(299 dbu^2 of KLayout's markers, 153 of them beyond 1 dbu).

Held against KLayout 0.30.9 run here: the merged polygon count and the
merged area exactly (NOT both ways empty), on the wedge, on a convex
six-sided body touched at an interior point of each of its sloped sides
(slopes 1/3, 3, -1), and on a negative control 1 dbu off the side, which
must stay apart in both engines.

On those scenes the exact merge's split pass joins the touches even without
the sloped search, so two more cases guard the search itself: random
touches the split pass leaves apart (the count held), and the geometry core's
own merge, whose stitch has no split pass after it.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.cpproute import region_of
from davinci.settings import settings

pytestmark = pytest.mark.host

# A 45-degree body whose collinear vertices (3120,50) and (3170,100) the
# union drops, an arm whose corner (3120,50) then lies inside the body's
# diagonal, and a flag whose corner (3170,100) does too.
WEDGE = [[(3105, 35), (3120, 50), (3170, 100), (3175, 105), (3175, 35)],
         [(3000, 50), (3000, 60), (3120, 60), (3120, 50)],
         [(3150, 100), (3150, 105), (3170, 105), (3170, 100)]]

# A convex counter-clockwise hexagon with sides of slope 1/3, 3, -1, 1/3,
# 3, -1, and on each side a 100 dbu box outside it whose corner is the
# side's midpoint -- the only point the box shares with the body.
HEXAGON = [(0, 0), (3000, 1000), (4000, 4000), (2000, 6000), (-1000, 5000),
           (-2000, 2000)]
SIDE_BOXES = [(1500, 400, 1600, 500), (3500, 2400, 3600, 2500),
              (3000, 5000, 3100, 5100), (400, 5500, 500, 5600),
              (-1600, 3500, -1500, 3600), (-1100, 900, -1000, 1000)]
TOUCHING = [HEXAGON] + [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                        for x0, y0, x1, y1 in SIDE_BOXES]

# The first side's box moved 1 dbu down: its corner (1500,499) is 1 dbu
# below the side y = x / 3, so it touches nothing.
APART = [HEXAGON, [(1500, 399), (1600, 399), (1600, 499), (1500, 499)]]

# One long side of slope 1/3, a box touching its midpoint, and sixty tiny
# 45-degree triangles far off: the median sloped edge is 10 dbu, so the
# search grid has to grow its cells for the long side to stay a handful of
# entries -- and must still find the touch.
LONG_AND_SHORT = ([[(0, 0), (300000, 100000), (0, 100000)],
                   [(150000, 49900), (150100, 49900), (150100, 50000),
                    (150000, 50000)]]
                  + [[(1000000 + 20 * k, 0), (1000010 + 20 * k, 10),
                      (1000000 + 20 * k, 10)] for k in range(60)])

SCENES = {"wedge": (WEDGE, 1), "hexagon": (TOUCHING, 1), "apart": (APART, 2),
          "long_and_short": (LONG_AND_SHORT, 61)}

# Four overlapping pieces on a 6 dbu grid, found by a random search: with
# the sloped vertex-on-edge search switched off, the exact merge answers
# two pieces touching at a point where the reference answers one polygon.
# The area is 1 dbu^2 off the reference's in every build (a crossing off
# the grid), so the count is what is held.
RANDOM_TOUCHES = [[(0, 2), (2, 0), (1, 4), (0, 6)],
                  [(1, 2), (6, 1), (1, 6)],
                  [(3, 6), (3, 0), (5, 1)],
                  [(4, 4), (5, 3), (5, 6)]]

# Three triangles: the second's corner (4,-5) lies inside the first's
# sloped edge (0,0)-(12,-15), and the third shares the corner (12,-15) with
# the first. The geometry core's own merge stitches a layer only when two
# pieces share a vertex -- hence the third triangle -- and its stitch has
# no split pass after it to join the sloped touch another way, so the
# search alone makes this one ring.
SHARED_CORNER = [[(0, 0), (12, -15), (4, 11)],
                 [(4, -5), (-6, -13), (-2, -18)],
                 [(12, -15), (-3, -27), (5, -37)]]


@pytest.fixture(name="cpp")
def fixture_cpp():
    """The C++ route on the host for the test, the session's afterwards."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _ours_merged(rings):
    """Our exact merge of ``rings`` as a list of rings."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    rx, ry, rs = (list(map(int, v)) for v in _kernel.Region.from_rings(
        1 << 16, x, y, sizes, merge=True).rings())
    out, at = [], 0
    for n in rs:                                     # loop-ok: few rings
        out.append([(rx[i], ry[i]) for i in range(at, at + n)])
        at += n
    return out


def _kl_region(rings):
    """A KLayout region of the rings, each as one polygon (unmerged)."""
    region = kdb.Region()
    for ring in rings:                               # loop-ok: few rings
        region.insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    return region


@pytest.mark.parametrize("name", sorted(SCENES))
def test_the_merge_matches_the_reference(cpp, name):  # pylint: disable=unused-argument
    """One polygon where the reference merges one; the area exactly."""
    rings, polygons = SCENES[name]
    reference = _kl_region(rings).merged()
    assert reference.count() == polygons         # the reference's answer
    ours = _ours_merged(rings)
    assert len(ours) == polygons, ours
    # A stitched ring touches itself at the point; read back as one
    # polygon by KLayout it must cover the reference's area exactly.
    mine = kdb.Region()
    for ring in ours:                                # loop-ok: few rings
        mine.insert(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    assert (mine - reference).is_empty()
    assert (reference - mine).is_empty()


def test_width_sees_the_wedge_across_the_touch(cpp, tmp_path):  # pylint: disable=unused-argument
    """width(0.03) on the wedge pieces equals the reference within 1 dbu."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    on_1 = layout.layer(1, 0)
    for ring in WEDGE:                               # loop-ok: three
        top.shapes(on_1).insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    path = str(tmp_path / "wedge.gds")
    layout.write(path)
    reference = kdb.Region(top.begin_shapes_rec(on_1)).width_check(30)
    reference = reference.polygons().merged()
    got = region_of(davinci.Layout(path).read_layer(1, 0).width(0.03)
                    .polygons())
    x, y, sizes = (list(map(int, v)) for v in got.rings())
    ours, at = kdb.Region(), 0
    for n in sizes:                                  # loop-ok: few rings
        ours.insert(kdb.SimplePolygon(
            [kdb.Point(x[i], y[i]) for i in range(at, at + n)], True))
        at += n
    ours = ours.merged()
    assert not reference.is_empty()
    assert (ours - reference).sized(-1).is_empty()
    assert (reference - ours).sized(-1).is_empty()


def test_random_touches_stay_one_polygon(cpp):  # pylint: disable=unused-argument
    """The exact merge keeps the reference's one polygon on random touches.

    The split pass after the exact merge's stitch joins most sloped touches
    by itself; this input is one it does not, so it fails when the sloped
    search links nothing.
    """
    assert _kl_region(RANDOM_TOUCHES).merged().count() == 1
    ours = _ours_merged(RANDOM_TOUCHES)
    assert len(ours) == 1, ours


def test_the_stitch_alone_joins_a_sloped_touch():
    """The geometry core's own merge answers one ring on a shared corner.

    That merge's stitch has no split pass after it, so the sloped search is
    the only thing joining the touch at (4,-5); the reference merges the
    three triangles into one polygon.
    """
    reference = _kl_region(SHARED_CORNER).merged()
    assert reference.count() == 1
    rings = SHARED_CORNER
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    region = _kernel.Region.from_rings(1 << 16, x, y, sizes, merge=False)
    rx, ry, rs = (list(map(int, v)) for v in region.merged_tiled().rings())
    assert len(rs) == 1, (rx, ry, rs)
    mine = kdb.Region()
    mine.insert(kdb.SimplePolygon([kdb.Point(rx[i], ry[i])
                                   for i in range(rs[0])], True))
    assert (mine - reference).is_empty()
    assert (reference - mine).is_empty()


# One merge in a fresh process with the debug totals on: a big shape whose
# box covers a field of `n` tiny 45-degree triangles (legs 10, pitch 20)
# without touching them, so all of it is one cluster of the exact merge and
# one stitch. `arm` "sloped": the big shape is a triangle whose hypotenuse
# is ONE long sloped edge; "axis": an L of axis-parallel edges over the same
# box. Prints the merged polygon count.
_SEARCH_WORK = """
import sys
import numpy as np
from davinci import _kernel
n, arm, big = int(sys.argv[1]), sys.argv[2], 100_000_000
side = int(np.ceil(np.sqrt(n)))
k = np.arange(n)
x0 = 95_000_000 + (k % side) * 20
y0 = 95_000_000 + (k // side) * 20
shape = (([0, big, 0], [0, 0, big]) if arm == "sloped" else
         ([0, big, big, 10, 10, 0], [0, 0, 10, 10, big, big]))
x = np.concatenate([np.stack([x0, x0 + 10, x0], axis=1).ravel(), shape[0]])
y = np.concatenate([np.stack([y0, y0, y0 + 10], axis=1).ravel(), shape[1]])
sizes = np.concatenate([np.full(n, 3), [len(shape[0])]])
merged = _kernel.Region.from_rings(1 << 16, x.astype(np.int64),
                                     y.astype(np.int64),
                                     sizes.astype(np.int64), merge=True)
print("polygons", len(merged.rings()[2]), flush=True)
"""


def _search_work(n, arm):
    """(merged polygons, candidate edges the sloped search tested)."""
    import os
    import re
    import subprocess
    import sys

    env = dict(os.environ, DAVINCI_MEM_DEBUG="1")
    out = subprocess.run([sys.executable, "-c", _SEARCH_WORK, str(n), arm],
                         env=env, capture_output=True, text=True, check=True,
                         timeout=600).stdout
    polygons = int(re.search(r"^polygons (\d+)$", out, re.M).group(1))
    tests = re.search(r"\[stitch-sloped\] candidate_tests=(\d+)", out)
    return polygons, int(tests.group(1))


def test_one_long_sloped_edge_does_not_slow_the_search():
    """The sloped search's work stays linear beside one long sloped edge.

    With one cell size for every sloped edge, the long hypotenuse grew the
    cells until the whole field shared a few of them, and every field vertex
    was tested against every field edge there: the stitch took 24 times the
    axis-parallel control's time at 40,000 triangles (the same answer).
    Counted, not timed: the candidate edges tested in the sloped arm may
    exceed the control's by at most a few per vertex (each field vertex
    also meets the long edge's own cell).
    """
    n = 2500
    vertices = 3 * n + 3
    polygons_axis, tests_axis = _search_work(n, "axis")
    polygons_sloped, tests_sloped = _search_work(n, "sloped")
    assert polygons_axis == polygons_sloped == n + 1
    assert tests_sloped <= tests_axis + 2 * vertices, (tests_sloped,
                                                       tests_axis)
