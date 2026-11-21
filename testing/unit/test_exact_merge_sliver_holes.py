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
"""A SLIVER triangle -- two long edges converging under one dbu apart -- survives the exact merge.

The union joined an output edge to its neighbour wherever an INPUT vertex
lay within half a unit of the neighbour's line, and took the two for
collinear when they merely ended at the same point. A sliver's middle
vertex passes that test against the long edge opposite it, so the sliver
was cut there into two pieces of no area and dropped: the triangle
(2440,10094) (2009,10851) (2395,10173), area 8 dbu^2, came back empty on
its own and as a hole of a plate (the hole filled) -- Clipper2 patch 0006.
In a keyhole ring whose cut ends at a sliver hole's apex, the sliver's two
edges could start out of order, and the crossing that repaired the order --
the apex itself -- was moved onto the next vertex row of the input: a hole
lost 183 dbu^2 of a 20 x 20 um plate with 250 random holes -- patch 0007.
KLayout 0.30.9 keeps every one exactly.

Held here against KLayout 0.30.9 exactly (the XOR of the answers is empty),
through the bridge's three merges (``Region.from_rings`` with ``merge``,
``Region.from_spans`` both ways) and through a GDS read and ``merged()`` on
the session's route, flat and deep.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel

KEY = 1 << 16

#: The sliver triangle and the plate it was found in (a random plate of the
#: keyhole fuzz, its corners cut at random slopes).
SLIVER = [(2440, 10094), (2009, 10851), (2395, 10173)]
PLATE = [(1174, 0), (0, 2762), (0, 17859), (2673, 20000), (18285, 20000), (20000, 19266),
         (20000, 2429), (17373, 0)]


def _twice_area(ring):
    """Twice the signed area of a ring (positive counter-clockwise)."""
    n = len(ring)
    return sum(ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1] for k in range(n))


def _turned(ring, clockwise):
    """The ring running clockwise or counter-clockwise."""
    return list(ring) if (_twice_area(ring) < 0) == clockwise else list(ring)[::-1]


def _columns(rings):
    """A ring list as the bridge's three int64 columns."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    return x, y, np.array([len(r) for r in rings], dtype=np.int64)


def _as_klayout(region):
    """A bridge region read through its hulls (clockwise) and the holes after each."""
    x, y, sizes = region.hull_and_hole_rings()
    out, current, at = kdb.Region(), None, 0
    for n in sizes.tolist():  # loop-ok: fixture
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        at += n
        points = [kdb.Point(*p) for p in ring]  # loop-ok: fixture
        if _twice_area(ring) < 0:
            if current is not None:
                out.insert(current)
            current = kdb.Polygon(points)
        else:
            current.insert_hole(points)
    if current is not None:
        out.insert(current)
    return out


def _plate_with(holes):
    """KLayout's polygon of the plate with ``holes``."""
    polygon = kdb.Polygon([kdb.Point(*p) for p in PLATE])
    for hole in holes:  # loop-ok: fixture
        polygon.insert_hole([kdb.Point(*p) for p in hole])
    return kdb.Region(polygon)


def _keyhole(hull, hole, cut_from, cut_to):
    """One ring: ``hull`` (clockwise) cut open at vertex ``cut_to``, ``hole`` run from ``cut_from``."""
    hull = _turned(hull, True)
    hole = _turned(hole, False)
    at, start = hull.index(cut_to), hole.index(cut_from)
    loop = hole[start:] + hole[:start] + [cut_from]
    return hull[:at + 1] + loop + hull[at:]


def test_the_sliver_alone_is_its_own_merge():
    """``from_rings`` with ``merge`` of the lone sliver: the sliver, not nothing."""
    want = kdb.Region(kdb.Polygon([kdb.Point(*p) for p in SLIVER]))
    got = _as_klayout(_kernel.Region.from_rings(KEY, *_columns([SLIVER]), merge=True))
    assert want.area() == 8
    assert (got ^ want).is_empty(), got.area()


@pytest.mark.parametrize("flip", [False, True], ids=["upright", "mirrored"])
def test_the_sliver_as_a_hole_is_kept(flip):
    """The plate with the sliver as its hole, as hull + hole and as one keyhole ring."""
    mirror = (lambda r: [(-x, y) for x, y in r]) if flip else (lambda r: list(r))
    plate, sliver = mirror(PLATE), mirror(SLIVER)
    polygon = kdb.Polygon([kdb.Point(*p) for p in plate])
    polygon.insert_hole([kdb.Point(*p) for p in sliver])
    want = kdb.Region(polygon)
    spans = _kernel.Region.from_spans(KEY, *_columns([_turned(plate, True), _turned(sliver, False)]),
                                      clockwise=True)
    assert (_as_klayout(spans) ^ want).is_empty(), _as_klayout(spans).area()
    ring = _keyhole(plate, sliver, sliver[0], plate[1])
    keyed = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True))
    assert (keyed.merged() ^ want).is_empty()  # the ring is exact, by KLayout's own merge
    for merged in (_kernel.Region.from_rings(KEY, *_columns([ring]), merge=True),
                   _kernel.Region.from_spans(KEY, *_columns([ring]), clockwise=False)):
        assert (_as_klayout(merged) ^ want).is_empty(), _as_klayout(merged).area()


#: A plate with five holes as ONE keyhole ring, every cut joining two of its
#: vertices (exact: KLayout's merge of it is the polygon). The sliver hole
#: (18119,16663) (18092,17458) (17997,16824) is entered at its apex from the
#: corner (17414,17594) of the hole it touches, so the apex is where the two
#: coincident cut edges hand over to the sliver's two edges -- in either
#: order. Found out of order a scanline later, at the far hole's row 17455,
#: the crossing at the apex was moved onto that row: (18092,17455), 183
#: dbu^2 of the hole lost.
APEX_RING = [
    (1128, 0), (0, 760), (0, 19452), (379, 20000), (4374, 17455), (4434, 17395), (4494, 17455),
    (4434, 17515), (4374, 17455), (379, 20000), (19009, 20000), (16664, 17284), (17586, 17053),
    (17465, 17303), (17414, 17594), (17972, 16654), (17999, 16212), (18443, 15499), (17999, 16240),
    (17999, 16212), (17972, 16654), (17997, 16824), (17414, 17594), (18092, 17458), (17997, 16824),
    (18119, 16663), (18092, 17458), (17414, 17594), (17465, 17303), (17050, 17339), (16664, 17284),
    (19009, 20000), (20000, 19283), (20000, 1737), (18283, 0)]


@pytest.mark.parametrize("turn", range(4))
def test_a_cut_ending_at_a_sliver_apex_keeps_the_apex(turn):
    """The keyhole ring, merged, is KLayout's polygon exactly, in four quarter turns."""
    rotate = kdb.Trans(turn, False, 0, 0)
    ring = [(rotate * kdb.Point(*p)) for p in APEX_RING]  # loop-ok: fixture
    ring = [(p.x, p.y) for p in ring]  # loop-ok: fixture
    want = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in ring], True)).merged()
    assert sum(p.holes() for p in want.each()) == 5
    for merged in (_kernel.Region.from_rings(KEY, *_columns([ring]), merge=True),
                   _kernel.Region.from_spans(KEY, *_columns([ring]), clockwise=False)):
        assert (_as_klayout(merged) ^ want).is_empty(), (_as_klayout(merged) ^ want).area()


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
def test_a_read_layer_keeps_the_sliver(tmp_path, deep):
    """Read from GDS and merged on the session's route: KLayout's answer exactly."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    index = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    holder = layout.create_cell("SHAPE") if deep else top
    holder.shapes(index).insert(kdb.Polygon([kdb.Point(*p) for p in SLIVER]))
    holder.shapes(index).insert(kdb.Polygon([kdb.Point(x + 30000, y) for x, y in SLIVER]))
    # the plate with the sliver as its hole, above (the GDS writer stitches the hole)
    for polygon in _plate_with([SLIVER]).moved(0, 30000).each():  # loop-ok: one polygon
        holder.shapes(index).insert(polygon)
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, False, 0, 0)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(1, True, 100000, 0)))
    path = str(tmp_path / "sliver.gds")
    layout.write(path)
    want = kdb.Region(top.begin_shapes_rec(index)).merged()
    layer = davinci.Layout(path).read_layer(1, 0).merged()
    x, y, sizes, _ = layer.flatten().row_vertices()
    x, y, sizes = list(map(int, x)), list(map(int, y)), list(map(int, sizes))
    got, at = kdb.Region(), 0
    for n in sizes:  # loop-ok: fixture
        got.insert(kdb.SimplePolygon([kdb.Point(x[k], y[k]) for k in range(at, at + n)], True))
        at += n
    assert (got.merged() ^ want).is_empty(), (got.merged().area(), want.area())
