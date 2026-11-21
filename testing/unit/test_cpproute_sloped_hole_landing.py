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
"""A merged region read again never meets its export's rounded keyhole landing.

``Region.rings()`` writes each polygon as one ring, its holes stitched in by
keyhole cuts; a cut that lands on a sloped edge lands on the nearest grid
point, up to half a dbu off the edge. Merged again, that bend stays: the
sloped hole edge (250,-170)-(260,250) of the polygon below came back split
at (250,-150), a sliver of 100 dbu^2 the polygon never had. The export now
turns such a cut to the edge's end where nothing can lie in the way, and
this polygon's cut is one of those -- so the first test pins that the edge
stays whole here, and the export's relation of the via images equals the
hulls' and holes'. A cut the turn's conditions refuse (several holes in
one band of rows, several cuts on one edge) still lands rounded, so
nothing on the C++ route that reads a merged region again takes that
export:

* a deep read's cells holding sloped edges are merged in their own frames
  and placed (``placement.route_projection``): each hull is placed with its
  holes as rings of their own, written counter-clockwise;
* a partial boolean, and a join, relate the placed images to the other
  layer's hulls and holes as rings of their own
  (``relate_images(..., wound=True)``).

Held here against KLayout 0.30.9 exactly (the XOR is empty, read through
hulls and holes, never through a stitched ring) and against the flat route.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

A, B = (1, 0), (2, 0)

# A box with two holes, drawn as ONE ring whose keyhole cuts run from hull
# vertices to hole vertices (so the drawing itself rounds nothing). The
# second hole's leftmost vertex (1850,-150) faces the first hole's sloped
# edge (250,-170)-(260,250), which the line y = -150 meets at x = 250.48.
DRAWN = [(-1000, -1000), (-150, -150), (250, -170), (260, 250), (-180, 230),
         (-150, -150), (-1000, -1000), (-1000, 1000), (3000, 1000),
         (3000, -1000), (2100, -400), (2300, -150), (2100, 300), (1850, -150),
         (2100, -400), (3000, -1000)]
BEND = (250, -150)


@pytest.fixture(name="cpp")
def fixture_cpp():
    """The C++ route on the host for the test, the session's afterwards."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _region(rings):
    """Our exact merge of ``rings``."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(1 << 16, x, y, sizes, merge=True)


def _on_the_drawing(point):
    """Whether ``point`` is a vertex of DRAWN or lies exactly on one of its edges (no rounded landing)."""
    px, py = point
    for (ax, ay), (bx, by) in zip(DRAWN, DRAWN[1:] + DRAWN[:1]):  # loop-ok: sixteen edges
        if (bx - ax) * (py - ay) == (by - ay) * (px - ax) and min(ax, bx) <= px <= max(ax, bx) \
                and min(ay, by) <= py <= max(ay, by):
            return True
    return False


def _vertices(stream):
    """Every vertex of a ring stream, as a set of (x, y)."""
    x, y, _sizes = stream
    return set(zip(x.tolist(), y.tolist()))


def _as_klayout(region):
    """Our region as KLayout polygons, read through its hulls and holes.

    Each hull (clockwise) opens a polygon and the holes after it
    (counter-clockwise) are inserted into it; no stitched ring is read.
    """
    x, y, sizes = region.hull_and_hole_rings()
    out, current, at = kdb.Region(), None, 0
    for n in sizes.tolist():  # loop-ok: a few rings
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        at += n
        twice = sum(ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]
                    for k in range(n))  # loop-ok: a few vertices
        points = [kdb.Point(*p) for p in ring]  # loop-ok: a few vertices
        if twice < 0:
            if current is not None:
                out.insert(current)
            current = kdb.Polygon(points)
        else:
            current.insert_hole(points)
    if current is not None:
        out.insert(current)
    return out


def test_the_export_keeps_the_sloped_edge():
    """The export joins this polygon by cuts that end on its vertices: no bend.

    The second hole's horizontal cut would meet the sloped edge at
    x = 250.48, between grid points; a polygon whose cuts could land off the
    grid is joined by cuts from each hole's leftmost vertex to a contour
    vertex it sees. A reader of ``rings()`` meets no bend (250,-150) and no
    point the polygon does not have, and the ring merged again is the
    polygon.
    """
    merged = _region([DRAWN])
    want = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True)).merged()
    assert (_as_klayout(merged) ^ want).is_empty()
    stitched = _vertices(merged.rings())
    assert BEND not in stitched
    assert all(_on_the_drawing(p) for p in stitched), "every cut ends on the polygon exactly"
    assert BEND not in _vertices(merged.hull_and_hole_rings())
    again = _region([list(zip(*merged.rings()[:2]))])
    assert (_as_klayout(again) ^ want).is_empty(), "merged again, the polygon"


def _write_placed(path, deep):
    """DRAWN placed upright, mirrored and turned; KLayout's flat answer.

    ``deep``: in a cell placed three times; otherwise the three copies
    drawn in the top cell itself (KLayout's flatten of the same layout).
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    a = layout.layer(*A)
    top = layout.create_cell("TOP")
    cell = layout.create_cell("SLOPED")
    cell.shapes(a).insert(kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True))
    for trans in (kdb.Trans(0, False, 0, 0), kdb.Trans(0, True, 0, -5000),  # loop-ok: three
                  kdb.Trans(1, False, 10000, 0)):
        top.insert(kdb.CellInstArray(cell.cell_index(), trans))
    if not deep:
        top.flatten(True)
    layout.write(path)
    again = kdb.Layout()
    again.read(path)
    want = kdb.Region()
    want.insert(again.top_cell().begin_shapes_rec(again.layer(*A)))  # copied: the layout dies here
    return want.merged()


@pytest.mark.parametrize("deep", [True, False], ids=["deep", "flat"])
def test_a_deep_read_merged_in_its_cells_frame_keeps_the_edge(tmp_path, cpp, deep):
    """The route's merge of a placed cell with sloped edges is KLayout's, exactly.

    The cell holds sloped edges, so its rings are merged in its own frame
    and then placed (``route_projection(own_frame=True)``); its holes go as
    rings of their own, so the placed merge holds no bend. The same
    polygons drawn flat in the top take no own-frame merge: the same answer.
    """
    path = str(tmp_path / "placed.gds")
    want = _write_placed(path, deep)
    layer = davinci.Layout(path).read_layer(*A)
    region = cpproute.CppLayer.adopt(layer)._cpp_region()
    assert want.holes().count() == 6, "two holes in each of the three copies"
    assert (_as_klayout(region) ^ want).is_empty(), (_as_klayout(region).area(), want.area())
    assert BEND not in _vertices(region.hull_and_hole_rings())


# The via: a box whose corner lies in the sliver between the sloped hole
# edge and the bend: the edge cuts it, the bent edge passes it by.
SLIVER_BOX = (251, -125, 300, -112)


def _write_partial(path):
    """Vias in a placed cell (one image on the sliver, one far), DRAWN on B."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    a, b = layout.layer(*A), layout.layer(*B)
    top = layout.create_cell("TOP")
    via = layout.create_cell("VIA")
    via.shapes(a).insert(kdb.Box(*SLIVER_BOX))
    for dy in (0, 20000):  # loop-ok: two placements
        top.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(0, dy)))
    top.shapes(b).insert(kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True))
    layout.write(path)


def test_a_partial_boolean_relates_images_to_the_edge(tmp_path, cpp, monkeypatch):
    """The image on the sliver is CUT by the other layer, as KLayout says.

    Related to the hulls and holes it is cut, and ``via & other`` is
    KLayout 0.30.9's answer. Related to the stitched export it is cut
    too: that export keeps this edge whole (a bent edge passed it by and
    read it as inside).
    """
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True))
    path = str(tmp_path / "partial.gds")
    _write_partial(path)
    try:
        layout = davinci.Layout(path)
        via, other = layout.read_layer(*A), layout.read_layer(*B)
        audit = _cpphier._audit_of(via)
        theirs = cpproute.region_of(other)
        stitched = audit.impl.relate_images(*theirs.rings())
        wound = audit.impl.relate_images(*theirs.hull_and_hole_rings(), wound=True)
        got = via & other
        have = _as_klayout(cpproute.CppLayer.adopt(got)._cpp_region())
    finally:
        _cpphier.set_partial_enabled(was[1])
        _cpphier.set_enabled(was[0])
    assert stitched.tolist() == [4 | 2], "the export keeps the edge, which cuts it"
    assert wound.tolist() == [4 | 2], "the edge cuts it"
    want = kdb.Region(kdb.Box(*SLIVER_BOX)) & kdb.Region(
        kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True))
    assert (have ^ want.merged()).is_empty(), (have.area(), want.area())


def _write_join(path):
    """Two copies of the holed polygon on B, a via image on each one's sliver."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    a, b = layout.layer(*A), layout.layer(*B)
    top = layout.create_cell("TOP")
    via = layout.create_cell("VIA")
    via.shapes(a).insert(kdb.Box(*SLIVER_BOX))
    for dy in (0, 20000):  # loop-ok: two copies
        top.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(0, dy)))
        top.shapes(b).insert(kdb.SimplePolygon([kdb.Point(x, y + dy) for x, y in DRAWN], True))
    layout.write(path)


def test_a_join_relates_images_to_the_edge(tmp_path, cpp, monkeypatch):
    """Each via image on a sliver is cut by the other layer's edge.

    Related to the hulls and holes they are cut and go flat (and related
    to the stitched export too, which keeps this edge whole; a bent edge
    passed them by, read them as inside, and a join absorbed them), and
    the hierarchical ``via.join(other)`` equals the route's join
    exactly. Each via reaches into the hole by 0.07 to 0.38 dbu only, so
    the rounded union keeps the straight hole edge, where KLayout 0.30.9
    breaks that edge at the via's corners: within 1 dbu, both ways.
    """
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True))
    path = str(tmp_path / "join.gds")
    _write_join(path)
    try:
        layout = davinci.Layout(path)
        via, other = layout.read_layer(*A), layout.read_layer(*B)
        audit = _cpphier._audit_of(via)
        theirs = cpproute.region_of(other)
        stitched = audit.impl.relate_images(*theirs.rings(), touching=True)
        wound = audit.impl.relate_images(*theirs.hull_and_hole_rings(), touching=True,
                                         wound=True)
        got = via.join(other)
        # the join may wait to relate (a subclass); reading its region relates it
        assert isinstance(got, _cpphier.HierCppLayer), "the hierarchical join answered"
        have = _as_klayout(cpproute.CppLayer.adopt(got)._cpp_region())
        _cpphier.set_enabled(False)
        layout = davinci.Layout(path)
        route = layout.read_layer(*A).join(layout.read_layer(*B))
        flat = _as_klayout(cpproute.CppLayer.adopt(route)._cpp_region())
    finally:
        _cpphier.set_partial_enabled(was[1])
        _cpphier.set_enabled(was[0])
    assert stitched.tolist() == [4], "the export keeps the edge, which cuts both"
    assert wound.tolist() == [4], "the edge cuts both"
    assert (have ^ flat).is_empty(), (have.area(), flat.area())
    want = kdb.Region()
    for dy in (0, 20000):  # loop-ok: two copies
        want.insert(kdb.Box(*SLIVER_BOX).moved(0, dy))
        want.insert(kdb.SimplePolygon([kdb.Point(x, y + dy) for x, y in DRAWN], True))
    want = want.merged()
    assert (have - want).sized(-1).is_empty(), (have.area(), want.area())
    assert (want - have).sized(-1).is_empty(), (have.area(), want.area())
