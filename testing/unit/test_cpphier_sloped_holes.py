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
"""The context pass reads a holed polygon's edges as they are, never a rounded keyhole landing.

The pass takes every subject and intruder shape as ONE ring; a polygon with
holes goes in as a keyhole ring and is merged back into its hull and holes
where it is read. ``Region.rings()`` cuts each hole in along a horizontal
line, and where that line meets a SLOPED edge strictly between its ends the
landing is rounded to the grid -- up to half a dbu off the edge -- so the
ring merged back bends that edge at the landing. Two places hand the pass
such a region: ``space``'s flat part (the top cell's own polygons) and
``enclosed`` against a derived enclosing layer. Both now take
``Region.vertex_keyhole_rings()``, whose cuts join two vertices, so the ring
merged back is the polygon exactly.

The polygon: a box with two holes; the second hole's leftmost vertex
(1850,-150) faces the first hole's sloped edge (250,-170)-(260,250), which
the line y = -150 meets at x = 250.48 -- the stitched export landed at
(250,-150). It now turns that cut to the edge's end (250,-170) through
(251,-150), where nothing can lie in the way, and keeps the edge; a cut the
turn's conditions refuse (several holes in one band of rows, several cuts
on one edge, a vertex beside the turn) still lands rounded, so the pass
keeps the vertex export. Held to KLayout 0.30.9 pair for pair, and to the
flat route.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import _cpphier, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, METAL, EMPTY = (1, 0), (2, 0), (3, 0)
# One ring whose keyhole cuts run from hull vertices to hole vertices, so the
# drawing itself rounds nothing.
DRAWN = [(-1000, -1000), (-150, -150), (250, -170), (260, 250), (-180, 230),
         (-150, -150), (-1000, -1000), (-1000, 1000), (3000, 1000),
         (3000, -1000), (2100, -400), (2300, -150), (2100, 300), (1850, -150),
         (2100, -400), (3000, -1000)]
BEND = (250, -150)
SPACE, ENCLOSURE = 500, 100


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off, the pass on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = _cpphier.set_enabled(True)
    was_distance = _cpphier.set_distance_enabled(True)
    yield
    _cpphier.set_distance_enabled(was_distance)
    _cpphier.set_enabled(was)
    settings.device = before


def _write(path, check, turn):
    """The holed polygon in the top cell beside placed vias.

    Parameters
    ----------
    path : str
        The GDS file to write.
    check : {"space", "enclosed"}
        ``space``: the polygon on the via layer (the flat part), vias placed
        410 dbu apart and far from it. ``enclosed``: the polygon on the metal
        layer, vias placed inside it 40-50 dbu right of the sloped hole edge
        and far from every edge.
    turn : int
        A KLayout transformation code applied to the polygon (0..7), so the
        cut meets the sloped edge from every side.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    via = layout.create_cell("V")
    via.shapes(layout.layer(*VIA)).insert(kdb.Box(0, 0, 190, 190))
    inside = kdb.Trans(turn, False, 0, 0) if turn < 4 else kdb.Trans(turn - 4, True, 0, 0)
    ring = kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True).transformed(inside)
    drawn_on = VIA if check == "space" else METAL
    top.shapes(layout.layer(*drawn_on)).insert(ring)
    if check == "space":
        spots = [(5000, 0), (5600, 0), (10000, 0), (10000, 5000)]
    else:
        spots = []
        for x, y in ((300, -100), (1500, -100), (-600, -600)):  # loop-ok: three
            box = kdb.Box(x, y, x + 190, y + 190).transformed(inside)
            spots.append((box.left, box.bottom))
        spots.append((20000, 0))
        top.shapes(layout.layer(*METAL)).insert(kdb.Box(19900, -100, 20290, 290))
    for x, y in spots:  # loop-ok: fixture
        top.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(x, y)))
    layout.write(path)


def _edge(e):
    """A KLayout edge as (x1, y1, x2, y2)."""
    return (e.p1.x, e.p1.y, e.p2.x, e.p2.y)


def _normal(pairs, symmetric):
    """Pairs sorted; a symmetric pair's two edges in order."""
    return sorted(tuple(sorted(p)) if symmetric else tuple(p) for p in pairs)  # loop-ok: fixture


def _klayout(path, check, space=SPACE):
    """KLayout 0.30.9's flat answer on the merged layers, as a sorted pair list."""
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA)))
    via.merge()
    if check == "space":
        got = via.space_check(space)
    else:
        metal = kdb.Region(top.begin_shapes_rec(layout.layer(*METAL)))
        metal.merge()
        got = via.enclosed_check(metal, ENCLOSURE)
    return _normal([(_edge(p.first), _edge(p.second)) for p in got.each()], check == "space")  # loop-ok: fixture


def _ours(answer, symmetric):
    """An edge-pair layer as a sorted pair list (as :func:`_normal`)."""
    a = answer.edge_pair_array
    cols = [c.tolist() for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2,  # loop-ok: eight
                                 a.b_x1, a.b_y1, a.b_x2, a.b_y2)]
    return _normal([(r[:4], r[4:]) for r in zip(*cols)], symmetric)  # loop-ok: fixture


def _run(path, check, derived, space=SPACE):
    """Our ``space`` / ``enclosed`` as the decks spell them (``via - seal``)."""
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA) - layout.read_layer(39, 0)
    if check == "space":
        return via.space(space / 1000, metric=davinci.euclidean)
    metal = layout.read_layer(*METAL)
    if derived:
        metal = metal.join(layout.read_layer(*EMPTY))
    return via.enclosed(metal, ENCLOSURE / 1000, metric=davinci.euclidean)


def test_the_vertex_keyhole_export_rounds_nothing():
    """Both exports' rings are the polygon, their cuts ending on its vertices.

    Merged again, the vertex export's ring gives back exactly the polygon
    (empty XOR with KLayout's merge of the drawing). ``rings()`` joins a
    polygon whose cuts could land off the grid the same way, so it never
    lands at BEND and is the polygon too.
    """
    import numpy as np

    x = np.array([p[0] for p in DRAWN], dtype=np.int64)
    y = np.array([p[1] for p in DRAWN], dtype=np.int64)
    merged = _kernel.Region.from_rings(1 << 16, x, y, np.array([len(DRAWN)], dtype=np.int64), merge=True)
    want = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in DRAWN], True)).merged()

    def again(stream):
        sx, sy, sizes = stream
        region = _kernel.Region.from_rings(1 << 16, sx, sy, sizes, merge=True)
        hx, hy, hs = region.hull_and_hole_rings()
        out, at = kdb.Region(), 0
        polygon = None
        for n in hs.tolist():  # loop-ok: a few rings
            ring = list(zip(hx[at:at + n].tolist(), hy[at:at + n].tolist()))
            at += n
            twice = sum(ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]
                        for k in range(n))  # loop-ok: a few vertices
            points = [kdb.Point(*p) for p in ring]  # loop-ok: a few vertices
            if twice < 0:
                if polygon is not None:
                    out.insert(polygon)
                polygon = kdb.Polygon(points)
            else:
                polygon.insert_hole(points)
        out.insert(polygon)
        return out

    stitched = merged.rings()
    exact = merged.vertex_keyhole_rings()
    stitched_points = set(zip(stitched[0].tolist(), stitched[1].tolist()))
    assert BEND not in stitched_points
    assert all(_on_the_drawing(p) for p in stitched_points), "every cut ends on the polygon exactly"
    assert BEND not in set(zip(exact[0].tolist(), exact[1].tolist()))
    assert exact[2].shape[0] == 1, "one ring per polygon"
    assert (again(stitched) ^ want).is_empty(), "the vertex cuts keep the edge"
    assert (again(exact) ^ want).is_empty()


# TWO HOLES TOUCHING AT A VERTEX, (245,63): the second one's leftmost vertex
# lies on the first, so its cut has zero length and writes that point twice;
# a third hole's ray from (266,70) then meets the second's sloped edge
# (245,63)-(259,98) at x = 247.8, and the vertex it can join instead is the
# touching point. Drawn as one ring whose cuts join vertices (the file rounds
# nothing); a fourth hole sits apart.
TOUCHING = [(252, -14), (0, 0), (231, 84), (245, 63), (259, 98), (252, 98), (245, 63), (245, 91),
            (231, 84), (0, 0), (70, 175), (84, 154), (84, 189), (70, 175), (0, 0), (7, 420), (399, 385),
            (280, 56), (273, 70), (266, 70), (280, 56)]


def test_touching_holes_join_at_the_vertex_they_share(tmp_path):
    """space 28 dbu on the flat part: == KLayout, == the flat route; the export adds no point."""
    import numpy as np

    path = str(tmp_path / "touching.gds")
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    via = layout.create_cell("V")
    via.shapes(layout.layer(*VIA)).insert(kdb.Box(0, 0, 14, 14))
    top.shapes(layout.layer(*VIA)).insert(kdb.SimplePolygon([kdb.Point(*p) for p in TOUCHING], True))
    for x in (5000, 5600, 10000):  # loop-ok: three
        top.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(x, 0)))
    layout.write(path)

    merged = kdb.Region(kdb.SimplePolygon([kdb.Point(*p) for p in TOUCHING], True)).merged()
    assert merged.count() == 1 and next(merged.each()).holes() == 4  # loop-ok: one polygon
    x, y, _sizes = _ours_of(merged).vertex_keyhole_rings()
    assert set(zip(x.tolist(), y.tolist())) <= set(TOUCHING), "no rounded landing such as (248,70)"
    assert np.unique(np.stack((x, y)), axis=1).shape[1] == len(set(TOUCHING))

    before = _cpphier.route_counts()["hier"].get("space", 0)
    got = _ours(_run(path, "space", False, space=28), True)
    assert _cpphier.route_counts()["hier"].get("space", 0) == before + 1, _cpphier.route_counts()["refused"]
    want = _klayout(path, "space", space=28)
    assert len(want) == 10
    assert got == want
    _cpphier.set_distance_enabled(False)
    assert _ours(_run(path, "space", False, space=28), True) == got


def _plate(jitter):
    """A photonic-crystal plate: one slab (a sloped corner), 400 holes, 16-gons.

    400 holes x 6,405 vertices is past the work from which the export tries
    the sweep first (2**21 contour vertex visits).

    Parameters
    ----------
    jitter : bool
        False: the holes sit on a lattice, each row's holes meeting at
        vertices, so every horizontal cut lands exactly. True: each hole
        moved and turned at random, so cuts land strictly inside sloped edges.

    Returns
    -------
    klayout.db.Region
        The merged plate.
    """
    import math
    import random

    rnd = random.Random(7)
    holes = kdb.Region()
    for i in range(400):  # loop-ok: fixture
        row, col = divmod(i, 20)
        cx, cy, phase = 600 + col * 600 + (300 if row % 2 else 0), 600 + row * 520, 0.0
        if jitter:
            cx, cy, phase = cx + rnd.randint(-40, 40), cy + rnd.randint(-40, 40), rnd.random()
        holes.insert(kdb.Polygon([kdb.Point(round(cx + 180 * math.cos(math.pi * (k + phase) / 8)),
                                            round(cy + 180 * math.sin(math.pi * (k + phase) / 8)))
                                  for k in range(16)]))  # loop-ok: fixture
    slab = kdb.Polygon([kdb.Point(0, 0), kdb.Point(13200, 0), kdb.Point(13200, 10900), kdb.Point(13000, 11200),
                        kdb.Point(0, 11200)])
    return (kdb.Region(slab) - holes).merged()


def _ours_of(plate):
    """A KLayout region as our merged Region, through its hulls (clockwise) and holes."""
    import numpy as np

    xs, ys, sizes = [], [], []
    for poly in plate.each():  # loop-ok: fixture
        rings = [(list(poly.each_point_hull()), True)] + [(list(poly.each_point_hole(k)), False)
                                                          for k in range(poly.holes())]  # loop-ok: fixture
        for ring, hull in rings:  # loop-ok: fixture
            pts = [(p.x, p.y) for p in ring]  # loop-ok: fixture
            n = len(pts)
            twice = sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1]
                        for k in range(n))  # loop-ok: fixture
            if (twice > 0) == hull:
                pts.reverse()
            xs += [p[0] for p in pts]  # loop-ok: fixture
            ys += [p[1] for p in pts]  # loop-ok: fixture
            sizes.append(n)
    return _kernel.Region.from_spans(1 << 16, np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64),
                                     np.array(sizes, dtype=np.int64), clockwise=True)


def _on_the_drawing(point):
    """Whether ``point`` is a vertex of DRAWN or lies exactly on one of its edges (no rounded landing)."""
    px, py = point
    for (ax, ay), (bx, by) in zip(DRAWN, DRAWN[1:] + DRAWN[:1]):  # loop-ok: sixteen edges
        if (bx - ax) * (py - ay) == (by - ay) * (px - ax) and min(ax, bx) <= px <= max(ax, bx) \
                and min(ay, by) <= py <= max(ay, by):
            return True
    return False


def _is_the_plate(stream, plate):
    """Whether a ring stream, each ring merged by KLayout, is exactly the plate."""
    x, y, sizes = stream
    got, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: one ring
        ring = zip(x[at:at + n].tolist(), y[at:at + n].tolist())
        got.insert(kdb.SimplePolygon([kdb.Point(a, b) for a, b in ring], True))  # loop-ok: one ring
        at += n
    return (got.merged() ^ plate).is_empty()


def _same(a, b):
    """Whether two ring streams are identical."""
    import numpy as np

    return all(np.array_equal(u, v) for u, v in zip(a, b))  # loop-ok: three columns


def test_a_plate_whose_cuts_land_exactly_keeps_the_sweeps_ring():
    """400 lattice holes: the sweep's ring is kept as it stands -- no budget asked, == rings(), exact."""
    plate = _plate(jitter=False)
    ours = _ours_of(plate)
    stitched = ours.rings()
    bounded = ours.vertex_keyhole_rings(1)
    assert bounded is not None, "the sweep landed every cut exactly; nothing was joined hole by hole"
    assert _same(bounded, stitched)
    assert _same(ours.vertex_keyhole_rings(), stitched)
    assert _is_the_plate(bounded, plate)


def test_a_plate_whose_cuts_land_off_the_grid_keeps_an_exact_sweep():
    """400 jittered holes, cuts landing strictly inside sloped edges: each turns or runs to the edge's end.

    No hole needs a vertex cut, so the export answers under a budget of one
    visit, writes the ring ``rings()`` writes, and the ring is the plate.
    """
    plate = _plate(jitter=True)
    ours = _ours_of(plate)
    exact = ours.vertex_keyhole_rings()
    assert _is_the_plate(exact, plate)
    assert _same(ours.rings(), exact)
    bounded = ours.vertex_keyhole_rings(1)
    assert bounded is not None and _same(bounded, exact)


def test_past_the_work_budget_the_export_refuses_and_never_rounds():
    """Holes on ONE sloped hull edge: exact unbounded, None past the budget, the same ring under a loose one.

    Those holes' cuts can neither turn nor run to the edge's end (the edge
    takes every row's cut), so they are joined by vertex cuts; a budget of
    one visit refuses that, and holes x vertices (above that join's own work)
    does not. ``rings()`` writes the same exact ring.
    """
    from test_cmd_sized_cut_points import plate_on_one_sloped_edge

    plate = plate_on_one_sloped_edge()
    ours = _ours_of(plate)
    exact = ours.vertex_keyhole_rings()
    assert _is_the_plate(exact, plate)
    assert _same(ours.rings(), exact), "rings() joins the same way: no rounded landing"
    assert ours.vertex_keyhole_rings(1) is None
    holes = sum(p.holes() for p in plate.each())  # loop-ok: one polygon
    vertices = sum(p.num_points() for p in plate.each())  # loop-ok: one polygon
    assert _same(ours.vertex_keyhole_rings(holes * vertices), exact)


@pytest.mark.parametrize("turn", [0, 2])
@pytest.mark.parametrize("check, derived", [("space", False), ("enclosed", True)])
def test_past_the_work_budget_the_check_takes_the_flat_route(tmp_path, monkeypatch, check, derived, turn):
    """With KEYHOLE_WORK at 1 the export refuses: the check goes flat, its answer == KLayout."""
    path = str(tmp_path / "sloped.gds")
    _write(path, check, turn)
    want = _klayout(path, check)
    monkeypatch.setattr(_cpphier, "KEYHOLE_WORK", 1)
    reason = {"space": "a flat-part polygon with too many sloped holes",
              "enclosed": "enclosed: derived other too large"}[check]
    counts = _cpphier.route_counts()
    before = counts["hier"].get(check, 0), counts["refused"].get(reason, 0)
    got = _ours(_run(path, check, derived), check == "space")
    counts = _cpphier.route_counts()
    assert counts["hier"].get(check, 0) == before[0], "refused, not answered on the pass"
    assert counts["refused"].get(reason, 0) == before[1] + 1
    assert got == want


@pytest.mark.parametrize("turn", range(8))
@pytest.mark.parametrize("check, derived", [("space", False), ("enclosed", True), ("enclosed", False)])
def test_the_pass_reads_a_sloped_hole_edge_as_drawn(tmp_path, check, derived, turn):
    """space on the flat part, enclosed by a derived and by a read metal: == KLayout, == the flat route."""
    path = str(tmp_path / "sloped.gds")
    _write(path, check, turn)
    before = _cpphier.route_counts()["hier"].get(check, 0)
    got = _ours(_run(path, check, derived), check == "space")
    assert _cpphier.route_counts()["hier"].get(check, 0) == before + 1, _cpphier.route_counts()["refused"]
    want = _klayout(path, check)
    assert any(abs(e) < 3000 for p in want for e in p[0]), "the fixture plants pairs at the polygon"
    assert got == want
    _cpphier.set_distance_enabled(False)
    assert _ours(_run(path, check, derived), check == "space") == got
