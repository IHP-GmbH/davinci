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
"""The decks' angle checks on an audited cut layer, per stored row, against the flat route and KLayout.

The IHP angle table asks of every layer: ``get_circle`` (``area_ratio``,
``without_holes``, ``bbox_aspect_ratio``), acute corners (``with_angle``)
and, for a cut layer, the edges that are neither horizontal nor vertical
(``to_edges().without_angle(0, True).without_angle(90, True)``). A cut
layer's stored rows are rectangles, whose images answer all of these the
same in every orthogonal placement; only the flat part is asked.

The planted vias (1/0): cell A, a 190 x 380 bar and a square, placed R0,
R90, M45 and as a 3 x 4 array; in the top cell a square with a sloped
triangle abutting it (a crossing: both go flat, so the flat part has a
sloped edge and an acute corner) and a lone square.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA = (1, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off, everything on.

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
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True))
    yield
    _cpphier.set_partial_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _planted(path):
    """Write the vias of the module docstring."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.layer(*VIA)
    a = layout.create_cell("A")
    a.shapes(via).insert(kdb.Box(0, 0, 190, 380))
    a.shapes(via).insert(kdb.Box(500, 0, 690, 190))
    top = layout.create_cell("TOP")
    t = kdb.Trans
    for trans in (t(0, 0), t(t.R90, 5000, 0), t(t.M45, 10000, 0)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(a.cell_index(), trans))
    top.insert(kdb.CellInstArray(a.cell_index(), t(20000, 0), kdb.Vector(1000, 0),
                                 kdb.Vector(0, 1000), 3, 4))
    shapes = top.shapes(via)
    shapes.insert(kdb.Box(30000, 0, 30190, 190))
    shapes.insert(kdb.Polygon([kdb.Point(30190, 0), kdb.Point(30600, 0), kdb.Point(30190, 120)]))
    shapes.insert(kdb.Box(35000, 0, 35190, 190))
    layout.write(path)


def _region_kl(path):
    """KLayout's merged via region."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    region = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*VIA)))
    region.merge()
    return region


def _boxes(layer):
    """Our layer's merged polygons, each its sorted vertices."""
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    out, start = [], 0
    for n in sizes.tolist():  # loop-ok: fixture
        out.append(tuple(sorted(zip(x[start:start + n].tolist(), y[start:start + n].tolist()))))
        start += n
    return sorted(out)


def _boxes_kl(region):
    """A KLayout region's merged polygons, each its sorted hull vertices."""
    return sorted(tuple(sorted((p.x, p.y) for p in poly.each_point_hull()))  # loop-ok: fixture
                  for poly in region.each())


def _edges(layer):
    """An edge layer's edges as undirected sorted tuples."""
    rows = cpproute.CppLayer.adopt(layer)._cpp_edges().rows().tolist()
    return sorted(tuple(sorted(((a, b), (c, d)))) for a, b, c, d in rows)  # loop-ok: fixture


def _edges_kl(edges):
    """KLayout edges as undirected sorted tuples."""
    return sorted(tuple(sorted(((e.p1.x, e.p1.y), (e.p2.x, e.p2.y)))) for e in edges.each())  # loop-ok: fixture


def _flat_route(path, fn):
    """``fn(via)`` on the flat route (the hierarchical answers off)."""
    was = _cpphier.set_enabled(False)
    try:
        return fn(davinci.Layout(path).read_layer(*VIA))
    finally:
        _cpphier.set_enabled(was)


# KLayout's overloads: two floats alone would read the second as `inverse`
@pytest.mark.parametrize("call, want", [
    (lambda v: v.area_ratio(1.270, 1.276), lambda r: r.with_area_ratio(1.270, 1.276, False)),
    (lambda v: v.area_ratio(0.5, 1.5), lambda r: r.with_area_ratio(0.5, 1.5, False)),
    (lambda v: v.without_area_ratio(0.5, 1.5), lambda r: r.with_area_ratio(0.5, 1.5, True)),
    (lambda v: v.bbox_aspect_ratio(1.5, 2.5), lambda r: r.with_bbox_aspect_ratio(1.5, 2.5, False)),
    (lambda v: v.bbox_aspect_ratio(0.5, 1.5), lambda r: r.with_bbox_aspect_ratio(0.5, 1.5, False)),
    (lambda v: v.without_holes(), lambda r: r.with_holes(0, False)),
    (lambda v: v.with_holes(), lambda r: r.with_holes(1, None, False)),
])
def test_a_ratio_or_hole_filter_is_decided_per_stored_row(tmp_path, call, want):
    path = str(tmp_path / "shapes.gds")
    _planted(path)
    via = davinci.Layout(path).read_layer(*VIA)
    got = call(via)
    assert isinstance(got, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    assert _boxes(got) == _boxes_kl(want(_region_kl(path)))
    assert _boxes(got) == _boxes(_flat_route(path, call))


def test_the_circle_finder_on_a_cut_layer(tmp_path):
    # the deck's get_circle, then the subtraction it feeds
    path = str(tmp_path / "shapes.gds")
    _planted(path)
    via = davinci.Layout(path).read_layer(*VIA)
    maybe = via.area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1)
    circles = maybe.select(np.nonzero(np.asarray(maybe.sizes) >= 16)[0])
    assert circles.size == 0
    rest = via - circles
    assert isinstance(rest, _cpphier.HierCppLayer)
    assert _boxes(rest) == _boxes_kl(_region_kl(path))


@pytest.mark.parametrize("args", [(0.0, 87.0), (0.0, 89.0), (91.0, 180.0)])
def test_acute_corners_come_from_the_flat_part_alone(tmp_path, args):
    path = str(tmp_path / "shapes.gds")
    _planted(path)
    via = davinci.Layout(path).read_layer(*VIA)
    before = _cpphier.route_counts()["hier"].get("with_angle", 0)
    got = via.with_angle(*args)
    assert _cpphier.route_counts()["hier"]["with_angle"] == before + 1
    flat = _flat_route(path, lambda v: v.with_angle(*args))
    first, second = _cpphier._pair_columns(got)
    want_first, want_second = _cpphier._pair_columns(flat)
    assert sorted(map(tuple, np.concatenate((first, second), axis=1).tolist())) == \
        sorted(map(tuple, np.concatenate((want_first, want_second), axis=1).tolist()))
    if args == (0.0, 87.0):
        assert first.shape[0] == 1, "the triangle's acute corner at (30600, 0)"
        assert int(_region_kl(path).corners_edge_pairs(0.0, 87.0).count()) == 1


def test_a_right_angle_window_takes_the_flat_route(tmp_path):
    path = str(tmp_path / "shapes.gds")
    _planted(path)
    via = davinci.Layout(path).read_layer(*VIA)
    got = via.with_angle(85.0, 95.0)
    flat = _flat_route(path, lambda v: v.with_angle(85.0, 95.0))
    assert len(got) == len(flat) > 0


def test_the_off_axis_edges_of_a_cut_layer(tmp_path):
    # the deck's Angle90: to_edges().without_angle(0, True).without_angle(90, True)
    path = str(tmp_path / "shapes.gds")
    _planted(path)
    via = davinci.Layout(path).read_layer(*VIA)
    edges = via.to_edges()
    assert isinstance(edges, _cpphier.HierCppEdges)
    got = edges.without_angle(0, True).without_angle(90, True)
    assert isinstance(got, _cpphier.HierCppEdges)
    assert got._eaxes == frozenset()
    flat = _flat_route(path, lambda v: v.to_edges().without_angle(0, True).without_angle(90, True))
    assert _edges(got) == _edges(flat)
    want = _region_kl(path).edges().with_abs_angle(0, True).with_abs_angle(90, True)
    assert _edges(got) == _edges_kl(want)
    assert len(got) == 1, "the triangle's sloped edge"
    # the report's first read of a fresh answer is a reference slot
    fresh = via.to_edges().without_angle(0, True).without_angle(90, True)
    assert fresh._index_ref is not None
    assert _edges(fresh) == _edges(flat)
    assert davinci.flatness.prefers_deep(fresh) == davinci.flatness.prefers_deep(flat)


@pytest.mark.parametrize("steps", [
    (("with_angle", (0, True)),),
    (("without_angle", (0, True)),),
    (("without_angle", (90, True)), ("with_angle", (0, True))),
    (("with_angle", (45, True)),),
])
def test_an_edge_filter_that_keeps_stored_edges_is_the_routes(tmp_path, steps):
    path = str(tmp_path / "shapes.gds")
    _planted(path)

    def chain(v):
        layer = v.to_edges()
        for name, args in steps:  # loop-ok: fixture
            layer = getattr(layer, name)(*args)
        return layer

    got = chain(davinci.Layout(path).read_layer(*VIA))
    flat = _flat_route(path, chain)
    assert _edges(got) == _edges(flat)
    assert got.size == flat.size


# the stored rectangles' sides are 190 and 380 dbu; the flat part (the square
# and triangle in the top cell, merged) has sides of 600, 190, 190, 70 and the
# sloped one (~427)
@pytest.mark.parametrize("steps, kl", [
    ((("without_length", (0.19, 0.381)),), lambda e: e.with_length(190, 381, True)),
    ((("with_length", (0.5, None)),), lambda e: e.with_length(500, None, False)),
    ((("with_length", (0.07,)),), lambda e: e.with_length(70, 71, False)),
    ((("without_angle", (0, True)), ("without_length", (0.19, 0.381))),
     lambda e: e.with_abs_angle(0, True).with_length(190, 381, True)),
])
def test_a_length_filter_keeping_no_stored_side_reads_the_flat_part_alone(tmp_path, steps, kl):
    # CO.1 of the GF180 deck: contact.to_edges().without_length(0.22)
    path = str(tmp_path / "shapes.gds")
    _planted(path)

    def chain(v):
        layer = v.to_edges()
        for name, args in steps:  # loop-ok: fixture
            layer = getattr(layer, name)(*args)
        return layer

    via = davinci.Layout(path).read_layer(*VIA)
    before = sum(_cpphier.route_counts()["hier"].get(n, 0) for n in ("with_length", "without_length"))
    got = chain(via)
    assert isinstance(got, _cpphier.HierCppEdges)
    assert got._eaxes == frozenset()
    assert sum(_cpphier.route_counts()["hier"].get(n, 0)
               for n in ("with_length", "without_length")) == before + 1
    flat = _flat_route(path, chain)
    assert _edges(got) == _edges(flat) == _edges_kl(kl(_region_kl(path).edges()))
    assert len(got) > 0, "the flat part's edges"
    # the read's flat merged region was never built: only the part was read
    assert object.__getattribute__(via, "_handle") is None


@pytest.mark.parametrize("steps", [
    (("without_length", (0.19,)),),
    (("with_length", (0.38,)),),
    (("with_length", (0.1, 0.2)),),
    (("without_angle", (0, True)), ("with_length", (0.2, None))),
])
def test_a_length_filter_keeping_a_stored_side_is_the_routes(tmp_path, steps):
    path = str(tmp_path / "shapes.gds")
    _planted(path)

    def chain(v):
        layer = v.to_edges()
        for name, args in steps:  # loop-ok: fixture
            layer = getattr(layer, name)(*args)
        return layer

    got = chain(davinci.Layout(path).read_layer(*VIA))
    assert not isinstance(got, _cpphier.HierCppEdges) or got._esrc is None
    flat = _flat_route(path, chain)
    assert _edges(got) == _edges(flat)
    assert got.size == flat.size > 0


@pytest.mark.parametrize("transient", [True, False])
def test_a_subsets_edges_do_not_keep_its_flat_region(tmp_path, monkeypatch, transient):
    # GF180 CO.6b: main_contact = contact - sramcore; main_contact.to_edges()
    # read by an edge relation
    monkeypatch.setattr(_cpphier, "_TRANSIENT_REGION", [transient])
    path = str(tmp_path / "shapes.gds")
    _planted(path)

    def small(v):
        return v.area_ratio(0.5, 1.5)

    via = davinci.Layout(path).read_layer(*VIA)
    subset = small(via)
    assert isinstance(subset, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    got = subset.to_edges().with_length(0.1, None)
    assert _edges(got) == _edges(_flat_route(path, lambda v: small(v).to_edges().with_length(0.1, None)))
    assert len(got) > 0
    built = _cpphier._HANDLE_SLOT.__get__(subset, cpproute.CppLayer) is not None
    assert built is not transient
    # a later reader of the region still gets it
    assert _boxes(subset) == _boxes(_flat_route(path, small))


def _points(layer):
    """An ``ongrid`` answer's marker points, sorted."""
    a = layer.edge_pair_array
    return sorted(zip(np.asarray(a.a_x1).tolist(), np.asarray(a.a_y1).tolist()))  # loop-ok: fixture


def _points_kl(path, grid):
    """KLayout's off-grid vertices of the merged via layer, sorted."""
    pairs = _region_kl(path).grid_check(grid, grid)
    return sorted((p.first.p1.x, p.first.p1.y) for p in pairs.each())  # loop-ok: fixture


@pytest.mark.parametrize("grid, offset, stored", [
    (0.005, 0, True),     # every corner and placement on the grid: certified from the rows
    (0.02, 0, True),      # 190 is off a 20 nm grid: those rows are placed beside the flat part's answer
    (0.005, 3, False),    # one placement 3 nm off the grid: likewise
])
def test_ongrid_certifies_the_stored_rectangles(tmp_path, grid, offset, stored):
    import klayout.db as kdb

    path = str(tmp_path / "shapes.gds")
    _planted(path)
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    # an off-grid vertex in the flat part (a polygon kissing a box), always
    top.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(35190, 0), kdb.Point(35500, 0),
                                                       kdb.Point(35190, 123)]))
    top.insert(kdb.CellInstArray(layout.cell_by_name("A"), kdb.Trans(40000 + offset, 0)))
    layout.write(path)
    before = _cpphier.route_counts()["hier"].get("ongrid", 0)
    got = davinci.Layout(path).read_layer(*VIA).ongrid(grid)
    assert (_cpphier.route_counts()["hier"].get("ongrid", 0) == before + 1) == stored
    want = _points_kl(path, int(round(grid * 1000)))
    assert want, "the fixture plants an off-grid vertex"
    assert _points(got) == want
    assert _points(_flat_route(path, lambda v: v.ongrid(grid))) == want


def _offgrid_pins(path, offset=0):
    """Rectangles with corners off a 5 nm grid, placed every orthogonal way.

    Cell A holds a 192 x 380 bar (x1 off) and a square whose y0 is 3 nm off;
    it is placed R0, R90, M45, R180 and as a 3 x 4 array, the R0 placement
    twice (a tie), and the top cell draws A's bar again on its R0 image (a
    twin) and one on-grid square: no flat part. ``offset`` moves one more
    placement of A that many dbu along x.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.layer(*VIA)
    a = layout.create_cell("A")
    a.shapes(via).insert(kdb.Box(0, 0, 192, 380))
    a.shapes(via).insert(kdb.Box(500, 3, 690, 193))
    top = layout.create_cell("TOP")
    t = kdb.Trans
    for trans in (t(0, 0), t(0, 0), t(t.R90, 5000, 0), t(t.M45, 10000, 0), t(t.R180, 15000, 1000)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(a.cell_index(), trans))
    top.insert(kdb.CellInstArray(a.cell_index(), t(20000, 0), kdb.Vector(1000, 0),
                                 kdb.Vector(0, 1000), 3, 4))
    top.insert(kdb.CellInstArray(a.cell_index(), t(40000 + offset, 0)))
    top.shapes(via).insert(kdb.Box(0, 0, 192, 380))
    top.shapes(via).insert(kdb.Box(35000, 0, 35190, 190))
    layout.write(path)


@pytest.mark.parametrize("offset, stored", [
    (0, True),    # placements on the grid: the off-grid rectangles' placed corners
    (3, False),   # one placement 3 nm off: every image may move off, the route answers
])
def test_ongrid_places_the_offgrid_rectangles(tmp_path, offset, stored):
    path = str(tmp_path / "pins.gds")
    _offgrid_pins(path, offset)
    before = _cpphier.route_counts()["hier"].get("ongrid", 0)
    got = davinci.Layout(path).read_layer(*VIA).ongrid(0.005)
    assert (_cpphier.route_counts()["hier"].get("ongrid", 0) == before + 1) == stored
    want = _points_kl(path, 5)
    assert want, "the fixture plants off-grid corners"
    assert _points(got) == want
    assert _points(_flat_route(path, lambda v: v.ongrid(0.005))) == want
