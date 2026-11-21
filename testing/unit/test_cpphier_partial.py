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
"""Partial booleans, tiled two-layer checks and the stored count, against KLayout.

A planted via hierarchy (1/0) and an other layer (2/0) that overlaps SOME
of the vias' images, each way a real active or poly layer meets a contact:

  A     three squares s1, s2, s3; its own 2/0 box covers s1 (s1 is inside
        in every placement). Placed R0 (twice: a tie), R90, M0, M90 and as a
        4 x 3 array; a top 2/0 box covers s2 of ONE array member (s2 is
        inside there, outside elsewhere) and one cuts s3 of the R0 copy.
  C     a square far from everything (outside everywhere), placed twice.
  D, E  a square in the hole of a 2/0 frame (outside), one in its body
        (inside): the ray test reads across the hole.
  F, G  a square cut by a 2/0 triangle's sloped edge; one beside another
        triangle whose box overlaps the square's but whose edge passes
        clear of its corner (outside).
  H, I  a square sharing an edge with a 2/0 box (outside: no area shared);
        one equal to a 2/0 box (inside).
  TOP   its own square on s2's image in the reached array member (a TWIN of
        a row that goes flat, so it must go flat with it), and two
        squares that abut (a crossing: the flat part) under a 2/0 box.

Every answer is held to KLayout 0.30.9's flat one, polygon for polygon or
pair for pair, and to be the hierarchical answer (rows stored, the flat
region not built).

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, OTHER = (1, 0), (2, 0)
SQUARE = (0, 0, 190, 190)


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
    was = (_cpphier.set_enabled(True), _cpphier.set_distance_enabled(True),
           _cpphier.set_partial_enabled(True))
    yield
    _cpphier.set_partial_enabled(was[2])
    _cpphier.set_distance_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _planted(path):
    """Write the hierarchy of the module docstring."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via, other = layout.layer(*VIA), layout.layer(*OTHER)

    def cell(name, boxes, others=()):
        made = layout.create_cell(name)
        for b in boxes:  # loop-ok: fixture
            made.shapes(via).insert(kdb.Box(*b))
        for b in others:  # loop-ok: fixture
            made.shapes(other).insert(kdb.Box(*b))
        return made

    a = cell("A", [SQUARE, (500, 0, 690, 190), (1000, 0, 1190, 190)], [(-100, -100, 300, 300)])
    singles = {name: cell(name, [SQUARE]) for name in "CDEFGHIJ"}  # loop-ok: fixture
    top = cell("TOP", [])

    def place(child, trans, lattice=None):
        if lattice is None:
            top.insert(kdb.CellInstArray(child.cell_index(), trans))
        else:
            cx, ry, n, m = lattice
            top.insert(kdb.CellInstArray(child.cell_index(), trans, kdb.Vector(cx, 0),
                                         kdb.Vector(0, ry), n, m))

    t = kdb.Trans
    place(a, t(0, 0))
    place(a, t(0, 0))                       # a tie
    place(a, t(t.R90, 10000, 0))
    place(a, t(t.M0, 0, 10000))
    place(a, t(t.M90, 10000, 10000))
    place(a, t(20000, 0), (3000, 2000, 4, 3))
    shapes = top.shapes(other)
    shapes.insert(kdb.Box(23400, 1900, 23800, 2300))      # s2 of member (1, 1) only
    top.shapes(via).insert(kdb.Box(23500, 2000, 23690, 2190))  # its twin
    shapes.insert(kdb.Box(1100, -50, 1300, 300))          # cuts s3 of the R0 copy
    place(singles["C"], t(50000, 0))
    place(singles["C"], t(t.R90, 55000, 0))
    frame = kdb.Polygon(kdb.Box(69000, -1000, 71000, 1000))
    frame.insert_hole(kdb.Box(69500, -500, 70500, 500))
    shapes.insert(frame)
    place(singles["D"], t(t.M90, 70000, 0))               # in the hole
    place(singles["E"], t(70700, 0))                      # in the frame's body
    shapes.insert(kdb.Polygon([kdb.Point(79900, -100), kdb.Point(80300, -100), kdb.Point(79900, 300)]))
    place(singles["F"], t(80000, 0))                      # cut by the slope
    shapes.insert(kdb.Polygon([kdb.Point(84700, -300), kdb.Point(85100, -300), kdb.Point(84700, 100)]))
    place(singles["G"], t(85000, 0))                      # clear of the slope
    shapes.insert(kdb.Box(90190, 0, 90400, 190))
    place(singles["H"], t(90000, 0))                      # an edge shared
    shapes.insert(kdb.Box(95000, 0, 95190, 190))
    place(singles["I"], t(95000, 0))                      # equal
    place(singles["J"], t(100000, 0))
    place(singles["J"], t(100190, 0))                     # abutting: a crossing
    shapes.insert(kdb.Box(100100, 0, 100300, 190))
    layout.write(path)


def _regions(path):
    """KLayout's merged via and other regions of the planted layout."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA)))
    other = kdb.Region(top.begin_shapes_rec(layout.layer(*OTHER)))
    via.merge()
    other.merge()
    return via, other


def _polygons_kl(region):
    """A KLayout region's merged polygons, each its sorted hull vertices."""
    out = []
    for poly in region.merged().each():  # loop-ok: fixture
        assert poly.holes() == 0
        out.append(tuple(sorted((p.x, p.y) for p in poly.each_point_hull())))
    return sorted(out)


def _polygons(layer):
    """Our layer's flat merged polygons, each its sorted vertices."""
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    out, start = [], 0
    for n in sizes.tolist():  # loop-ok: fixture
        out.append(tuple(sorted(zip(x[start:start + n].tolist(), y[start:start + n].tolist()))))
        start += n
    return sorted(out)


def _edge(e):
    """A KLayout edge as (x1, y1, x2, y2)."""
    return (e.p1.x, e.p1.y, e.p2.x, e.p2.y)


def _pairs_kl(pairs):
    """KLayout edge pairs, sorted."""
    return sorted((_edge(p.first), _edge(p.second)) for p in pairs.each())  # loop-ok: fixture


def _pairs(answer):
    """Our edge pairs, sorted."""
    first, second = _cpphier._pair_columns(answer)
    return sorted((tuple(f), tuple(s)) for f, s in zip(first.tolist(), second.tolist()))  # loop-ok: fixture


def _flat_built(layer):
    """Whether a hierarchical layer has built its flat region."""
    return _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is not None


def _open(path):
    """Our via and other reads."""
    layout = davinci.Layout(path)
    return layout.read_layer(*VIA), layout.read_layer(*OTHER)


@pytest.mark.parametrize("op", ["and", "not"])
def test_a_partial_boolean_keeps_the_settled_rows_stored(tmp_path, op):
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    before = _cpphier.route_counts()["hier"].get("partial rows flat", 0)
    got = via & other if op == "and" else via - other
    assert isinstance(got, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    flat_now = _cpphier.route_counts()["hier"]["partial rows flat"] - before
    # s2 (one array member reached), s3 (a cut image), F (a sloped cut) and
    # TOP's twin of s2 go flat; nothing else does
    assert flat_now == 4
    stored = got._hier_rows()
    # and: s1, E, I stay; not: C, D, G, H stay
    assert stored.shape[0] == (3 if op == "and" else 4)
    assert not _flat_built(got)
    kl_via, kl_other = _regions(path)
    want = kl_via & kl_other if op == "and" else kl_via - kl_other
    assert _polygons(got) == _polygons_kl(want)


@pytest.mark.parametrize("op", ["and", "not"])
def test_the_switch_gives_the_flat_routes_answer(tmp_path, op):
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    on = via & other if op == "and" else via - other
    _cpphier.set_partial_enabled(False)
    via, other = _open(path)
    off = via & other if op == "and" else via - other
    assert not isinstance(off, _cpphier.HierCppLayer)
    assert _polygons(on) == _polygons(off)


def test_a_subset_after_the_boolean_answers_as_stored(tmp_path):
    # the decks' form: cont_sq = (cont - edgeseal).squares(), then
    # (cont_sq & gatpoly) - svaricap
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    cont_sq = (via - other.sized(-5.0)).squares()
    got = (cont_sq & other) - other.sized(-0.1)
    assert isinstance(got, _cpphier.HierCppLayer)
    kl_via, kl_other = _regions(path)
    want = (kl_via.squares() & kl_other) - kl_other.sized(-100)
    assert want.count(), "the fixture leaves something"
    assert _polygons(got) == _polygons_kl(want)


@pytest.mark.parametrize("name", ["not_outside", "outside", "overlapping", "not_overlapping",
                                  "interacting", "not_interacting"])
def test_a_meet_keeps_the_decided_rows_stored(tmp_path, name):
    # CO.3 / CO.4 of the GF180 deck: main_contact.not_outside(poly2); CO.5a:
    # contact.interacting(...). H shares an edge with a 2/0 box: outside, and
    # interacting.
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    before = _cpphier.route_counts()["hier"].get(f"{name} rows flat", 0)
    got = getattr(via, name)(other)
    assert isinstance(got, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    # s2 (inside in one array member, outside elsewhere), TOP's twin of it
    # and s3 (cut in the R0 copy, outside elsewhere) go flat; F (cut by the
    # slope everywhere) is decided: it shares area
    assert _cpphier.route_counts()["hier"][f"{name} rows flat"] - before == 3
    assert got._hier_rows().shape[0] > 0
    assert not _flat_built(got)
    kl_via, kl_other = _regions(path)
    want = getattr(kl_via, name)(kl_other)
    assert want.count(), "the fixture keeps something"
    assert _polygons(got) == _polygons_kl(want)
    _cpphier._MEETS[0] = False
    try:
        via, other = _open(path)
        off = getattr(via, name)(other)
    finally:
        _cpphier._MEETS[0] = True
    assert not isinstance(off, _cpphier.HierCppLayer)
    assert _polygons(got) == _polygons(off)


@pytest.mark.parametrize("name", ["not_outside", "outside", "overlapping", "not_overlapping",
                                  "interacting", "not_interacting"])
def test_a_meet_of_a_subset_and_of_an_empty_argument(tmp_path, name):
    # main_contact = contact - sramcore, then its not_outside
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    subset = via - other.sized(-5.0)
    nothing = other.sized(-5.0)
    kl_via, kl_other = _regions(path)
    for got, want in ((getattr(subset, name)(other), getattr(kl_via, name)(kl_other)),  # loop-ok: two
                      (getattr(subset, name)(nothing),
                       getattr(kl_via, name)(kl_other.sized(-5000)))):
        assert isinstance(got, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
        assert _polygons(got) == _polygons_kl(want)


def test_a_counted_interaction_takes_the_route(tmp_path):
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    got = via.interacting(other, 1)
    assert not isinstance(got, _cpphier.HierCppLayer)
    kl_via, kl_other = _regions(path)
    assert _polygons(got) == _polygons_kl(kl_via.interacting(kl_other, 1))


def test_the_stored_count_is_the_merged_count(tmp_path):
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    kl_via, kl_other = _regions(path)
    for got, want in ((via & other, kl_via & kl_other), (via - other, kl_via - kl_other)):  # loop-ok: two
        assert got.size == want.merged().count()
        assert not got.is_empty()
        assert not _flat_built(got)
    empty = via & other.sized(-5.0)
    assert empty.is_empty() == (kl_via & kl_other.sized(-5000)).is_empty()


@pytest.mark.parametrize("near", [False, True])
@pytest.mark.parametrize("tile", [3, 1_000_000])
@pytest.mark.parametrize("check", ["enclosed", "separation"])
def test_a_tiled_two_layer_check_answers_klayouts_pairs(tmp_path, monkeypatch, check, tile, near):
    # a large derived other keeps the context pass out (the budget at 0
    # stands for 23,057 activ polygons); the tiles answer instead. `near`
    # hands each tile only the other layer's polygons within its halo;
    # otherwise every tile checks against the whole other layer
    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 0)
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", tile)
    monkeypatch.setattr(_cpphier, "_TILE_PARTNERS", [near])
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    derived = other.join(other)
    before = _cpphier.route_counts()["hier"].get(f"{check} tiled", 0)
    d = 0.15
    got = getattr(via - other.sized(-5.0), check)(derived, d, metric=davinci.euclidean)
    assert _cpphier.route_counts()["hier"][f"{check} tiled"] == before + 1
    kl_via, kl_other = _regions(path)
    if check == "enclosed":
        want = kl_via.enclosed_check(kl_other, 150)
    else:
        want = kl_via.separation_check(kl_other, 150)
    assert want.count(), "the fixture plants violations"
    assert _pairs(got) == _pairs_kl(want)


@pytest.mark.parametrize("check", ["enclosed", "separation"])
def test_the_tiles_are_released_before_the_flat_part_is_checked(tmp_path, monkeypatch, check):
    """The flat part (the rows not kept stored) is checked after the tiles; by then the tile cursor, the partner
    boxes and the reader's region are released -- 1.2.0's tiles were a generator its loop had exhausted -- so the
    flat part's check builds what it reads without them beside it (IHP greyhound cont, Cnt.c: +244 MiB)."""
    import sys

    from davinci.cpproute import CppLayer

    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 0)
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", 3)
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, other = _open(path)
    derived = other.join(other)
    held = []
    real = getattr(CppLayer, check)

    def spy(self, *args, **kwargs):
        caller = sys._getframe(1)
        if caller.f_code.co_name == "_hier_tiled":
            held.append(sorted(n for n in ("cursor", "partner_boxes", "region", "part")  # loop-ok: four names
                               if n in caller.f_locals))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CppLayer, check, spy)
    got = getattr(via - other.sized(-5.0), check)(derived, 0.15, metric=davinci.euclidean)
    assert held, "the fixture's tiled check has a flat part"
    assert all(names == [] for names in held), held
    kl_via, kl_other = _regions(path)
    want = getattr(kl_via, f"{check}_check")(kl_other, 150)
    assert _pairs(got) == _pairs_kl(want)


@pytest.mark.parametrize("check", ["enclosed", "separation"])
def test_a_partner_that_is_not_a_polygon_layer_gets_the_bodys_error(tmp_path, check):
    # the tiled path refuses before reading the partner, so the error is the
    # one the flat route raises
    path = str(tmp_path / "partial.gds")
    _planted(path)
    errors = []
    for enabled in (True, False):  # loop-ok: two routes
        _cpphier.set_partial_enabled(enabled)
        try:
            via, other = _open(path)
            with pytest.raises(TypeError) as caught:
                getattr(via, check)((other,), 0.15)
            errors.append(str(caught.value))
        finally:
            _cpphier.set_partial_enabled(True)
    assert errors[0] == errors[1]


def test_a_generated_layer_is_never_audited(tmp_path):
    # Layer.from_rings writes a zero variant column (rows in the top's frame):
    # read as a cell's rows they would be placed with that cell every time
    from davinci.layer import Layer

    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, _other = _open(path)
    made = Layer.from_rings(via, np.array([0, 0, 10, 10], dtype=np.int32),
                            np.array([0, 10, 10, 0], dtype=np.int32),
                            np.array([4], dtype=np.int64))
    assert _cpphier._deep_polygon_read(via)
    assert not _cpphier._deep_polygon_read(made)


def test_relate_images_refuses_rings_running_both_ways(tmp_path):
    path = str(tmp_path / "partial.gds")
    _planted(path)
    via, _other = _open(path)
    audit = _cpphier._audit_of(via)
    x = np.array([0, 0, 10, 10, 20, 30, 30, 20], dtype=np.int64)
    y = np.array([0, 10, 10, 0, 0, 0, 10, 10], dtype=np.int64)
    with pytest.raises(ValueError):
        audit.impl.relate_images(x, y, np.array([4, 4], dtype=np.int64))
