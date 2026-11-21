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
"""Flat sets of an audited cut layer built for one reader and not kept.

``davinci._cppmeets.settled_copy``: an edge relation or a distance check of
deferred rectangle edges reads a copy of them settled for that call, so the
layer stays deferred and the answer does not keep the copy.
``davinci._cppmeets.unkept_read_region``: the read's flat region read as an
argument is built while the read holds none, and lent to the next reader
(``davinci._cppheld.lend_region``) until a table's end or the budget.
``CppChecksMixin._cpp_empty_partner``: a two-layer check against a partner
known empty answers no pair before any pass or merge. The GF180
contact table's CO.6a / CO.6b chain is the model:
``main_contact_edges.not_outside(pairs' edges)``, ``extended_in``,
``main_contact_edges.interacting(...) - cond`` and
``contact_edges.enclosed(edges, d, projection)``.

The planted vias (1/0): cell A, a 190 x 380 bar and a square, placed R0,
R90, M45 and as a 3 x 4 array; a lone square in the top cell. Metal (2/0) in
the top cell: a box whose right side runs along the R0 bar's right side, a
strip crossing the array's bars, and a box enclosing the lone square.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest

import davinci
from davinci import _cppchecks, _cppheld, _cpphier, _cppmeets, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, METAL = (1, 0), (2, 0)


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
    """Write the vias and the metal of the module docstring."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via, metal = layout.layer(*VIA), layout.layer(*METAL)
    a = layout.create_cell("A")
    a.shapes(via).insert(kdb.Box(0, 0, 190, 380))
    a.shapes(via).insert(kdb.Box(500, 0, 690, 190))
    top = layout.create_cell("TOP")
    t = kdb.Trans
    for trans in (t(0, 0), t(t.R90, 5000, 0), t(t.M45, 10000, 0)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(a.cell_index(), trans))
    top.insert(kdb.CellInstArray(a.cell_index(), t(20000, 0), kdb.Vector(1000, 0),
                                 kdb.Vector(0, 1000), 3, 4))
    top.shapes(via).insert(kdb.Box(35000, 0, 35190, 190))
    top.shapes(metal).insert(kdb.Box(-50, -50, 190, 430))
    top.shapes(metal).insert(kdb.Box(20100, -100, 20150, 4000))
    top.shapes(metal).insert(kdb.Box(34990, -30, 35260, 220))
    layout.write(path)


def _edges(layer):
    """An edge layer's edges as directed tuples, sorted."""
    return sorted(map(tuple, cpproute.CppLayer.adopt(layer)._cpp_edges().rows().tolist()))


def _pairs(layer):
    """An edge-pair layer's pairs as sorted tuples of its two edges."""
    first, second = _cpphier._pair_columns(layer)
    return sorted(tuple(sorted((tuple(a), tuple(b))))  # loop-ok: fixture
                  for a, b in zip(first.tolist(), second.tolist()))


def _flat_route(path, fn):
    """``fn(layout)`` on the flat route (the hierarchical answers off)."""
    was = _cpphier.set_enabled(False)
    try:
        return fn(davinci.Layout(path))
    finally:
        _cpphier.set_enabled(was)


def _kl(path):
    """KLayout's merged via and metal regions."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = [kdb.Region(top.begin_shapes_rec(layout.layer(*lp))) for lp in (VIA, METAL)]  # loop-ok: two
    for region in regions:  # loop-ok: two
        region.merge()
    return regions


def _kl_edges(edges):
    """KLayout edges as directed tuples, sorted."""
    return sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in edges.each())  # loop-ok: fixture


def _chain(layout):
    """The CO.6b shape: the cover, its corners and the adjacent edges."""
    via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
    edges = via.to_edges()
    cond = edges.not_outside(metal.to_edges())
    corner = cond.extended_in(0.002)
    return edges, cond, edges.interacting(corner) - cond


@pytest.mark.parametrize("apart", [True, False])
def test_an_edge_relation_reads_a_copy_and_the_layer_stays_deferred(tmp_path, monkeypatch, apart):
    monkeypatch.setattr(_cppmeets, "_EDGES_APART", [apart])
    path = str(tmp_path / "apart.gds")
    _planted(path)
    edges, cond, check = _chain(davinci.Layout(path))
    assert isinstance(edges, _cpphier.HierCppEdges)
    assert (object.__getattribute__(edges, "_esrc") is not None) is apart
    _, want_cond, want_check = _flat_route(path, _chain)
    assert _edges(cond) == _edges(want_cond)
    assert _edges(check) == _edges(want_check)
    via, metal = _kl(path)
    assert _edges(cond) == _kl_edges(via.edges().not_outside(metal.edges()))
    assert len(cond) > 0 and len(check) > 0
    # the answer owns its edges: no reference into a settled copy
    assert bool(cond.is_ref) is not apart


@pytest.mark.parametrize("negate", [False, True])
def test_an_edge_meet_with_edges_or_polygons_is_the_routes(tmp_path, negate):
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def meet(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        name = "not_interacting" if negate else "interacting"
        edges = via.to_edges()
        return getattr(edges, name)(metal), getattr(edges, name)(metal.to_edges())

    got = meet(davinci.Layout(path))
    want = _flat_route(path, meet)
    assert [_edges(g) for g in got] == [_edges(w) for w in want]
    via, metal = _kl(path)
    kl = via.edges().not_interacting(metal) if negate else via.edges().interacting(metal)
    assert _edges(got[0]) == _kl_edges(kl)


@pytest.mark.parametrize("apart", [True, False])
def test_a_distance_check_of_deferred_edges_reads_a_copy(tmp_path, monkeypatch, apart):
    # GF180 CO.6a: contact_edges.enclosed(eol_edges, 0.06, projection)
    monkeypatch.setattr(_cppmeets, "_EDGES_APART", [apart])
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def check(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        edges = via.to_edges()
        return edges, edges.enclosed(metal.to_edges(), 0.06, metric=davinci.projection)

    edges, got = check(davinci.Layout(path))
    assert (object.__getattribute__(edges, "_esrc") is not None) is apart
    assert _pairs(got) == _pairs(_flat_route(path, check)[1])
    assert len(got) > 0


@pytest.mark.parametrize("metric", ["projection", "euclidean"])
@pytest.mark.parametrize("check_name", ["enclosed", "separation"])
def test_a_check_of_deferred_edges_reads_only_the_rectangles_near_the_partner(tmp_path, monkeypatch,
                                                                              check_name, metric):
    # GF180 V3.3c: via3.to_edges().enclosed(eol_edges, 0.06, projection); the
    # partner here is the metal's edges, few beside the vias' images once the
    # partner-share floor is one edge per row
    monkeypatch.setattr(_cppchecks, "_FEW_PARTNERS", 1)
    path = str(tmp_path / "near.gds")
    _planted(path)

    def check(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        return getattr(via.to_edges(), check_name)(metal.to_edges(), 0.06,
                                                   metric=getattr(davinci, metric))

    key = f"{check_name}: rectangle edges near the partner"
    before = _cpphier._ANSWERED[key]
    got = check(davinci.Layout(path))
    assert _cpphier._ANSWERED[key] == before + 1
    monkeypatch.setattr(_cppchecks, "_NEAR_RECTANGLES", [False])
    every = check(davinci.Layout(path))
    assert _cpphier._ANSWERED[key] == before + 1
    assert _pairs(got) == _pairs(every)
    assert _pairs(got) == _pairs(_flat_route(path, check))
    if check_name == "enclosed":
        assert len(got) > 0


def test_a_large_partner_settles_every_edge(tmp_path):
    # the metal's 12 edges against 31 via images: more than one edge per
    # _FEW_PARTNERS (16) rows, so the whole edge set is read as before
    path = str(tmp_path / "near.gds")
    _planted(path)
    layout = davinci.Layout(path)
    via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
    key = "enclosed: rectangle edges near the partner"
    before = _cpphier._ANSWERED[key]
    via.to_edges().enclosed(metal.to_edges(), 0.06, metric=davinci.projection)
    assert _cpphier._ANSWERED[key] == before


@pytest.mark.parametrize("apart", [True, False])
@pytest.mark.parametrize("check_name", ["separation", "enclosed"])
def test_a_check_of_deferred_edges_against_themselves_keeps_no_set(tmp_path, monkeypatch, apart, check_name):
    # one settled copy is both sides: the two sides stay one set (the
    # answer is the flat route's), and the layer itself stays deferred
    monkeypatch.setattr(_cppmeets, "_EDGES_APART", [apart])
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def check(layout):
        edges = layout.read_layer(*VIA).to_edges()
        return edges, getattr(edges, check_name)(edges, 0.4)

    edges, got = check(davinci.Layout(path))
    assert (object.__getattribute__(edges, "_esrc") is not None) is apart
    assert _pairs(got) == _pairs(_flat_route(path, check)[1])
    if check_name == "separation":
        # the bar and the square of cell A stand 0.31 um apart in each image
        assert len(got) > 0
        via, _ = _kl(path)
        kl = via.edges().separation_check(via.edges(), 400)
        assert len(got) == kl.count()


@pytest.mark.parametrize("unkept", [True, False])
def test_the_reads_region_read_as_an_argument_is_not_kept(tmp_path, monkeypatch, unkept):
    # GF180 CO.2b: poss_4_4_contact....interacting(contact, 16)
    monkeypatch.setattr(_cppmeets, "_UNKEPT_READ", [unkept])
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def counted(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        assert via.to_edges() is not None  # the driver audits the read
        return via, metal.interacting(via, 1, 2)

    def boxes(layer):
        x, y, _ = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
        return sorted(zip(x.tolist(), y.tolist()))

    via, got = counted(davinci.Layout(path))
    want = _flat_route(path, counted)[1]
    # the strip meets four bars and is dropped; the other two boxes meet one
    assert len(got) == len(want) == 2
    assert boxes(got) == boxes(want)
    built = _cpphier._HANDLE_SLOT.__get__(via, cpproute.CppLayer) is not None
    assert built is not unkept


@pytest.mark.parametrize("command", ["and", "not", "edges and"])
def test_a_booleans_argument_read_keeps_no_region(tmp_path, command):
    # GF180 setup: `natcomp = nat & comp` kept comp's flat region, so every
    # later `poly2 - comp` (PL.3a, in each table worker) was no deep pair
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def counted(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        assert via.to_edges() is not None  # the driver audits the read
        if command == "and":
            return via, metal & via
        if command == "not":
            return via, metal - via
        return via, metal.to_edges() & via

    def rows(layer):
        held = cpproute.CppLayer.adopt(layer)
        if command == "edges and":
            return _edges(layer)
        x, y, _ = held._cpp_region().rings()
        return sorted(zip(x.tolist(), y.tolist()))

    built_before = (_cpphier._ANSWERED["read region unkept"]
                    + _cpphier._ANSWERED["read region lent again"])
    via, got = counted(davinci.Layout(path))
    built_after = (_cpphier._ANSWERED["read region unkept"]
                   + _cpphier._ANSWERED["read region lent again"])
    want = _flat_route(path, counted)[1]
    assert rows(got) == rows(want)
    # the argument's region was built (or lent) for this reader, not kept
    assert built_after > built_before
    assert _cpphier._HANDLE_SLOT.__get__(via, cpproute.CppLayer) is None


class _Reader:
    """A stand-in read for the budget test: weak-referenceable, nothing else."""


@pytest.mark.parametrize("lend", [True, False])
def test_the_reads_region_is_lent_to_its_next_reader(tmp_path, monkeypatch, lend):
    # IHP Gat.a1 / Gat.a2: two readers of activ_drw in one table
    monkeypatch.setattr(_cppheld, "_LEND_REGIONS", [lend])
    path = str(tmp_path / "apart.gds")
    _planted(path)

    def counted(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        assert via.to_edges() is not None  # the driver audits the read
        return via, metal.interacting(via, 1, 2), metal.not_interacting(via)

    def boxes(layer):
        x, y, _ = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
        return sorted(zip(x.tolist(), y.tolist()))

    lent_before = _cpphier._ANSWERED["read region lent again"]
    via, *got = counted(davinci.Layout(path))
    want = _flat_route(path, counted)[1:]
    assert [boxes(g) for g in got] == [boxes(w) for w in want]
    assert (_cpphier._ANSWERED["read region lent again"] > lent_before) is lend
    # the read holds no region of its own; its readers share the lent one
    assert _cpphier._HANDLE_SLOT.__get__(via, cpproute.CppLayer) is None
    first = cpproute.region_of(via)
    assert (cpproute.region_of(via) is first) is lend
    assert (_cppheld.lent_region(via) is first) is lend
    # the read's own command adopts the lent region: no second merge
    own = via._cpp_region()
    assert (own is first) is lend
    assert _cppheld.lent_region(via) is None


def test_a_lent_region_goes_at_a_tables_end_and_past_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(_cppheld, "_LEND_REGIONS", [True])
    path = str(tmp_path / "apart.gds")
    _planted(path)
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA)
    assert via.to_edges() is not None
    first = cpproute.region_of(via)
    assert _cppheld.lent_region(via) is first
    assert _cppheld.release_lent_regions() == _cppheld.region_bytes(first)
    assert _cppheld.lent_region(via) is None
    again = cpproute.region_of(via)
    assert again is not first
    assert sorted(zip(*again.rings()[:2])) == sorted(zip(*first.rings()[:2]))
    # past the budget the least recently used goes; the newest stays
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    other = _Reader()
    _cppheld.lend_region(other, again)
    assert _cppheld.lent_region(via) is None
    assert _cppheld.lent_region(other) is again
    _cppheld.release_lent_regions()


def _empty_partner_layers(layout, subject, partner):
    """The receiver and an empty partner for the empty-partner checks."""
    via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
    assert via.to_edges() is not None  # the driver audits the read
    receiver = via if subject == "read" else via.not_outside(metal)
    absent = layout.read_layer(9, 0)  # drawn nowhere
    return receiver, absent if partner == "absent read" else metal & absent


@pytest.mark.parametrize("short", [True, False])
@pytest.mark.parametrize("check_name", ["enclosed", "separation", "enclosing", "overlap"])
@pytest.mark.parametrize("subject", ["read", "subset"])
@pytest.mark.parametrize("partner", ["absent read", "empty boolean"])
def test_a_two_layer_check_against_an_empty_partner_answers_no_pair(tmp_path, monkeypatch, short, check_name,
                                                                    subject, partner):
    # IHP Cnt.c.SRAM: cont_nsvaricap.enclosed(sram_drw) on a design that draws no SRAM
    monkeypatch.setattr(_cppchecks, "_EMPTY_PARTNER", [short])
    path = str(tmp_path / "apart.gds")
    _planted(path)
    key = f"{check_name}: empty partner"
    before = _cpphier._ANSWERED[key]
    receiver, other = _empty_partner_layers(davinci.Layout(path), subject, partner)
    got = getattr(receiver, check_name)(other, 0.5)
    assert len(got) == 0
    if partner == "absent read":
        assert (_cpphier._ANSWERED[key] > before) is short
    via, _ = _kl(path)
    import klayout.db as kdb

    assert getattr(via, f"{check_name}_check")(kdb.Region(), 500).count() == 0


@pytest.mark.parametrize("check_name", ["enclosed", "separation"])
def test_a_check_against_a_partner_with_rows_takes_its_path(tmp_path, check_name):
    # the negative control: a partner that holds rows is never answered empty
    path = str(tmp_path / "apart.gds")
    _planted(path)
    key = f"{check_name}: empty partner"
    before = _cpphier._ANSWERED[key]

    def check(layout):
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        assert via.to_edges() is not None
        return getattr(via, check_name)(metal, 0.5)

    got = check(davinci.Layout(path))
    assert _cpphier._ANSWERED[key] == before
    assert _pairs(got) == _pairs(_flat_route(path, check))
    assert len(got) > 0
