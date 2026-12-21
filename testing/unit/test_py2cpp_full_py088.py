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
"""Edge-receiver distance checks through the public commands, against KLayout and against themselves.

``CppChecksMixin._cpp_edge_width`` (``width`` and ``space`` of an edge layer),
``_cpp_edge_two_layer`` (``separation``, ``overlap``, ``enclosing`` and
``enclosed`` of an edge layer against an edge layer) and
``_cpp_near_rectangle_edges`` (a check of a whole read's deferred rectangle
edges against a small edge partner) are routing bodies; each is checked here
by what the command answers, never by what the body calls.
"""
import _gdsgen as gds
import _layoutgen
import numpy as np
import pytest

import davinci
from davinci import _cppchecks, _cpphier, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

CHECKS = (("enclosed", "inside_check"), ("enclosing", "enclosing_check"),
          ("overlap", "overlap_check"), ("separation", "separation_check"))
METRICS = (("euclidean", "Euclidian"), ("projection", "Projection"))
D = 30

#: Edges in product direction (interior to the right): a strip, a wide one, a sloped one, and mixed covers.
WIDTH_CASES = {
    "strip": [(0, 20, 100, 20), (100, 0, 0, 0)],
    "wide": [(0, 60, 100, 60), (100, 0, 0, 0)],
    "sloped": [(0, 0, 100, 100), (120, 100, 20, 0)],
    "split": [(0, 20, 50, 20), (50, 20, 100, 20), (100, 0, 0, 0)],
    "reversed_part": [(0, 20, 100, 20), (100, 0, 0, 0), (150, 20, 50, 20)],
    "vertical": [(0, 0, 0, 100), (20, 100, 20, 0)],
}
PAIR_CASES = {
    "receiver-twice": ([(0, 0, 100, 0), (0, 0, 100, 0)], [(150, -20, 0, -20), (0, 20, 150, 20)]),
    "receiver-split": ([(0, 0, 50, 0), (50, 0, 100, 0)], [(150, -20, 0, -20), (0, 20, 150, 20)]),
    "partner-split": ([(0, 0, 100, 0), (100, 10, 0, 10)],
                      [(150, -20, 70, -20), (70, -20, 0, -20), (0, 20, 150, 20)]),
    "vertical-mixed": ([(0, 0, 0, 100), (0, 100, 0, 50), (0, 100, 0, 200)],
                       [(-20, 200, -20, 0), (20, 0, 20, 120), (20, 120, 20, 200)]),
    "crossing": ([(0, 0, 100, 0), (50, -50, 50, 50)], [(100, 10, 0, -10), (40, 60, 60, -60)]),
    "far_and_long": ([(1000 * i, 0, 1000 * i + 10, 0) for i in range(40)] + [(0, 500, 40000, 500), (40000, 520, 0, 520)],
                     [(1000 * i + 10, -20, 1000 * i, -20) for i in range(0, 40, 3)]
                     + [(5000, 480, 0, 480), (20000, 540, 30000, 540)]),
}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


@pytest.fixture(scope="module")
def like(tmp_path_factory):
    """A registered edge layer to build edge collections like."""
    path = str(tmp_path_factory.mktemp("py088") / "one.gds")
    ring = [(0, 0), (100, 0), (100, 100), (0, 100)]
    _layoutgen.write(path, gds.library(gds.structure("TOP", gds.boundary(1, 0, ring))))
    return davinci.Layout(path).read_layer(1, 0).to_edges()


def edge_layer(like, rows):
    return cpproute._edge_layer(like, np.array(rows, np.int64).reshape(-1, 4))


def pairs_of(layer, direction=True, ordered=False):
    """An edge-pair layer as sorted pairs; each pair's two edges sorted unless ``ordered`` keeps the first edge first."""
    ep = layer.edge_pair_array
    cols = [c.tolist() for c in (ep.a_x1, ep.a_y1, ep.a_x2, ep.a_y2,  # loop-ok: eight columns
                                 ep.b_x1, ep.b_y1, ep.b_x2, ep.b_y2)]
    rows = zip(*cols)
    if ordered:
        return sorted((r[:4], r[4:]) for r in rows)  # loop-ok: rows
    if not direction:
        return sorted(tuple(sorted((tuple(sorted((r[:2], r[2:4]))), tuple(sorted((r[4:6], r[6:])))))) for r in rows)
    return sorted(tuple(sorted((r[:4], r[4:]))) for r in rows)  # loop-ok: rows


def klayout_edges(rows):
    import klayout.db as kdb

    edges = kdb.Edges()
    for r in rows:  # loop-ok: fixture
        edges.insert(kdb.Edge(*r))
    return edges


def klayout_pairs(result, ordered=False):
    if ordered:
        return sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                       (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))
                      for p in result.each())  # loop-ok: rows
    return sorted(tuple(sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                                (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
                  for p in result.each())  # loop-ok: rows


def routed(call):
    """What ``call`` answers and how many checks the route answered and handed back."""
    before = cpproute.route_counts()
    answer = call()
    after = cpproute.route_counts()
    return answer, [sum(after[k].values()) - sum(before[k].values()) for k in ("cpp", "fallback")]  # loop-ok: two


@pytest.mark.parametrize("case", sorted(WIDTH_CASES))
@pytest.mark.parametrize("ours, theirs", METRICS + (("square", "Square"),))
def test_edge_width_is_klayouts(like, case, ours, theirs):
    import klayout.db as kdb

    rows = WIDTH_CASES[case]
    got, (answered, refused) = routed(lambda: edge_layer(like, rows).width(D / 1000.0, metric=getattr(davinci, ours)))
    assert (answered, refused) == (1, 0)
    want = klayout_pairs(klayout_edges(rows).width_check(D, False, getattr(kdb.Metrics, theirs)))
    assert pairs_of(got) == want
    if case in ("strip", "sloped", "vertical"):
        assert want


@pytest.mark.parametrize("case", sorted(WIDTH_CASES))
@pytest.mark.parametrize("metric", ["euclidean", "projection", "square"])
def test_edge_space_of_the_reversed_edges_is_the_width(like, case, metric):
    # the empty sides of the reversed collection are the material sides of the collection
    rows = WIDTH_CASES[case]
    reverse = [(x2, y2, x1, y1) for x1, y1, x2, y2 in rows]
    space, (answered, refused) = routed(
        lambda: edge_layer(like, reverse).space(D / 1000.0, metric=getattr(davinci, metric)))
    assert (answered, refused) == (1, 0)
    width = edge_layer(like, rows).width(D / 1000.0, metric=getattr(davinci, metric))
    want = pairs_of(width, direction=False)
    assert pairs_of(space, direction=False) == want
    if case in ("strip", "sloped", "vertical"):
        assert want
    # the material sides face each other: the collection itself has no space pair
    assert not pairs_of(edge_layer(like, rows).space(D / 1000.0, metric=getattr(davinci, metric)))


@pytest.mark.parametrize("case", sorted(PAIR_CASES))
def test_edge_two_layer_checks_are_klayouts(like, case):
    import klayout.db as kdb

    mine, partner = PAIR_CASES[case]
    seen = 0
    for command, check in CHECKS:  # loop-ok: four commands
        for ours, theirs in METRICS + (("square", "Square"),):  # loop-ok: three metrics
            for whole in (False, True):  # loop-ok: two forms
                options = [getattr(davinci, ours)] + ([davinci.whole_edges] if whole else [])
                got, (answered, refused) = routed(
                    lambda: getattr(edge_layer(like, mine), command)(edge_layer(like, partner), D / 1000.0, *options))
                assert (answered, refused) == (1, 0), (command, ours, whole)
                want = klayout_pairs(getattr(klayout_edges(mine), check)(
                    klayout_edges(partner), D, whole, getattr(kdb.Metrics, theirs)), ordered=True)
                # the receiver's edge first, as the reference writes it
                assert pairs_of(got, ordered=True) == want, (command, ours, whole)
                seen += len(want)
    assert seen > 0


# ------------------------------------------------ deferred rectangle edges against a small partner

VIA, METAL = (1, 0), (2, 0)


@pytest.fixture
def hierarchical(monkeypatch):
    """The hierarchical answers on, the router's floors off, one partner edge per row allowed."""
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    monkeypatch.setattr(_cppchecks, "_FEW_PARTNERS", 1)
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True))
    yield
    _cpphier.set_partial_enabled(was[1])
    _cpphier.set_enabled(was[0])


def planted(path):
    """Vias (1/0): a bar and a square cell placed R0, R90, M45 and as an array, a lone square; metal (2/0) beside them."""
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
    top.insert(kdb.CellInstArray(a.cell_index(), t(20000, 0), kdb.Vector(1000, 0), kdb.Vector(0, 1000), 3, 4))
    top.shapes(via).insert(kdb.Box(35000, 0, 35190, 190))
    top.shapes(metal).insert(kdb.Box(-50, -50, 190, 430))
    top.shapes(metal).insert(kdb.Box(20100, -100, 20150, 4000))
    top.shapes(metal).insert(kdb.Box(34990, -30, 35260, 220))
    layout.write(path)


@pytest.mark.parametrize("command, check, d, ours, theirs", [
    ("enclosed", "inside_check", 60, "projection", "Projection"),
    ("enclosed", "inside_check", 60, "euclidean", "Euclidian"),
    ("separation", "separation_check", 60, "projection", "Projection"),
    ("separation", "separation_check", 400, "euclidean", "Euclidian"),
])
def test_rectangle_edges_near_the_partner_answer_klayouts_pairs(tmp_path, hierarchical, command, check, d, ours, theirs):
    import klayout.db as kdb

    path = str(tmp_path / "near.gds")
    planted(path)
    layout = davinci.Layout(path)
    via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
    key = f"{command}: rectangle edges near the partner"
    before = _cpphier._ANSWERED[key]
    got = getattr(via.to_edges(), command)(metal.to_edges(), d / 1000.0, metric=getattr(davinci, ours))
    assert _cpphier._ANSWERED[key] == before + 1
    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    regions = [kdb.Region(top.begin_shapes_rec(ly.layer(*lp))) for lp in (VIA, METAL)]  # loop-ok: two layers
    for region in regions:  # loop-ok: two layers
        region.merge()
    want = klayout_pairs(getattr(regions[0].edges(), check)(regions[1].edges(), d, False, getattr(kdb.Metrics, theirs)))
    first, second = _cpphier._pair_columns(got)
    have = sorted(tuple(sorted((tuple(a), tuple(b)))) for a, b in zip(first.tolist(), second.tolist()))  # loop-ok: rows
    assert have == want
    if command == "enclosed" and ours == "projection":
        assert want
