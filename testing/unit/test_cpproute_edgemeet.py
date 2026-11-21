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
"""``edges.interacting(edges)`` and ``edges.not_interacting(edges)`` on the C++ route.

The un-counted forms are answered in C++ (``bridge/edge_meet.cpp``): the
receiver's MERGED edges (``bridge::merged_edge_set``) that share a point
with some argument edge (or with none). Oracles:

* release 1.2.0's Python body's answers, frozen (``_frozen``), row for row as
  sorted rows, on hand-built collections -- crossings, an end on the
  other edge, two ends touching, collinear overlaps and gaps, an edge and
  its copy, a zero-length edge on and off an edge, sloped edges -- and on
  random collections;
* KLayout 0.30.9's ``Edges.interacting`` / ``not_interacting`` on the
  edges of random overlapping polygons (nothing there for a merge to
  change);
* the counted forms and a polygon argument: release 1.2.0's frozen
  answers.
"""

import random

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the edge meet runs on the CPU.
pytestmark = pytest.mark.host


def _matches(request, got, suffix="", route=None):
    """Whether a route answer equals release 1.2.0's frozen answer (see _frozen), on any route."""
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got, suffix, route=route)
    return got == want


#: (id, receiver rows, argument rows), product direction.
_CASES = [
    ("cross", [(0, 0, 100, 100), (0, 200, 100, 300)], [(0, 100, 100, 0)]),
    ("end-on-edge", [(50, 0, 50, 40)], [(0, 40, 100, 40)]),
    ("ends-touch", [(0, 0, 10, 0), (30, 0, 40, 0)], [(10, 0, 10, 10), (41, 0, 50, 0)]),
    ("collinear-overlap", [(0, 0, 100, 0)], [(150, 0, 90, 0)]),
    ("collinear-gap", [(0, 0, 100, 0)], [(101, 0, 150, 0)]),
    ("collinear-touch", [(0, 0, 100, 0)], [(100, 0, 150, 0)]),
    ("own-copy", [(0, 0, 100, 0), (0, 10, 100, 10)], [(0, 0, 100, 0)]),
    ("near-miss-slope", [(0, 0, 100, 37)], [(50, 19, 60, 30), (50, 18, 50, 18)]),
    ("dot-on-edge", [(30, 0, 30, 0), (31, 1, 31, 1)], [(0, 0, 100, 0)]),
    ("parallel-apart", [(0, 0, 100, 0)], [(0, 1, 100, 1)]),
    ("empty-argument", [(0, 0, 100, 0)], []),
    ("empty-receiver", [], [(0, 0, 100, 0)]),
]

_LINES = [((1, 0), (0, y)) for y in (0, 10, 25)] + [((0, 1), (x, 0)) for x in (0, 15)] + \
         [((1, 1), (0, 0)), ((1, -1), (0, 200)), ((2, 1), (0, 5)), ((3, -5), (40, 300))]


def _random_rows(rnd, n):
    """``n`` random edges: on shared lines (overlaps, touches) and free ones (crossings)."""
    rows = []
    for _ in range(n):  # loop-ok: fixture
        if rnd.random() < 0.5:
            (ux, uy), (bx, by) = rnd.choice(_LINES)
            t0 = rnd.randint(-5, 60)
            t1 = t0 + rnd.randint(1, 30)
            row = (bx + ux * t0, by + uy * t0, bx + ux * t1, by + uy * t1)
        else:
            x, y = rnd.randint(0, 200), rnd.randint(0, 200)
            row = (x, y, x + rnd.randint(-40, 40), y + rnd.randint(-40, 40))
            if row[:2] == row[2:]:
                row = (x, y, x + 1, y)
        rows.append(row if rnd.random() < 0.5 else (row[2], row[3], row[0], row[1]))
    return rows


def _random_case(seed):
    """``(id, receiver, argument)``: 120 and 60 random edges."""
    rnd = random.Random(seed)
    receiver = _random_rows(rnd, 120)
    return f"random{seed}", receiver, _random_rows(rnd, 60)


_FIELDS = [_random_case(seed) for seed in (1, 2, 3)]  # loop-ok: fixture


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(scope="module")
def _one_box(tmp_path_factory):
    """A layout of one box on 1/0 (dbu 0.001)."""
    import _gdsgen as g
    import _layoutgen

    path = str(tmp_path_factory.mktemp("edgemeet") / "one.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (9, 0), (9, 9), (0, 9)]))))


def _rows(layer):
    """An edge layer's edges as ``(x1, y1, x2, y2)`` rows, in its order."""
    ea = layer.edge_array
    return list(zip(*[c.tolist() for c in (ea.x1, ea.y1, ea.x2, ea.y2)]))  # loop-ok: four


def _ours(path, receiver, argument):
    """Both forms on the route, and the route counters' growth for them."""
    like = davinci.Layout(path).read_layer(1, 0).to_edges()
    a = cpproute._edge_layer(like, np.array(receiver, np.int64).reshape(-1, 4))
    b = cpproute._edge_layer(like, np.array(argument, np.int64).reshape(-1, 4))
    before = cpproute.route_counts()
    # SORTED: both routes read the receiver merged, and the two merges place
    # a merged edge at different rows (the geometry core's keeps the rows where
    # nothing merged in place)
    got = {"interacting": sorted(_rows(a.interacting(b))), "not_interacting": sorted(_rows(a.not_interacting(b)))}
    after = cpproute.route_counts()
    grew = {k: sum(after[k].get(n, 0) - before[k].get(n, 0) for n in ("interacting", "not_interacting"))
            for k in ("cpp", "fallback")}  # loop-ok: two
    return got, grew


class TestTheFrozenRows:
    """Hand-built and random collections: release 1.2.0's rows (sorted)."""

    @pytest.mark.parametrize("case", [c[0] for c in _CASES + _FIELDS])
    def test_rows_and_order(self, request, _one_box, case):
        _name, receiver, argument = next(c for c in _CASES + _FIELDS if c[0] == case)
        have, grew = _ours(_one_box, receiver, argument)
        assert grew == {"cpp": 2, "fallback": 0}
        # the frozen answer is release 1.2.0's rows (sorted)
        assert _matches(request, have)

    def test_the_random_cases_keep_and_drop(self, _one_box):
        """The fixture is not vacuous: both forms keep rows on every random case."""
        for _name, receiver, argument in _FIELDS:  # loop-ok: three
            have, _ = _ours(_one_box, receiver, argument)
            assert len(have["interacting"]) > 10 and len(have["not_interacting"]) > 10


def _write_field(path, seed):
    """Random overlapping boxes and diamonds on layers 1 and 2."""
    import _gdsgen as g
    import _layoutgen

    rnd = random.Random(seed)
    body = b""
    for layer in (1, 2):  # loop-ok: fixture
        for _ in range(100):  # loop-ok: fixture
            x, y = 10 * rnd.randint(0, 150), 10 * rnd.randint(0, 150)
            if rnd.random() < 0.3:
                r = 10 * rnd.randint(2, 8)
                ring = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
            else:
                w, h = 10 * rnd.randint(1, 20), 10 * rnd.randint(1, 20)
                ring = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            body += g.boundary(layer, 0, ring)
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _rail_field(seed):
    """``(receiver, argument)``: short edges everywhere, and an argument that also carries rails.

    The argument holds 6,000 short edges -- so the box grid's cells are
    about a 1/77 of the field each way and a field-spanning edge covers
    more than its 64-cell stamp limit -- plus 30 horizontal and 30 vertical
    rails across the field, some cut in two, a few on the same row, and
    10 long sloped edges (which stay on the grid's wide list). Receivers
    are short edges of every direction, some lying on a rail, some ending
    on one, some just beside one.
    """
    rnd = random.Random(seed)

    def short(x, y):
        return (x, y, x + rnd.randint(-30, 30), y + rnd.randint(-30, 30))

    argument = [short(rnd.randint(0, 100000), rnd.randint(0, 100000)) for _ in range(6000)]  # loop-ok: fixture
    rails_y = [rnd.randint(0, 100000) for _ in range(30)]  # loop-ok: fixture
    rails_x = [rnd.randint(0, 100000) for _ in range(30)]  # loop-ok: fixture
    for k, y in enumerate(rails_y):  # loop-ok: fixture
        if k % 3 == 0:
            argument += [(0, y, 40000, y), (100000, y, 45000, y)]  # cut in two, one reversed
        else:
            argument.append((0, y, 100000, y))
    argument.append((0, rails_y[1], 100000, rails_y[1]))  # one rail twice
    for x in rails_x:  # loop-ok: fixture
        argument.append((x, 100000, x, 0))
    argument += [(0, rnd.randint(0, 50000), 100000, rnd.randint(50000, 100000)) for _ in range(10)]  # loop-ok
    receiver = [short(rnd.randint(0, 100000), rnd.randint(0, 100000)) for _ in range(3000)]  # loop-ok: fixture
    for y in rails_y[:10]:  # loop-ok: fixture
        x = rnd.randint(0, 99000)
        receiver += [(x, y, x + 50, y), (x, y - 20, x, y), (x, y + 1, x + 40, y + 1), (42000, y, 43000, y)]
    for x in rails_x[:10]:  # loop-ok: fixture
        y = rnd.randint(0, 99000)
        receiver += [(x, y, x, y + 50), (x - 20, y, x, y), (x + 1, y, x + 1, y + 40)]
    return receiver, argument


class TestRailsInTheArgument:
    """Long horizontal and vertical argument edges, indexed by row and column: release 1.2.0's rows."""

    @pytest.mark.parametrize("seed", [1, 2])
    def test_rows_and_order(self, request, _one_box, seed):
        receiver, argument = _rail_field(seed)
        have, grew = _ours(_one_box, receiver, argument)
        assert grew == {"cpp": 2, "fallback": 0}
        # the frozen answer is release 1.2.0's rows (sorted)
        assert _matches(request, have)
        # the rail cases decide: receivers on, ending on and beside rails are among both answers
        assert len(have["interacting"]) > 50 and len(have["not_interacting"]) > 2000


class TestKLayoutsSelections:
    """The edges of random overlapping polygons: KLayout's selections.

    The reference reads the receiver MERGED and answers merged edges, and
    so does the route. The receiver handed to the route
    here is the reference's own merged edges, which the merge leaves as
    they are (``test_edge_merged_receiver`` holds the receivers it changes).
    """

    @pytest.mark.parametrize("seed", [1, 2])
    def test_both_forms(self, tmp_path, seed):
        import klayout.db as kdb

        path = _write_field(str(tmp_path / f"field{seed}.gds"), seed)
        ly = kdb.Layout()
        ly.read(path)
        top = ly.top_cell()
        ka, kb = (kdb.Region(top.begin_shapes_rec(ly.layer(n, 0))).edges() for n in (1, 2))  # loop-ok: two
        rows = lambda es: sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in es.each())  # noqa: E731
        like = davinci.Layout(path).read_layer(1, 0)
        a = cpproute._edge_layer(like, np.array(rows(ka.merged()), np.int64))
        b = cpproute._edge_layer(like, np.array(rows(kb), np.int64))
        before = cpproute.route_counts()["fallback"].get("interacting", 0)
        have = {"interacting": sorted(_rows(a.interacting(b))),
                "not_interacting": sorted(_rows(a.not_interacting(b)))}
        assert cpproute.route_counts()["fallback"].get("interacting", 0) == before
        assert have == {"interacting": rows(ka.interacting(kb)), "not_interacting": rows(ka.not_interacting(kb))}
        assert len(have["interacting"]) > 50 and len(have["not_interacting"]) > 50


class TestAnEdgeSelectionOnTheRoute:
    """``select`` on a route edge layer -- what ``with_length`` hands its rows to -- stays on the route."""

    @pytest.mark.parametrize("seed", [1])
    def test_with_length_and_its_complement(self, request, tmp_path, seed):
        """The route's own to_edges answer filtered on the route, and its rows filtered by release 1.2.0's body (frozen)."""
        path = _write_field(str(tmp_path / f"len{seed}.gds"), seed)
        polygons = davinci.Layout(path).read_layer(1, 0)
        edges = polygons.to_edges()  # route-born: its select is the route's
        before = cpproute.route_counts()["fallback"].get("select", 0)
        have = {"short": sorted(_rows(edges.with_length(None, 0.05))),
                "long": sorted(_rows(edges.without_length(None, 0.05))),
                "exact": sorted(_rows(edges.with_length(0.1)))}
        assert cpproute.route_counts()["fallback"].get("select", 0) == before
        # the frozen answer is release 1.2.0's filters of the same rows
        assert _matches(request, have)
        assert have["short"] and have["long"] and have["exact"]


def _write_wide_scene(path):
    """Layer 1/0: a box with short edges, two boxes with only long ones, a diamond touching the first."""
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(1, 0, ring) for ring in (  # loop-ok: fixture
        [(0, 0), (1000, 0), (1000, 100), (0, 100)],
        [(3000, 0), (5000, 0), (5000, 2000), (3000, 2000)],
        [(5300, 0), (7300, 0), (7300, 2000), (5300, 2000)],
        [(500, 100), (600, 200), (500, 300), (400, 200)]))
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _facts(layer):
    """``(count, ortho, ring)`` of a polygon answer, read through its polygon array."""
    pa = layer.polygon_array
    return len(pa), [bool(v) for v in pa.ortho.tolist()], [bool(v) for v in pa.ring.tolist()]


class TestAnAnswerOutlivesItsTemporaryArgument:
    """A selection whose argument was a temporary edge layer can show its polygons and be written.

    ``metal.not_interacting(metal.to_edges().with_length(None, x))`` -- the
    wide-metal rules' spelling -- builds its argument inline, so nothing
    holds it once the call returns. The answer is a reference into the
    receiver's merged rows, whose columns are filled through a throwaway
    layer the first time an accessor asks: the per-polygon facts must not
    depend on that layer, nor on the argument, staying alive.
    """

    @pytest.mark.parametrize("spelling", ["with_length", "without_length"])
    @pytest.mark.parametrize("route", ["cpp"])
    def test_polygon_array_after_a_collection(self, request, tmp_path, route, spelling):
        import gc

        path = _write_wide_scene(str(tmp_path / "wide.gds"))
        a = davinci.Layout(path).read_layer(1, 0)
        if spelling == "with_length":
            wide = a.not_interacting(a.to_edges().with_length(None, 0.6))
        else:
            wide = a.not_interacting(a.to_edges().without_length(0.1))
        gc.collect()
        got = _facts(wide)
        # the frozen answer is release 1.2.0's facts of the same selection
        assert _matches(request, got, route=route)
        if spelling == "with_length":
            assert got == (2, [True, True], [False, False])
        else:
            assert got[0] == 0

    def test_the_answer_is_written(self, tmp_path):
        import gc
        import importlib

        report_module = importlib.import_module("davinci.report")
        path = _write_wide_scene(str(tmp_path / "wide.gds"))
        layout = davinci.Layout(path)
        a = layout.read_layer(1, 0)
        before = report_module.current()
        try:
            declared = report_module.report(str(tmp_path / "wide.lyrdb"), layout)
            wide = a.not_interacting(a.to_edges().with_length(None, 0.6))
            gc.collect()
            wide.output("WIDE", "polygons without a short edge")
            declared.save()
            assert declared.layer_count == 1
        finally:
            report_module._current_report = before  # noqa: SLF001
        text = (tmp_path / "wide.lyrdb").read_text()
        assert text.count("<item>") == 2


class TestWhatFallsBack:
    """A count and a polygon argument: release 1.2.0's frozen answers, no fallback counted."""

    def test_a_count_and_a_polygon_argument(self, request, _one_box):
        like = davinci.Layout(_one_box).read_layer(1, 0)
        edges = cpproute._edge_layer(like.to_edges(), np.array(_CASES[0][1], np.int64))
        partner = cpproute._edge_layer(like.to_edges(), np.array(_CASES[0][2], np.int64))
        before = cpproute.route_counts()["fallback"].get("interacting", 0)
        counted = _rows(edges.interacting(partner, 1, 1))
        against_polygons = _rows(edges.interacting(like))
        assert cpproute.route_counts()["fallback"].get("interacting", 0) == before
        # the frozen answers are release 1.2.0's on the same edge layers
        assert _matches(request, counted, "counted")
        assert _matches(request, against_polygons, "polygons")
