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
"""``edges.with_length`` / ``without_length`` on the C++ route, and what a selection keeps.

The length filters are answered in C++ (``bridge/edge_length.cpp``) as
references into their receiver. Oracles:

* on hand-built edges -- integer lengths at a bound, sloped edges whose
  exact and rounded lengths straddle a bound, lone zero-length edges, both
  directions -- and on random edges, for every window form: every call
  answered on the route, none falling back; the kept edges written in the
  tests where a case decides; the route's own answer the same, order
  included, on a second run;
* argument refusals for a ``both`` word or a negative bound, plus native
  length filtering beyond the preserved body's coordinate window;
* MEMORY BY CONSTRUCTION: a selection of a route edge layer leaves the
  owner's columns unbuilt, and the selection's own edges are read from
  its handle -- the owner is built only when something reads the owner.
"""

import random
import re

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the length filter runs on the CPU.
pytestmark = pytest.mark.host

#: (id, rows), product direction, dbu 0.001.
_CASES = [
    ("at-the-bound", [(0, 0, 220, 0), (0, 10, 0, 230), (0, 20, 219, 20), (0, 30, 221, 30)]),
    # 155^2 + 156^2 = 48,361: exact 219.91, rounded 220; 155^2 + 155^2: 219.2 -> 219
    ("sloped-rounding", [(0, 0, 155, 156), (0, 0, 155, 155), (300, 0, 145, 156), (0, 0, 132, 176)]),
    ("reversed", [(220, 0, 0, 0), (0, 230, 0, 10), (155, 156, 0, 0)]),
    ("zero-length", [(5, 5, 5, 5), (0, 0, 220, 0), (7, 7, 7, 7)]),
    ("mixed", [(0, 0, 100, 0), (0, 0, 300, 0), (0, 0, 220, 0), (10, 10, 10, 10), (0, 0, 3, 4)]),
    # the window's own edge, 2**29, is inside it
    ("at-the-window", [(536_870_692, 0, 536_870_912, 0), (-536_870_912, 5, -536_870_912, 235)]),
    ("empty", []),
]

#: The windows, as a deck writes them (microns).
_WINDOWS = [(0.22,), (0.22, None), (None, 0.22), (0.1, 0.3), (0.2195, 0.2205), (0.0, None), (0.3, 0.1)]


def _random_rows(seed, n=300):
    """``n`` random edges around the 0.22 um bound, some sloped, some points."""
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):  # loop-ok: fixture
        x, y = rnd.randint(-5000, 5000), rnd.randint(-5000, 5000)
        pick = rnd.random()
        if pick < 0.05:
            rows.append((x, y, x, y))
        elif pick < 0.5:
            length = rnd.choice((100, 219, 220, 221, 300))
            rows.append((x, y, x + length, y) if rnd.random() < 0.5 else (x, y, x, y - length))
        else:
            rows.append((x, y, x + rnd.randint(-250, 250), y + rnd.randint(-250, 250)))
    return rows


_FIELDS = [(f"random{seed}", _random_rows(seed)) for seed in (1, 2, 3)]  # loop-ok: fixture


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

    path = str(tmp_path_factory.mktemp("lengths") / "one.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (9, 0), (9, 9), (0, 9)]))))


@pytest.fixture(scope="module")
def _contacts(tmp_path_factory):
    """Contacts on 1/0: 0.22 um squares, one 0.22 x 0.23, one sloped quadrilateral."""
    import _gdsgen as g
    import _layoutgen

    body = b""
    for i in range(6):  # loop-ok: fixture
        x = 500 * i
        body += g.boundary(1, 0, [(x, 0), (x + 220, 0), (x + 220, 220), (x, 220)])
    body += g.boundary(1, 0, [(4000, 0), (4220, 0), (4220, 230), (4000, 230)])
    body += g.boundary(1, 0, [(5000, 0), (5155, 156), (5000, 312), (4845, 156)])
    path = str(tmp_path_factory.mktemp("lengths") / "contacts.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _rows(layer):
    """An edge layer's edges as ``(poly_id, x1, y1, x2, y2)`` rows, in its order."""
    ea = layer.edge_array
    return list(zip(*[c.tolist() for c in (ea.poly_id, ea.x1, ea.y1, ea.x2, ea.y2)]))  # loop-ok: five


def _counts(before, names=("with_length", "without_length")):
    """How many calls the route answered and how many fell back since ``before``."""
    after = cpproute.route_counts()
    return {k: sum(after[k].get(n, 0) - before[k].get(n, 0) for n in names) for k in ("cpp", "fallback")}  # loop-ok


def _filtered(path, rows, window):
    """Both forms of one window over ``rows``, on the route: their rows, and the route counts."""
    like = davinci.Layout(path).read_layer(1, 0).to_edges()
    edges = cpproute._edge_layer(like, np.array(rows, np.int64).reshape(-1, 4))
    before = cpproute.route_counts()
    got = {"with": _rows(edges.with_length(*window)), "without": _rows(edges.without_length(*window))}
    return got, _counts(before)


def _edge_multiset(got):
    """Both forms' answers as sorted coordinate rows, order aside."""
    return {form: sorted(r[1:] for r in rows) for form, rows in got.items()}  # loop-ok: two forms


class TestTheRoutedRows:
    """Hand-built and random edges, every window: answered on the route, and a stable answer."""

    @pytest.mark.parametrize("window", _WINDOWS, ids=str)
    @pytest.mark.parametrize("case", [c[0] for c in _CASES + _FIELDS])
    def test_rows(self, _one_box, case, window):
        rows = next(c[1] for c in _CASES + _FIELDS if c[0] == case)
        _have, grew = _filtered(_one_box, rows, window)
        assert grew == {"cpp": 2, "fallback": 0}

    @pytest.mark.parametrize("route", ["cpp"])
    @pytest.mark.parametrize("case", ["mixed", "zero-length", "random1"])
    def test_each_route_answers_the_same_twice(self, _one_box, route, case):
        """The route's own answer, row order and ids included, does not change between runs."""
        rows = next(c[1] for c in _CASES + _FIELDS if c[0] == case)
        first, _ = _filtered(_one_box, rows, (0.1, 0.3))
        second, _ = _filtered(_one_box, rows, (0.1, 0.3))
        assert first == second

    def test_the_fixture_decides(self, _one_box):
        """The rounding case is not vacuous: the exact form keeps the sloped 220 and drops the 219."""
        have, _ = _filtered(_one_box, _CASES[1][1], (0.22,))
        assert _edge_multiset(have)["with"] == sorted([(0, 0, 155, 156), (300, 0, 145, 156), (0, 0, 132, 176)])

    def test_a_lone_point_measures_zero(self, _one_box):
        """A merged reading's lone points have length 0: kept where the window holds 0, nowhere else."""
        points = [(5, 5, 5, 5), (7, 7, 7, 7)]
        rows = _CASES[3][1]
        for window, form in (((None, 0.22), "with"), ((0.0,), "with"), ((0.22,), "without")):  # loop-ok: three
            have, grew = _filtered(_one_box, rows, window)
            assert grew == {"cpp": 2, "fallback": 0}
            assert [r for r in _edge_multiset(have)[form] if r[:2] == r[2:]] == points, window
        have, _ = _filtered(_one_box, rows, (0.22,))
        assert _edge_multiset(have)["with"] == [(0, 0, 220, 0)]


class TestTheBodysRefusals:
    """Argument refusals stay explicit while coordinate arithmetic widens."""

    def test_both_on_edges(self, _one_box):
        like = davinci.Layout(_one_box).read_layer(1, 0).to_edges()
        edges = cpproute._edge_layer(like, np.array([(0, 0, 220, 0)], np.int64))
        before = cpproute.route_counts()
        with pytest.raises(TypeError, match="edge PAIR option"):
            edges.with_length(0.1, None, "both")
        assert _counts(before) == {"cpp": 0, "fallback": 0}

    def test_negative_bound(self, _one_box):
        like = davinci.Layout(_one_box).read_layer(1, 0).to_edges()
        edges = cpproute._edge_layer(like, np.array([(0, 0, 220, 0)], np.int64))
        with pytest.raises(ValueError, match="lengths in microns"):
            edges.without_length(-0.1, 0.3)

    def test_a_coordinate_past_the_window_is_answered(self, _one_box):
        import klayout.db as db

        like = davinci.Layout(_one_box).read_layer(1, 0).to_edges()
        wide = np.array([(0, 0, 220, 0), (-600_000_000, 0, -600_000_000, 220)], np.int64)
        edges = cpproute._edge_layer(like, wide)
        before = cpproute.route_counts()
        result = edges.with_length(0.22)
        assert _counts(before) == {"cpp": 1, "fallback": 0}
        want = db.Edges([db.Edge(*row) for row in wide.tolist()]).with_length(220, False)
        assert sorted(tuple(row[1:]) for row in _rows(result)) == sorted(
            (edge.x1, edge.y1, edge.x2, edge.y2) for edge in want.each())

    def test_polygons_stay_the_bodys(self, _contacts):
        with pytest.raises(TypeError):
            davinci.Layout(_contacts).read_layer(1, 0).with_length(0.22)


class TestADescribedReservation:
    """``LayerStore.reserve(..., described)``: the flags without the build, the columns on demand."""

    def test_flags_then_columns(self):
        from davinci.store import LayerStore, ReservedLayer

        store = LayerStore()
        built = []

        def build(s, lay_id):
            built.append(lay_id)
            s.register(7, 0, "polygon", "x", "y", "sizes", "offsets", "pa", is_original=False, lay_id=lay_id)

        lay_id = store.reserve(build, (7, 0, "edge"))
        stand_in = store.base(lay_id)
        assert isinstance(stand_in, ReservedLayer) and not built
        assert (stand_in.layer, stand_in.datatype, stand_in.lay_type) == (7, 0, "edge")
        assert not stand_in.is_original and not stand_in.deep_rows and not stand_in.in_cells
        assert store.is_reserved(lay_id)
        assert stand_in.x == "x" and built == [lay_id]
        assert not store.is_reserved(lay_id) and store.base(lay_id).sizes == "sizes"

    def test_undescribed_builds_at_once(self):
        from davinci.store import LayerStore, StoredLayer

        store = LayerStore()
        lay_id = store.reserve(lambda s, i: s.register(7, 0, "polygon", 1, 2, 3, 4, 5, is_original=False, lay_id=i))
        assert isinstance(store.base(lay_id), StoredLayer)

    def test_the_last_release_drops_the_description(self):
        from davinci.store import LayerStore

        store = LayerStore()
        lay_id = store.reserve(lambda s, i: None, (7, 0, "edge"))
        store.claim(lay_id)
        store.release(lay_id)
        assert not store.is_reserved(lay_id)
        with pytest.raises(KeyError):
            store.base(lay_id)


class TestASelectionKeepsItsOwnRows:
    """A selection of a route edge layer builds nothing of its owner."""

    def test_the_owner_stays_unbuilt(self, _contacts):
        layout = davinci.Layout(_contacts)
        edges = layout.read_layer(1, 0).to_edges()
        odd = edges.without_length(0.22)
        assert odd.lay_type == "edge_ref"
        store = edges._layout.store
        owner = odd._ref_base_id
        assert store.is_reserved(owner)
        have = _rows(odd)
        assert store.is_reserved(owner), "reading the selection built its owner"
        # the two 0.23 sides; the sloped sides round to 220 and are in the window
        assert sorted((r[1], abs(r[4] - r[2])) for r in have) == [(4000, 230), (4220, 230)]
        # the owner's own read builds it, and the gather through it is the same answer
        everything = _rows(edges)
        assert not store.is_reserved(owner)
        assert [everything[r[0]] for r in have] == have

    def test_a_report_write_leaves_the_owner_unbuilt(self, _contacts, tmp_path):
        """Writing a selection asks its owner's flags, never its columns; two markers are written."""
        import importlib

        report_module = importlib.import_module("davinci.report")
        layout = davinci.Layout(_contacts)
        before = report_module.current()
        try:
            declared = report_module.report(str(tmp_path / "cpp.lyrdb"), layout)
            edges = layout.read_layer(1, 0).to_edges()
            odd = edges.without_length(0.22)
            odd.output("CO.1", "contact size")
            declared.save()
            assert edges._layout.store.is_reserved(odd._ref_base_id), "the write built the owner"
        finally:
            report_module._current_report = before  # noqa: SLF001
        text = (tmp_path / "cpp.lyrdb").read_text()
        assert len(re.findall(r"<value>[^<]*</value>", text)) == 2

    def test_the_routed_rows_of_a_routed_to_edges(self, _contacts):
        """The routed selection of a routed ``to_edges``: every side of 0.22 um."""
        edges = davinci.Layout(_contacts).read_layer(1, 0).to_edges()
        got = sorted(r[1:] for r in _rows(edges.with_length(0.22)))
        assert len(got) == 6 * 4 + 2 + 4

    def test_the_owner_dies_with_its_last_name(self, _contacts):
        """A reserved owner's builder -- the edge cache -- goes when no layer names it."""
        import gc

        layout = davinci.Layout(_contacts)
        edges = layout.read_layer(1, 0).to_edges()
        store = edges._layout.store
        odd = edges.with_length(0.22)
        owner = odd._ref_base_id
        assert owner == edges._lay_id and store.claims(owner) >= 2
        del edges
        gc.collect()
        assert store.is_reserved(owner)
        del odd
        gc.collect()
        assert not store.is_reserved(owner) and store.claims(owner) == 0
