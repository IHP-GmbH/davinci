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
"""``edges & edges`` and ``edges - edges`` on the C++ route.

The route answers both one line at a time (``bridge/edge_boolean.cpp``):
each operand is its own signed cover of every line, so an edge and its
reverse in ONE operand cancel, while between the operands direction is
not compared; the answer runs the first operand's way, abutting kept
stretches joined. The oracle is KLayout 0.30.9, as sorted rows (the
route's row order is its own):

* its ``Edges`` booleans on hand-built collections -- an edge and its
  reverse in one operand and across the two, partial and exact overlaps,
  touching ends, sloped and vertical lines -- and on random collections
  on shared lines;
* its answer to the deck's chain ``(a - b).to_edges() & c.to_edges()``
  over random overlapping polygons.
"""

import random

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the booleans run on the CPU.
pytestmark = pytest.mark.host

#: (id, first rows, second rows), product direction.
_CASES = [
    ("exact", [(0, 0, 100, 0)], [(0, 0, 100, 0)]),
    ("reversed-across", [(0, 0, 100, 0)], [(150, 0, 50, 0)]),
    ("partial", [(0, 0, 100, 0)], [(50, 0, 150, 0)]),
    ("inside", [(0, 0, 100, 0)], [(20, 0, 30, 0), (60, 0, 80, 0)]),
    ("abutting-second", [(0, 0, 100, 0)], [(0, 0, 50, 0), (50, 0, 100, 0)]),
    ("abutting-first", [(0, 0, 50, 0), (50, 0, 100, 0)], [(10, 0, 90, 0)]),
    ("cancelled-in-first", [(0, 0, 100, 0), (100, 0, 0, 0)], [(0, 0, 100, 0)]),
    ("cancelled-in-second", [(0, 0, 100, 0)], [(0, 0, 100, 0), (100, 0, 0, 0)]),
    ("partly-cancelled", [(0, 0, 100, 0), (70, 0, 30, 0)], [(0, 0, 100, 0)]),
    ("twice-in-first", [(0, 0, 100, 0), (0, 0, 100, 0)], [(40, 0, 60, 0)]),
    ("touching-ends", [(0, 0, 100, 0)], [(100, 0, 200, 0), (-50, 0, 0, 0)]),
    ("parallel-apart", [(0, 0, 100, 0)], [(0, 1, 100, 1)]),
    ("crossing", [(0, 0, 100, 0)], [(50, -50, 50, 50)]),
    ("vertical", [(0, 0, 0, 100), (0, 150, 0, 120)], [(0, 130, 0, 40)]),
    ("sloped", [(0, 0, 60, 30), (100, 50, 40, 20)], [(20, 10, 80, 40), (200, 100, 120, 60)]),
    ("empty-second", [(0, 0, 100, 0), (0, 0, 50, 0)], []),
    ("empty-first", [], [(0, 0, 100, 0)]),
]

_LINES = [((1, 0), (0, y)) for y in (0, 10, 25)] + [((0, 1), (x, 0)) for x in (0, 15)] + \
         [((1, 1), (0, 0)), ((1, -1), (0, 200)), ((2, 1), (0, 5))]


def _random_rows(rnd, n):
    """``n`` random edges on :data:`_LINES`, either way, never of zero length."""
    rows = []
    for _ in range(n):  # loop-ok: fixture
        (ux, uy), (bx, by) = rnd.choice(_LINES)
        t0 = rnd.randint(-5, 120)
        t1 = t0 + rnd.randint(1, 60)
        if rnd.random() < 0.5:
            t0, t1 = t1, t0
        rows.append((bx + ux * t0, by + uy * t0, bx + ux * t1, by + uy * t1))
    return rows


def _random_case(seed):
    """``(id, first, second)``: 60 random edges per operand."""
    rnd = random.Random(seed)
    first = _random_rows(rnd, 60)
    return f"random{seed}", first, _random_rows(rnd, 60)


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

    path = str(tmp_path_factory.mktemp("edgebool") / "one.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (9, 0), (9, 9), (0, 9)]))))


def _rows(layer):
    """An edge layer's edges as sorted ``(x1, y1, x2, y2)`` rows."""
    ea = layer.edge_array
    cols = [c.tolist() for c in (ea.x1, ea.y1, ea.x2, ea.y2)]  # loop-ok: four
    return sorted(zip(*cols))


def _ours(path, first, second):
    """``first & second`` and ``first - second``, and the fallbacks the route took."""
    like = davinci.Layout(path).read_layer(1, 0).to_edges()
    a = cpproute._edge_layer(like, np.array(first, np.int64).reshape(-1, 4))
    b = cpproute._edge_layer(like, np.array(second, np.int64).reshape(-1, 4))
    before = sum(cpproute.route_counts()["fallback"].values())
    got = {"and": _rows(a & b), "not": _rows(a - b)}
    return got, sum(cpproute.route_counts()["fallback"].values()) - before


def _klayouts(first, second):
    """KLayout 0.30.9's answers."""
    import klayout.db as kdb

    ea, eb = kdb.Edges(), kdb.Edges()
    for r in first:  # loop-ok: fixture
        ea.insert(kdb.Edge(*r))
    for r in second:  # loop-ok: fixture
        eb.insert(kdb.Edge(*r))
    rows = lambda es: sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in es.each())  # noqa: E731
    return {"and": rows(ea & eb), "not": rows(ea - eb)}


class TestTheReferencesBooleans:
    """Hand-built and random collections: KLayout's rows."""

    @pytest.mark.parametrize("case", [c[0] for c in _CASES + _FIELDS])
    def test_klayouts_rows(self, _one_box, case):
        _name, first, second = next(c for c in _CASES + _FIELDS if c[0] == case)
        have, fell = _ours(_one_box, first, second)
        assert fell == 0
        assert have == _klayouts(first, second)

    def test_the_random_cases_keep_and_drop(self, _one_box):
        """The fixture is not vacuous: both booleans keep pieces on every random case."""
        for _name, first, second in _FIELDS:  # loop-ok: three
            have, _ = _ours(_one_box, first, second)
            assert len(have["and"]) > 5 and len(have["not"]) > 5


class TestKnownDifferences:
    """Where the route differs from the reference, pinned so a change shows."""

    def test_near_collinear_edges_are_different_lines(self, _one_box):
        """KNOWN DIFFERENCE of the route: it is exact.

        (0,0)-(1000,1) and (0,0)-(999,1) start at one point with directions
        one unit apart at their far ends. The reference treats edges within
        rounding of one line as collinear: ``&`` keeps (0,0)-(999,1) and
        ``-`` the remainder (999,1)-(1000,1). Exactly they share only their
        start point, so ``&`` is empty and ``-`` keeps the whole first edge.
        """
        first, second = [(0, 0, 1000, 1)], [(0, 0, 999, 1)]
        assert _klayouts(first, second) == {"and": [(0, 0, 999, 1)], "not": [(999, 1, 1000, 1)]}
        exact = {"and": [], "not": [(0, 0, 1000, 1)]}
        assert _ours(_one_box, first, second) == (exact, 0)


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _write_field(path, seed):
    """Random overlapping boxes and 45-degree diamonds on layers 1, 2 and 3."""
    import _gdsgen as g
    import _layoutgen

    rnd = random.Random(seed)
    body = b""
    for layer in (1, 2, 3):  # loop-ok: fixture
        for _ in range(80):  # loop-ok: fixture
            x, y = 10 * rnd.randint(0, 200), 10 * rnd.randint(0, 200)
            if rnd.random() < 0.2:
                r = 10 * rnd.randint(2, 10)
                ring = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
            else:
                ring = _rect(x, y, x + 10 * rnd.randint(1, 30), y + 10 * rnd.randint(1, 30))
            body += g.boundary(layer, 0, ring)
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _chain(path):
    """The deck's DF.2a chain, ``(a - b).to_edges() & c.to_edges()``, and ``-`` alike."""
    layout = davinci.Layout(path)
    a, b, c = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three
    pieces, gate = (a - b).to_edges(), (c & a).to_edges()
    return {"and": _rows(pieces & gate), "not": _rows(pieces - gate)}


def _klayout_chain(path):
    """KLayout 0.30.9's answer to :func:`_chain`."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    a, b, c = (kdb.Region(top.begin_shapes_rec(ly.layer(n, 0))) for n in (1, 2, 3))  # loop-ok: three
    pieces, gate = (a - b).edges(), (c & a).edges()
    rows = lambda es: sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in es.each())  # noqa: E731
    return {"and": rows(pieces & gate), "not": rows(pieces - gate)}


class TestSelectionsAreOperands:
    """A selection's answer -- a reference into an edge owner -- takes the route like an owner."""

    @pytest.mark.parametrize("seed", [1])
    def test_a_length_selection_on_either_side(self, tmp_path, seed):
        path = _write_field(str(tmp_path / f"sel{seed}.gds"), seed)
        layout = davinci.Layout(path)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        short, other = a.to_edges().with_length(None, 0.2), (a & b).to_edges().with_length(0.05, None)
        before = cpproute.route_counts()["fallback"]
        got = {"and": _rows(short & other), "not": _rows(short - other)}
        after = cpproute.route_counts()["fallback"]
        assert short.lay_type.endswith("_ref")
        assert all(after.get(k, 0) == before.get(k, 0)  # loop-ok: four
                   for k in ("__and__", "__sub__", "not_", "and_"))
        assert got["and"] and got["not"]


class TestTheDeckChain:
    """``(a - b).to_edges() & c.to_edges()`` over random overlapping polygons."""

    @pytest.mark.parametrize("seed", [1, 2])
    def test_the_chain_is_klayouts(self, tmp_path, seed):
        path = _write_field(str(tmp_path / f"field{seed}.gds"), seed)
        before = sum(cpproute.route_counts()["fallback"].values())
        have = _chain(path)
        assert sum(cpproute.route_counts()["fallback"].values()) == before
        assert have == _klayout_chain(path)
        assert len(have["and"]) > 20 and len(have["not"]) > 20
