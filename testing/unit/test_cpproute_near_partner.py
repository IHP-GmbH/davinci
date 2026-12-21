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
"""``A - B`` and ``A & B`` with a small A merge only the rows of a large B that A reaches.

A pin layer less its drawing layer (``metal1_pin - metal1_drw``) is a few
thousand pins against millions of metal polygons; merging the whole metal
layer for it cost greyhound_09 (deep) 312 s. A row of B whose box meets no
polygon box of A shares no point with A, so on the C++ route only the
reached rows of B are merged (``Region.split_spans_by_reach`` with
``op="near"``) and the boolean runs against that part.

Held here, against KLayout 0.30.9 and against the whole-merge answer: the
same point set for ``-`` and ``&`` -- pins inside one row, across two rows
that merge, on a row's edge only, at a corner only, over a hole, sloped, and
far from everything -- with B placed upright, mirrored and turned; the
part of B merged is exactly the rows A's boxes meet; B keeps no region; the
path declines for a large A, a small B and a B that holds its region, and
an empty A answers without reading B.

KLayout's pairs are the oracle, plus the pairs the owner's ruling adds
(decision 293, 06 Dec 2026: shielding amendment A2, and the twin-edge rule
of 07 Dec): a shape's own boundary drawn on the other layer is neither a
partner nor a shield. The pin on the turned copy lies on a metal bar whose
top and bottom edges are the pin's own, and KLayout hides the pin's corner
pair with a metal box standing on that bar through the bar's top edge;
Davinci reports it (``_RULING_ADDS``, each pair asserted by its geometry).
"""

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _cpphier, _cppcmds, _kernel
from davinci.settings import settings

KEY = 8 << 16

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _b_rows(seed, sloped=True):
    """The large layer's rows: a mesh of bars, boxes, a framed hole and (``sloped``) sloped bars.

    A cell holding a sloped edge is merged in its own frame before it is
    placed, so its rows reach the route as merged polygons; without them
    every row stays a row of its own.
    """
    rnd = np.random.default_rng(seed)
    rings = []
    for k in range(8):  # loop-ok: fixture
        rings.append(_rect(0, k * 1000, 8000, k * 1000 + 200))
        rings.append(_rect(k * 1000, 0, k * 1000 + 200, 8000))
    for _ in range(150):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(0, 7600, 2))
        if rnd.random() < 0.7 or not sloped:
            rings.append(_rect(x, y, x + int(rnd.integers(30, 300)), y + int(rnd.integers(30, 300))))
        else:
            rings.append([(x, y), (x + 120, y), (x + 520, y + 290), (x + 400, y + 290)])
    # a frame round a hole the pins below sit in
    rings.append([(9000, 0), (11000, 0), (11000, 2000), (9000, 2000), (9000, 0),
                  (9500, 500), (9500, 1500), (10500, 1500), (10500, 500), (9500, 500)])
    return rings


#: The small layer, in the top cell: name -> rings.
PINS = {
    "inside_a_bar": _rect(2050, 3050, 2150, 3150),
    # enclosed by 50 dbu between two crossings, and 100 dbu beyond a bar's end
    "inside_a_bar_between_crossings": _rect(5500, 5050, 5600, 5150),
    # (no other pin's box meets that bar's: the negative control below)
    "near_a_bar_end": _rect(8100, 6300, 8200, 6400),
    "across_a_crossing": _rect(950, 950, 1250, 1250),
    "on_an_edge_only": _rect(8000, 2000, 8300, 2200),
    "at_a_corner_only": _rect(8200, 7200, 8400, 7400),
    "in_the_hole": _rect(9800, 800, 10200, 1200),
    "over_the_hole_edge": _rect(9400, 1400, 9600, 1600),
    "sloped": [(4100, 4100), (4900, 4300), (4300, 4800)],
    "far": _rect(60000, 60000, 60100, 60100),
}


def _write_layout(path, seed, sloped=True):
    """B's rows (:func:`_b_rows`) in a cell placed upright, mirrored and turned; the pins (8/2) at top.

    Returns
    -------
    tuple of kdb.Region
        A and B as KLayout reads them, flat.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, pin = layout.layer(8, 0), layout.layer(8, 2)
    top, cell = layout.create_cell("TOP"), layout.create_cell("METAL")
    for ring in _b_rows(seed, sloped):  # loop-ok: fixture
        cell.shapes(drw).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, -300)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(1, False, 30000, 0)))
    for ring in PINS.values():  # loop-ok: fixture
        top.shapes(pin).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    # a pin on the turned copy
    top.shapes(pin).insert(kdb.Box(29000, 5000, 29100, 5200))
    layout.write(str(path))
    a_kl, b_kl = kdb.Region(), kdb.Region()
    a_kl.insert(top.begin_shapes_rec(pin))  # copied now: the layout dies with this call
    b_kl.insert(top.begin_shapes_rec(drw))
    return a_kl, b_kl


def _kl_region(x, y, sizes):
    """A KLayout region over a ring stream, each ring taken raw."""
    region = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        region.insert(kdb.Polygon([kdb.Point(int(px), int(py))
                                   for px, py in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return region


def _answer_kl(layer):
    """A KLayout region over an answer's rows."""
    return _kl_region(*(np.asarray(c) for c in layer._cpp_rings()))


def _within_a_dbu(ours, theirs):
    """Whether two point sets differ by nothing wider than a dbu per edge (sloped crossings)."""
    return (ours ^ theirs).sized(-1).is_empty()


@pytest.fixture(name="routed")
def _routed(monkeypatch):
    """The C++ route, deep, the near path taken from a few rows on."""
    before = settings.mode, settings.device
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
    monkeypatch.setattr(_cppcmds, "_NEAR_SHARE", 4)
    yield monkeypatch
    settings.mode, settings.device = before


def _taken():
    """How many operands the near path has cut so far."""
    return _cpphier._ANSWERED["large operand cut to a small one's reach"]


def _edge(e):
    """A KLayout edge as (x1, y1, x2, y2)."""
    return (e.p1.x, e.p1.y, e.p2.x, e.p2.y)


def _pairs_kl(pairs):
    """KLayout edge pairs, sorted."""
    return sorted((_edge(p.first), _edge(p.second)) for p in pairs.each())  # loop-ok: test oracle


def _pairs(answer):
    """Our edge pairs, sorted."""
    first, second = _cpphier._pair_columns(answer)
    return sorted((tuple(f), tuple(s)) for f, s in zip(first.tolist(), second.tolist()))  # loop-ok: test oracle


# The pin Box(29000,5000,29100,5200) of the turned copy lies on the metal bar y in [5000,5200]
# (its top and bottom edges drawn identically on both layers), and a metal box stands on
# that bar from x = 29143 on: the pin's right edge and the box's left edge meet corner to
# corner at (29100,5200) / (29143,5200), 43 dbu apart. KLayout hides the pair through the
# bar's top edge, which meets both connectors of the marker (one of them lies on it). Under
# decision 293 (06 Dec 2026) that edge is the pin's own top edge drawn on the metal: the
# twin-edge rule (distance_checks_rows.cpp, twin_edge_owners) leaves it out of the pin's pool
# as partner and as shield -- amendment A2 alone (pair_rules.hpp, runs_behind) left KLayout's
# answer, the bar's edge being collinear with neither part of the marker -- so Davinci reports
# the pair, cut to each metric's reach past the corners: sqrt(150^2 - 43^2) = 143.7 -> 144 dbu
# under euclidean, 150 under square; projection sees no overlap and no pair. The sloped
# scene's random boxes stand elsewhere: nothing added there.
_RULING_ADDS = {
    "euclidean": [((29100, 5200, 29100, 5056), (29143, 5200, 29143, 5344))],
    "square": [((29100, 5200, 29100, 5050), (29143, 5200, 29143, 5350))],
}


def _rulings_pairs(b_kl, check, metric, sloped):
    """The pairs decision 293 adds to KLayout's answer, the twin edge that hides them in KLayout proved.

    Parameters
    ----------
    b_kl : kdb.Region
        The metal as KLayout reads it.
    check, metric : str
        The check and its metric.
    sloped : bool
        Whether the scene is the one with sloped bars.

    Returns
    -------
    list
        Pairs in ``_pairs`` form; empty unless the check is a separation on
        the rectangle-only scene under a metric that measures corner to corner.
    """
    if check != "separation" or sloped or metric not in _RULING_ADDS:
        return []
    # the merged metal's top edge piece along y = 5200 covers the pin's top edge (x from
    # 29000 to 29100) and the marker's connector up to the box at x = 29143, in the pin
    # edge's own direction (rightwards, material below)
    twins = [e for p in b_kl.merged().each() for e in p.each_edge()  # loop-ok: test oracle
             if e.p1.y == 5200 and e.p2.y == 5200 and e.p1.x <= 29000 and e.p2.x >= 29143]
    assert twins, "the bar's top edge is the pin's top edge drawn on the metal, over the marker"
    return _RULING_ADDS[metric]


class TestAPartnerCutToTheSubjectsReach:
    """``pin.enclosed(drw, d)`` / ``pin.separation(drw, d)`` with only the part of ``drw`` within reach merged."""

    @pytest.mark.parametrize("metric", ["euclidean", "square", "projection"])
    @pytest.mark.parametrize("check", ["enclosed", "separation"])
    @pytest.mark.parametrize("sloped", [True, False])
    def test_against_klayout_and_the_whole_merge(self, routed, tmp_path, check, metric, sloped):
        gds = tmp_path / "check.gds"
        a_kl, b_kl = _write_layout(gds, 3, sloped)
        d = 0.15
        kw = {"metric": getattr(davinci, metric)}
        layout = davinci.Layout(str(gds))
        pin, drw = layout.read_layer(8, 2), layout.read_layer(8, 0)
        before = _taken()
        near = getattr(pin, check)(drw, d, **kw)
        assert _taken() == before + 1
        assert drw._handle is None and drw._mhandle is None, "B keeps no region"
        kl_check = a_kl.enclosed_check if check == "enclosed" else a_kl.separation_check
        kl_metric = {"euclidean": kdb.Region.Euclidian, "square": kdb.Region.Square,
                     "projection": kdb.Region.Projection}[metric]
        want = kl_check(b_kl, 150, False, kl_metric)
        assert want.count(), "the fixture holds violations"
        assert _pairs(near) == sorted(_pairs_kl(want) + _rulings_pairs(b_kl, check, metric, sloped))
        routed.setattr(_cppcmds, "_NEAR_PARTNER", False)
        again = davinci.Layout(str(gds))
        whole = getattr(again.read_layer(8, 2), check)(again.read_layer(8, 0), d, **kw)
        assert _pairs(near) == _pairs(whole)

    def test_negative_control_a_cut_without_the_reach_loses_pairs(self, routed, tmp_path):
        # the twin sees a wrong cut: B cut to A's boxes NOT grown by the
        # check's reach misses the bar end 100 dbu beyond a pin
        from davinci.cpproute import CppLayer

        gds = tmp_path / "control.gds"
        # rectangles only, so the bar is a row of its own (not merged into
        # the mesh in its cell's frame)
        a_kl, b_kl = _write_layout(gds, 3, sloped=False)
        want = sorted(_pairs_kl(a_kl.separation_check(b_kl, 150))
                      + _rulings_pairs(b_kl, "separation", "euclidean", False))
        cut = CppLayer._cpp_reached_part
        routed.setattr(CppLayer, "_cpp_reached_part",
                       lambda self, other, reach_of: cut(self, other, self._cpp_region()))
        layout = davinci.Layout(str(gds))
        short = layout.read_layer(8, 2).separation(layout.read_layer(8, 0), 0.15)
        assert _pairs(short) != want
        routed.setattr(CppLayer, "_cpp_reached_part", cut)
        layout = davinci.Layout(str(gds))
        assert _pairs(layout.read_layer(8, 2).separation(layout.read_layer(8, 0), 0.15)) == want

    def test_a_whole_edges_check_reads_the_whole_merge(self, routed, tmp_path):
        gds = tmp_path / "whole.gds"
        _write_layout(gds, 3)
        layout = davinci.Layout(str(gds))
        pin, drw = layout.read_layer(8, 2), layout.read_layer(8, 0)
        before = _taken()
        pin.enclosed(drw, 0.15, whole_edges=True)
        assert _taken() == before


class TestTheNearPartIsTheWholeAnswer:
    """``pin - drw`` / ``pin & drw`` with only the reached part of ``drw`` merged."""

    @pytest.mark.parametrize("sloped", [True, False])
    @pytest.mark.parametrize("seed", [3, 17])
    def test_against_klayout_and_the_whole_merge(self, routed, tmp_path, seed, sloped):
        gds = tmp_path / "near.gds"
        a_kl, b_kl = _write_layout(gds, seed, sloped)
        layout = davinci.Layout(str(gds))
        pin, drw = layout.read_layer(8, 2), layout.read_layer(8, 0)
        before = _taken()
        not_near, and_near = pin - drw, pin & drw
        assert _taken() == before + 2, "both booleans took the near path"
        assert drw._handle is None and drw._mhandle is None, "B keeps no region"
        assert _within_a_dbu(_answer_kl(not_near), a_kl - b_kl)
        assert _within_a_dbu(_answer_kl(and_near), a_kl & b_kl)
        assert not (a_kl - b_kl).is_empty() and not (a_kl & b_kl).is_empty()

        # the whole merge's answers, the path switched off: the same polygons
        routed.setattr(_cppcmds, "_NEAR_PARTNER", False)
        again = davinci.Layout(str(gds))
        pin2, drw2 = again.read_layer(8, 2), again.read_layer(8, 0)
        not_whole, and_whole = pin2 - drw2, pin2 & drw2
        assert _taken() == before + 2
        assert (_answer_kl(not_near) ^ _answer_kl(not_whole)).is_empty()
        assert (_answer_kl(and_near) ^ _answer_kl(and_whole)).is_empty()
        assert not_near._cpp_region().count() == not_whole._cpp_region().count()
        assert and_near._cpp_region().count() == and_whole._cpp_region().count()

    def test_an_empty_small_layer_answers_without_reading_b(self, routed, tmp_path):
        gds = tmp_path / "empty.gds"
        _write_layout(gds, 3)
        layout = davinci.Layout(str(gds))
        nothing, drw = layout.read_layer(8, 77), layout.read_layer(8, 0)
        assert (nothing - drw).is_empty() and (nothing & drw).is_empty()
        assert drw._handle is None

    def test_declines_for_a_large_a_a_small_b_and_a_held_b(self, routed, tmp_path):
        gds = tmp_path / "decline.gds"
        _write_layout(gds, 3)
        before = _taken()
        for name, value in (("_NEAR_MOST_ROWS", 2), ("_NEAR_SHARE", 1 << 20)):  # loop-ok: two cases
            # A stores more rows than the path takes; B is not large beside A
            routed.setattr(_cppcmds, name, value)
            layout = davinci.Layout(str(gds))
            pin, drw = layout.read_layer(8, 2), layout.read_layer(8, 0)
            assert drw._handle is None
            pin - drw  # pylint: disable=pointless-statement
            assert _taken() == before, name
            routed.undo()
            routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
            routed.setattr(_cppcmds, "_NEAR_SHARE", 4)
        # B holds its region: the boolean reads it
        layout = davinci.Layout(str(gds))
        pin, drw = layout.read_layer(8, 2), layout.read_layer(8, 0)
        drw._cpp_region()
        pin - drw  # pylint: disable=pointless-statement
        assert _taken() == before


class TestTheReachedPart:
    """``split_spans_by_reach(op="near")``: the merge of exactly the rows A's boxes meet."""

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_the_reached_rows_merged_and_nothing_else(self, dtype):
        rows = _b_rows(5)
        pins = list(PINS.values())
        a = _kernel.Region.from_rings(KEY, *_stream(pins, np.int64), merge=True)
        boxes = [_box_of(r) for r in pins]

        def meets(ring):
            x0, y0, x1, y1 = _box_of(ring)
            return any(x0 <= bx1 and bx0 <= x1 and y0 <= by1 and by0 <= y1
                       for bx0, by0, bx1, by1 in boxes)

        stream = _stream([r[::-1] for r in rows], dtype)
        got = _kernel.Region.split_spans_by_reach(KEY, *stream, a, len(rows), op="near")
        reached = [r for r in rows if meets(r)]
        assert 0 < len(reached) < len(rows)
        assert (_kl_region(*got.rings()) ^ _kl_region(*_stream(reached, np.int64)).merged()).is_empty()
        assert _kernel.Region.split_spans_by_reach(KEY, *stream, a, 0, op="near") is None


def _stream(rings, dtype):
    """``(x, y, sizes)`` columns of ``rings`` at ``dtype``."""
    xs = np.array([p[0] for r in rings for p in r], dtype=dtype)
    ys = np.array([p[1] for r in rings for p in r], dtype=dtype)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _box_of(ring):
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)
