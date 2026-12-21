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
"""Edges ``inside`` / ``outside`` / ``not_inside`` / ``not_outside`` an EDGE argument --
KLayout 0.30.9 twins.

What the reference answers, measured with its own ``Edges``:

* BOTH SIDES ARE READ MERGED: a receiver split in two is one edge, an edge and its
  reverse cancel -- in the receiver AND in the argument (an argument edge with its
  reverse covers nothing and crosses nothing).
* ``inside`` is LYING ON ONE MERGED ARGUMENT EDGE: two abutting argument edges of one
  direction cover what spans both (the merge joins them), two of opposite directions
  do not, a reversed argument edge covers, a gap or a partial overlap does not.
* ``not_outside`` is SHARING A POSITIVE LENGTH with an argument edge, or being CROSSED
  by one at a point the grid can hold; a touch -- an end on the other edge, ends
  meeting, a T, a zero-length argument edge, a parallel edge one unit away -- is
  ``outside``. Two collinear argument edges meeting on the receiver are one crossing
  edge once merged; a bent pair meeting there is two touches.
* AN OFF-GRID CROSSING IS NOT COUNTED BY THE REFERENCE when the crossing point,
  rounded to the grid, lies more than half a unit from either edge (``cross_*``
  cases). Only two sloped edges can cross that way; this engine counts the exact
  crossing, which is the one known difference below.
* A ZERO-LENGTH RECEIVER (a lone point the merge keeps) is ``inside`` when it lies on
  a merged argument edge -- its interior, an end, a joint, or an equal point -- and is
  then ``outside`` too, having no length to share (``pt_*`` cases).
* Against a POLYGON argument a lone point is ``inside`` only when it is strictly in the
  interior; on the outline (a side, a vertex, a hole's side) it is ``outside`` and not
  ``inside``, unlike a positive-length edge on the outline, which is both (``rpt_*``).
* ``not_inside`` / ``not_outside`` are the complements; ``inside`` and ``outside`` are
  not (a crossed or partly covered edge is in neither).

THE ORACLE is ``data/edge_cover/klayout_0_30_9.json``: the cases and KLayout's answers
-- ``edges`` (hand-built receivers and arguments), ``edges_raw`` (the receiver's
merged semantics off), ``chains``: ``a.to_edges().<form>(b.to_edges())`` and the
GF180 contact deck's CO.6b argument, ``a.enclosed(b, 0.04, projection)``'s first edges
joined to its second edges, on contact-like boxes under metal-like boxes, and
``region``: hand-built receivers against the ``b`` polygons.

Every record's answer is compared as a sorted edge list.
"""

import json
import os

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

_DATA = os.path.join(os.path.dirname(__file__), "data", "edge_cover", "klayout_0_30_9.json")
with open(_DATA, encoding="utf-8") as _fh:
    ORACLE = json.load(_fh)

_EDGE_CASES = {case["id"]: case for case in ORACLE["edge_cases"]}
_CHAIN_CASES = {case["id"]: case for case in ORACLE["chain_cases"]}
_REGION_CASES = {case["id"]: case for case in ORACLE["region_cases"]}
_FORMS = ("inside", "outside", "not_inside", "not_outside")
_RECORDS = [r for r in ORACLE["answers"] if r["method"] in _FORMS]
_ROUTES = ("cpp",)

#: a box far from every case: the edge cases' layer 1/0 needs a shape to read
_DUMMY = [[[-9000, -9000], [-9000, -8900], [-8900, -8900], [-8900, -9000]]]


def _record_id(record):
    """``case/form/method[argument]`` for a parametrized id."""
    tail = f"[{record['argument']}]" if record.get("argument") else ""
    return f"{record['case']}/{record['form']}/{record['method']}{tail}"


@pytest.fixture(autouse=True)
def _cpu_and_session_route():
    """Every test on the CPU; the session's device afterwards.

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
def layouts(tmp_path_factory):
    """One GDS per case (layer 1/0 the ``a`` polygons, 2/0 the ``b`` polygons).

    Returns
    -------
    dict
        Case id -> GDS path.
    """
    import _gdsgen as g
    import _layoutgen

    folder = tmp_path_factory.mktemp("edge_cover")
    paths = {}
    cases = list(_EDGE_CASES.items()) + list(_CHAIN_CASES.items()) + list(_REGION_CASES.items())
    for cid, case in cases:  # loop-ok: fixture
        body = b"".join(g.boundary(1, 0, [tuple(p) for p in poly]) for poly in case.get("a", _DUMMY))  # loop-ok: fixture
        body += b"".join(g.boundary(2, 0, [tuple(p) for p in poly]) for poly in case.get("b", _DUMMY))  # loop-ok: fixture
        paths[cid] = _layoutgen.write(str(folder / f"{cid}.gds"), g.library(g.structure("TOP", body)))
    return paths


def _rows(layer):
    """An edge layer's edges as sorted ``[x1, y1, x2, y2]`` lists."""
    ea = layer.edge_array
    cols = [np.asarray(c).tolist()
            for c in (ea.x1, ea.y1, ea.x2, ea.y2)]  # loop-ok: four
    return sorted([list(r) for r in zip(*cols)])


def _co6b_argument(a, b):
    """CO.6b's argument as the GF180 contact deck writes it."""
    pairs = a.enclosed(b, 0.04, metric=davinci.projection)
    return pairs.first_edges().join(pairs.second_edges())


def _receiver_and_argument(record, path):
    """The record's receiver and argument, read from the case's GDS."""
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    if record["form"] == "chains":
        argument = b.to_edges() if record["argument"] == "b_edges" else _co6b_argument(a, b)
        return a.to_edges(), argument
    like = a.to_edges()
    if record["form"] == "region":
        rows = _REGION_CASES[record["case"]]["receiver"]
        return cpproute._edge_layer(like, np.array(rows, np.int64).reshape(-1, 4)), b
    case = _EDGE_CASES[record["case"]]
    receiver = cpproute._edge_layer(like, np.array(case["receiver"], np.int64).reshape(-1, 4))
    if record["form"] == "edges_raw":
        receiver = receiver.raw()
    argument = cpproute._edge_layer(like, np.array(case["argument"], np.int64).reshape(-1, 4))
    return receiver, argument


#: KNOWN DIFFERENCE, raw mode only: with merged semantics off the reference still reports a
#: receiver edge given twice ONCE when it is selected; ``raw()`` here answers the rows as given,
#: both copies. Decks read edges merged, where a repeated edge is one edge on both sides.
_RAW_REPEATS = {("receiver_repeated", "edges_raw", "inside"), ("receiver_repeated", "edges_raw", "not_outside")}


#: KNOWN DIFFERENCE, sloped edges only: the reference does not count a proper crossing whose
#: crossing point is OFF the grid when that point, rounded to the grid, is more than about half
#: a unit from either edge -- two 45-degree edges crossing at (1.5, 1.5), or two sloped edges
#: crossing at a rational point (the ``cross_fz222`` pair). This engine counts the exact
#: crossing, so it answers ``not_outside`` where the reference answers ``outside``. A crossing
#: where one edge is horizontal or vertical, or whose rounded point stays within half a unit of
#: both edges, matches (the other ``cross_*`` cases). Manhattan decks cannot reach the difference.
_OFF_GRID_CROSSINGS = {"cross_diag_half_grid", "cross_fz222", "cross_fz222_swapped"}


def _params():
    """The records as parameters, the two known differences marked as such."""
    out = []
    for record in _RECORDS:  # loop-ok: parametrisation
        marks = ()
        if (record["case"], record["form"], record["method"]) in _RAW_REPEATS:
            marks = pytest.mark.xfail(strict=True, reason="KI-U-03 (docs/KNOWN_DIFFERENCES.md): raw(): the reference reports a repeated edge once")
        if record["case"] in _OFF_GRID_CROSSINGS and record["method"] in ("outside", "not_outside"):
            marks = pytest.mark.xfail(strict=True, reason="KI-U-02 (docs/KNOWN_DIFFERENCES.md): the reference drops an off-grid crossing")
        out.append(pytest.param(record, id=_record_id(record), marks=marks))
    return out


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("record", _params())
def test_matches_the_reference(layouts, record, route):
    receiver, argument = _receiver_and_argument(record, layouts[record["case"]])
    assert _rows(getattr(receiver, record["method"])(argument)) == record["edges"]


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("cid", sorted(_CHAIN_CASES))
def test_the_co6b_argument_is_the_reference_s(layouts, cid, route):
    # the chain twins above read our own enclosed pairs: they are KLayout's pairs
    layout = davinci.Layout(layouts[cid])
    expected = next(r["edges"] for r in ORACLE["answers"]
                    if r["case"] == cid and r["method"] == "co6b_argument")
    got = _rows(_co6b_argument(layout.read_layer(1, 0), layout.read_layer(2, 0)))
    # as sets: a pair whose two edges coincide gives one row twice, which only the
    # multiplicity of a join tells apart, and the selectors read it merged anyway
    assert set(map(tuple, got)) == set(map(tuple, expected))


class TestTheOracle:
    """What the stored answers are, so a regenerated file cannot drift silently."""

    def test_it_is_klayout_0_30_9(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 0.001

    def test_every_form_is_present(self):
        forms = {(r["form"], r["method"]) for r in _RECORDS}
        for method in _FORMS:  # loop-ok: four
            for form in ("edges", "edges_raw", "chains"):  # loop-ok: three
                assert (form, method) in forms

    def test_the_twins_bite(self):
        # THE CASES THAT DECIDE THE READING: the old union-of-the-rows cover called
        # these inside; the reference does not (the argument is merged, and a cover is
        # one merged edge)
        by = {(r["case"], r["form"], r["method"]): r["edges"] for r in ORACLE["answers"]}
        for cid in ("abut_cover_reversed_piece", "arg_cancel_pair", "arg_partial_cancel",
                    "arg_reverse_hole"):  # loop-ok: four
            assert by[(cid, "edges", "inside")] == []
        assert by[("abut_cover", "edges", "inside")] == [[0, 0, 1000, 0]]
        assert by[("cross_x", "edges", "not_outside")] == [[0, 0, 1000, 0]]
        assert by[("arg_chain_bent_through", "edges", "outside")] == [[0, 0, 1000, 0]]
        assert by[("receiver_split_covered", "edges", "inside")] == [[0, 0, 1000, 0]]
        # a lone point on an edge is inside AND outside; on a polygon's outline, outside only
        assert by[("pt_on_arg_end", "edges", "inside")] == by[("pt_on_arg_end", "edges", "outside")]
        assert by[("rpt_on_side", "region", "inside")] == []
        assert by[("rpt_inside", "region", "inside")] == [[300, 50, 300, 50]]
        # the crossing at (1.5, 1.5) does not count; the one at (2, 2) does
        assert by[("cross_diag_half_grid", "edges", "not_outside")] == []
        assert by[("cross_diag_on_grid", "edges", "not_outside")] == [[0, 0, 4, 4]]


class TestTheRoute:
    """The C++ route answers these forms itself."""

    @pytest.mark.parametrize("method", _FORMS)
    def test_an_edge_argument_does_not_fall_back(self, layouts, method):
        record = {"case": "mixed", "form": "edges"}
        receiver, argument = _receiver_and_argument(record, layouts["mixed"])
        before = cpproute.route_counts()["fallback"].get(method, 0)
        getattr(receiver, method)(argument)
        assert cpproute.route_counts()["fallback"].get(method, 0) == before

    def test_an_edge_meet_with_a_polygon_argument_does_not_fall_back(self, layouts):
        # CO.6b's main_contact_edges.interacting(<the corner polygons>)
        layout = davinci.Layout(layouts["two_contacts"])
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        edges = a.to_edges()
        corner = _co6b_argument(a, b).extended_in(0.002)
        before = dict(cpproute.route_counts()["fallback"])
        answer = (_rows(edges.interacting(corner)), _rows(edges.not_interacting(corner)),
                  _rows(edges.interacting(b)), _rows(edges.not_interacting(b)))
        after = cpproute.route_counts()["fallback"]
        assert after.get("interacting", 0) == before.get("interacting", 0)
        assert after.get("not_interacting", 0) == before.get("not_interacting", 0)
        # the corner polygons touch some contact edges; the contacts' own region holds them all
        assert answer[0] and answer[2] and not answer[3]
