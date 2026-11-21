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
"""The edge selectors read their receiver MERGED -- KLayout 0.30.9 twins.

``with_length``, ``without_length``, ``interacting`` and ``not_interacting`` on an
edge layer answer over the receiver's MERGED edges, as the reference does: a line's
edges are read as its signed cover, so abutting or overlapping pieces of one
direction are one edge, a repeated edge is one edge, an edge and its reverse cancel
where they overlap, and two edges of opposite directions that only meet end to end
stay two. The answer is the merged edges that pass.

THE ORACLE is ``data/edge_receiver_merged/klayout_0_30_9.json``: KLayout 0.30.9's
own ``Edges`` / ``Region`` (its Python module) over the cases stored beside the
answers --

* ``edges``: hand-built receivers -- split (horizontal, vertical, sloped), repeated,
  overlapping, reversed (cancelling), anti-parallel partly cancelling, anti-parallel
  meeting end to end, a chain of three with a lone edge, and a mixed collection --
  each through five length windows, the edge and region meets and a counted meet
  (``Edges#with_length`` / ``#interacting`` / ``#not_interacting``);
* ``edges_raw``: the same receivers with merged semantics off (``raw``), where the
  rows are read as they stand;
* ``chains``: ``a.to_edges().<selector>`` over polygons whose edges a merge changes
  -- a diamond whose corner touches a box's top edge (``to_edges`` splits that edge
  there, as KLayout's ``Region#edges`` does), a triangle whose hypotenuse another
  triangle's corner touches (sloped), two boxes kissing at a corner, a collinear
  vertex, two abutting boxes -- against ``b.to_edges()`` and ``b``.

Rows marked ``informational`` (``inside``, ``outside``, ``with_angle``, the raw
``to_edges``) are recorded for the record and not asserted here.

Every record's answer is compared as a sorted edge list.
"""

import json
import os

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

_DATA = os.path.join(os.path.dirname(__file__), "data", "edge_receiver_merged",
                     "klayout_0_30_9.json")
with open(_DATA, encoding="utf-8") as _fh:
    ORACLE = json.load(_fh)

_EDGE_CASES = {case["id"]: case for case in ORACLE["edge_cases"]}
_CHAIN_CASES = {case["id"]: case for case in ORACLE["chain_cases"]}
_RECORDS = [r for r in ORACLE["answers"] if not r["informational"]]
_ROUTES = ("cpp",)

#: a box far from every case: the edge cases' layer 1/0 needs a shape to read
_DUMMY = [[[-9000, -9000], [-9000, -8900], [-8900, -8900], [-8900, -9000]]]


def _record_id(record):
    """``case/form/method(args)[argument]`` for a parametrized id."""
    args = ",".join("None" if a is None else str(a) for a in record["args"])
    tail = "" if record["argument"] is None else f"[{record['argument']}]"
    return f"{record['case']}/{record['form']}/{record['method']}({args}){tail}"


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
    """One GDS per case (layer 1/0 the ``a`` polygons, 2/0 the argument region).

    Returns
    -------
    dict
        Case id -> GDS path.
    """
    import _gdsgen as g
    import _layoutgen

    folder = tmp_path_factory.mktemp("edge_receiver_merged")
    paths = {}
    for cid, case in list(_EDGE_CASES.items()) + list(_CHAIN_CASES.items()):  # loop-ok: fixture
        a_polys = case.get("a", _DUMMY)
        b_polys = case.get("b", case.get("region"))
        body = b"".join(g.boundary(1, 0, [tuple(p) for p in poly]) for poly in a_polys)  # loop-ok: fixture
        body += b"".join(g.boundary(2, 0, [tuple(p) for p in poly]) for poly in b_polys)  # loop-ok: fixture
        paths[cid] = _layoutgen.write(str(folder / f"{cid}.gds"), g.library(g.structure("TOP", body)))
    return paths


def _rows(layer):
    """An edge layer's edges as sorted ``[x1, y1, x2, y2]`` lists."""
    ea = layer.edge_array
    cols = [np.asarray(c).tolist()
            for c in (ea.x1, ea.y1, ea.x2, ea.y2)]  # loop-ok: four
    return sorted([list(r) for r in zip(*cols)])


def _receiver_and_arguments(record, path):
    """The record's receiver and its named arguments, read from the case's GDS."""
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    if record["form"] == "chains":
        return a.to_edges(), {"b_edges": b.to_edges(), "b": b}
    case = _EDGE_CASES[record["case"]]
    like = a.to_edges()
    receiver = cpproute._edge_layer(like, np.array(case["receiver"], np.int64).reshape(-1, 4))
    if record["form"] == "edges_raw":
        receiver = receiver.raw()
    argument = cpproute._edge_layer(like, np.array(case["argument"], np.int64).reshape(-1, 4))
    return receiver, {"edges": argument, "region": b}


def _call(record, path):
    """Replay one record."""
    receiver, named = _receiver_and_arguments(record, path)
    args = list(record["args"])
    if record["argument"] is not None:
        args.insert(0, named[record["argument"]])
    return getattr(receiver, record["method"])(*args)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("record", _RECORDS, ids=_record_id)
def test_matches_the_reference(layouts, record, route):
    assert _rows(_call(record, layouts[record["case"]])) == record["edges"]


class TestTheOracle:
    """What the stored answers are, so a regenerated file cannot drift silently."""

    def test_it_is_klayout_0_30_9(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 0.001

    def test_every_form_is_present(self):
        forms = {(r["form"], r["method"]) for r in _RECORDS}
        for method in ("with_length", "without_length", "interacting", "not_interacting"):  # loop-ok: four
            assert ("edges", method) in forms
            assert ("chains", method) in forms
        assert ("edges_raw", "with_length") in forms

    def test_the_merge_changes_the_answer(self):
        # THE TWINS BITE: on the split receiver the merged and the raw readings of the
        # same window differ, so a selector that read the rows as given fails here.
        by = {(r["case"], r["form"], r["method"], json.dumps(r["args"])): r["edges"]
              for r in ORACLE["answers"]}
        window = json.dumps([None, 0.6])
        assert by[("split_h", "edges", "with_length", window)] == []
        assert by[("split_h", "edges_raw", "with_length", window)] == [[0, 0, 500, 0], [500, 0, 1000, 0]]


class TestTheReadingItself:
    """The merged reading on the route, beyond the oracle's rows."""

    @pytest.mark.parametrize("route", _ROUTES)
    def test_a_merged_receiver_is_not_merged_again(self, layouts, route):
        from davinci.layer import edges_known_merged

        record = {"case": "chain3_and_lone", "form": "edges"}
        receiver, _ = _receiver_and_arguments(record, layouts["chain3_and_lone"])
        merged = receiver.merged()
        assert edges_known_merged(merged)
        picked = merged.with_length(0.6, None)
        assert _rows(picked) == [[0, 0, 1000, 0]]
        # a selection of merged edges is merged edges: read as it stands
        assert edges_known_merged(picked)
        assert picked._edges_read_merged() is picked

    @pytest.mark.parametrize("route", _ROUTES)
    def test_the_answer_names_the_merged_edges_not_the_receiver(self, layouts, route):
        record = {"case": "split_h", "form": "edges"}
        receiver, _ = _receiver_and_arguments(record, layouts["split_h"])
        got = receiver.with_length(1.0)
        assert _rows(got) == [[0, 0, 1000, 0]]
        assert _rows(receiver) == [[0, 0, 500, 0], [500, 0, 1000, 0]]

    @pytest.mark.parametrize("route", _ROUTES)
    def test_raw_reads_the_rows_as_they_stand(self, layouts, route):
        record = {"case": "split_h", "form": "edges_raw"}
        receiver, named = _receiver_and_arguments(record, layouts["split_h"])
        assert _rows(receiver.with_length(None, 0.6)) == [[0, 0, 500, 0], [500, 0, 1000, 0]]
        assert _rows(receiver.interacting(named["edges"])) == [[0, 0, 500, 0]]


# ------------------------------------------------- zero-length edges (points)
#
# THE MERGED READING KEEPS A LONE POINT. A zero-length edge lies on no line; the reference
# drops it where a merged edge holds its point -- inside or at an end -- and keeps it
# otherwise. ``data/edge_receiver_merged/klayout_0_30_9_points.json`` holds KLayout 0.30.9's
# answers: receivers with a lone point through the length windows and the edge meet
# (``cases``), receivers whose point a merged edge holds (``held``: every selector answers
# as for the receiver without it), and ``start_segments(0, 0)`` / ``centers(0, 0)`` of a
# merged layer through ``with_length(None, 0.6)`` (``after_merge``).

_POINTS_DATA = os.path.join(os.path.dirname(__file__), "data", "edge_receiver_merged",
                            "klayout_0_30_9_points.json")
with open(_POINTS_DATA, encoding="utf-8") as _fh:
    POINTS = json.load(_fh)

_POINT_RECORDS = [(case, answer) for case in POINTS["cases"] for answer in case["answers"]]


def _dbu_to_um(args):
    """The record's lengths, stored in dbu, as the microns the commands take."""
    return [None if a is None else a / 1000.0 for a in args]


def _edges(path, rows):
    """An edge layer over ``rows``, beside the case layout's own edges."""
    like = davinci.Layout(path).read_layer(1, 0).to_edges()
    return cpproute._edge_layer(like, np.array(rows, np.int64).reshape(-1, 4))


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("case,answer", _POINT_RECORDS,
                         ids=[f"{c['id']}/{a['method']}({a['args']})" for c, a in _POINT_RECORDS])
def test_a_lone_point_is_read_as_the_reference_reads_it(layouts, case, answer, route):
    path = layouts["split_h"]
    receiver = _edges(path, case["receiver"])
    method = getattr(receiver, answer["method"])
    if answer["argument"] == "edges":
        got = method(_edges(path, case["argument"]), *answer["args"])
    else:
        got = method(*_dbu_to_um(answer["args"]))
    assert _rows(got) == answer["edges"]


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("case", POINTS["held"], ids=[c["id"] for c in POINTS["held"]])
def test_a_point_a_merged_edge_holds_is_dropped(layouts, case, route):
    path = layouts["split_h"]
    rows = case["receiver"]
    without = [r for r in rows if not (r[0] == r[2] and r[1] == r[3])]
    assert len(without) == len(rows) - 1
    assert _rows(_edges(path, rows).merged()) == _rows(_edges(path, without).merged())
    assert _rows(_edges(path, rows).with_length(None, 0.4)) == _rows(_edges(path, without).with_length(None, 0.4))


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("make", ["start_segments", "centers"])
def test_points_made_by_the_engine_survive_the_merged_reading(layouts, make, route):
    path = layouts["split_h"]
    merged = _edges(path, POINTS["after_merge"]["rows"]).merged()
    points = getattr(merged, make)(0, 0)
    want = POINTS["after_merge"][f"{make}_0_with_length_none_600"]
    assert _rows(points.with_length(None, 0.6)) == want
    # PINNED, derived from the measured rule (lone points kept, each once): nothing has a
    # positive length, an edge through a point meets it, a point far away meets nothing
    assert _rows(points.without_length(None, 0.6)) == []
    through = _edges(path, [[want[0][0], want[0][1] - 10, want[0][0], want[0][1] + 10]])
    assert _rows(points.interacting(through)) == [want[0]]
    assert _rows(points.not_interacting(through)) == want[1:]
    twice = _edges(path, want + want)
    assert _rows(twice.with_length(None, 0.6)) == want
