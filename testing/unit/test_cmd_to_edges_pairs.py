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
"""``to_edges()`` on an edge-pair layer: both edges of every pair.

THE REFERENCE'S ``edges`` ON AN EDGE-PAIR COLLECTION, which decomposes
the pairs into single edges, the first then the second, pair by pair.
The oracle is the two stored ones: ``data/first_edges`` and
``data/second_edges`` hold KLayout 0.30.9's first and second edge of
every pair of the same twenty records over the same rings, so their
union IS what its ``edges`` writes. Beyond matching the reference:
the row order, the provenance, a pair reference, the report, and that
the polygon form of the same name is untouched.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _cmdpairconv as pc
import _cmdpairs as cp
from davinci.report import report as declare


FIRST = pc.load("first_edges")
SECOND = pc.load("second_edges")


def _key(record):
    """What identifies a pair producer across the two oracles."""
    return (record["pair_category"], record["producer"], record["receiver"],
            str(record["args"]), str(record["kwargs"]), record["merged"])


SECOND_BY_KEY = {_key(r): r for r in SECOND["answers"]}


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request):
    """The case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


def _rows(layer):
    """An edge layer's rows in ROW ORDER, as int lists."""
    arr = layer.edge_array
    cols = [np.asarray(c, dtype=np.int64) for c in (arr.x1, arr.y1, arr.x2, arr.y2)]
    return np.stack(cols, axis=1).tolist()


@pytest.mark.parametrize("record", FIRST["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    """The union of the reference's first and second edges, per record."""
    twin = SECOND_BY_KEY[_key(record)]
    pairs = pc.produce(record, case)
    want = sorted([list(e) for e in record["klayout"]] + [list(e) for e in twin["klayout"]])
    assert pc.edges_of(pairs.to_edges()) == want


class TestTheOrder:
    """First then second, pair by pair."""

    def test_rows_interleave_first_and_second(self, case):
        for pairs in (case["a"].width(0.5), case["a"].space(0.5),
                      case["b"].enclosed(case["a"], 0.5)):
            both = _rows(pairs.to_edges())
            assert both[0::2] == _rows(pairs.first_edges())
            assert both[1::2] == _rows(pairs.second_edges())

    def test_two_rows_per_pair(self, case):
        pairs = case["a"].width(0.5)
        assert pairs.to_edges().size == 2 * pairs.size == 34

    def test_it_is_the_join_of_the_two_accessors_as_a_set(self, case):
        pairs = case["a"].separation(case["b"], 0.5)
        joined = pairs.first_edges().join(pairs.second_edges())
        assert pc.edges_of(pairs.to_edges()) == pc.edges_of(joined)


class TestTheResult:
    """What a ``to_edges`` answer on pairs is, and whose rows it counts."""

    def test_it_is_an_owning_edge_layer_over_the_pair_rows(self, case):
        pairs = case["a"].space(0.5)
        got = pairs.to_edges()
        assert got.lay_type == "edge" and not got.is_ref
        assert got.lay_id is not None and got.size == 2 * pairs.size
        assert got.edge_owner_id == pairs.lay_id
        assert np.asarray(got.edge_array.poly_id).tolist() \
            == [i // 2 for i in range(2 * pairs.size)]

    def test_a_pair_reference_answers_for_the_base_rows(self, case):
        pairs = case["a"].space(0.5)
        got = pairs.select([1, 4]).to_edges()
        assert got.size == 4
        assert got.edge_owner_id == pairs.lay_id
        assert np.asarray(got.edge_array.poly_id).tolist() == [1, 1, 4, 4]
        whole = _rows(pairs.to_edges())
        assert _rows(got) == [whole[2], whole[3], whole[8], whole[9]]

    def test_it_reports_into_the_top_cell(self, case, tmp_path):
        pairs = case["a"].space(0.5)
        got = pairs.to_edges()
        out = str(tmp_path / "both.lyrdb")
        rep = declare(out, got.layout)
        assert rep.add_output(got, category="BOTH") == got.size
        rep.save(hierarchical=True)
        cells = {item.findtext("cell") for item in
                 ET.parse(out).getroot().iterfind(".//item")}
        assert cells == {FIRST["top"]}

    def test_it_is_an_ordinary_edge_layer_downstream(self, case):
        pairs = case["a"].space(0.5)
        both = pairs.to_edges()
        assert both.extents().size >= 1
        assert both.merged().size <= both.size
        assert both.with_length(0.1, None).size <= both.size
        assert both.interacting(case["a"].to_edges()).size == both.size

    def test_the_polygon_form_is_untouched(self, case):
        assert case["a"].to_edges().lay_type == "edge"
        assert case["a"].to_edges().size == case["a"].to_edges().size

    def test_refusals(self, case):
        with pytest.raises(TypeError):
            case["ae"].to_edges()
