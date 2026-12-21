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
"""``first_edges`` -- the first edge of every pair, as an owning edge layer.

WHICH EDGE IS FIRST is the pair's own order, as the reference hands it
out (decision 349). A two-layer check puts the receiver's edge first on
both engines. A single-layer check's pair is in the order the
reference's box scanner reports it: for two edges of ONE polygon --
``width``, ``notch``, a ``space`` notch -- the edge earlier in the
polygon's stored order (outer contour, holes by edge count then by
their points, each contour from its lowest, then leftmost, vertex) up
to 100 edges, the scanner's sweep above; davinci replays it
(``checks/pipeline.cpp``, one_polygon_order) and the stored
``klayout`` lists are held exactly. A pair of TWO polygons (``space``,
``isolated``) keeps the polygon met first, first: the reference's own
choice there follows its local processor's visiting order -- measured
to differ between ``space`` and ``isolated`` over the same two edges --
and the owner ruled any fixed pick fine for it; the union of first and
second is compared exactly. ``first_edges`` yields exactly one edge per
pair, as 0.30.9 does (the DRC guide's sentence about both edges of a
symmetric pair does not describe it).

AN EDGE FROM A PAIR HAS NO POLYGON. Its ``poly_id`` is the PAIR's row
and its owner is the pair layer, so the report attributes it to the top
cell as it attributes the pair. That is the fourth source kind of
``Layer.from_edge_array``, and the second half of this file pins it --
the owner rule was found wrong by a test once already.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _cmdpairconv as pc
import _cmdpairs as cp
from davinci.report import report as declare


ORACLE = pc.load("first_edges")


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request):
    """The case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    pc.assert_record(record, case)


def _pair_sides(layer):
    """The pairs' a and b edges as sorted lists."""
    arr = layer.edge_pair_array
    a = sorted([int(arr.a_x1[i]), int(arr.a_y1[i]), int(arr.a_x2[i]), int(arr.a_y2[i])]
               for i in range(layer.size))
    b = sorted([int(arr.b_x1[i]), int(arr.b_y1[i]), int(arr.b_x2[i]), int(arr.b_y2[i])]
               for i in range(layer.size))
    return a, b


class TestTheSplit:
    """Which edge is first, per producer."""

    def test_a_two_layer_check_puts_the_receiver_first(self, case):
        pairs = case["a"].separation(case["b"], 0.5)
        a, b = _pair_sides(pairs)
        assert pc.edges_of(pairs.first_edges()) == a
        assert pc.edges_of(pairs.second_edges()) == b
        assert not bool(pairs.edge_pair_array.symmetric.any())

    def test_a_symmetric_check_splits_as_the_pair_holds_it(self, case):
        for pairs in (case["a"].width(0.5), case["a"].space(0.5), case["a"].isolated(0.5)):
            a, b = _pair_sides(pairs)
            assert bool(pairs.edge_pair_array.symmetric.all())
            assert pc.edges_of(pairs.first_edges()) == a
            assert pc.edges_of(pairs.second_edges()) == b

    def test_first_and_second_together_are_every_edge_of_the_pairs(self, case):
        for pairs in (case["a"].space(0.5), case["ae"].width(0.5),
                      case["b"].enclosed(case["a"], 0.5)):
            a, b = _pair_sides(pairs)
            both = sorted(pc.edges_of(pairs.first_edges())
                          + pc.edges_of(pairs.second_edges()))
            assert both == sorted(a + b)

    def test_one_edge_per_pair_not_two(self, case):
        pairs = case["a"].width(0.5)
        assert pairs.first_edges().size == pairs.size == 17


class TestTheResult:
    """What a ``first_edges`` answer is, and whose rows it counts."""

    def test_it_is_an_owning_edge_layer_over_the_pair_rows(self, case):
        pairs = case["a"].space(0.5)
        got = pairs.first_edges()
        assert got.lay_type == "edge" and not got.is_ref
        assert got.lay_id is not None and got.size == pairs.size
        assert got.edge_owner_id == pairs.lay_id
        assert np.asarray(got.edge_array.poly_id).tolist() \
            == list(range(pairs.size))

    def test_a_pair_reference_answers_for_the_base_rows(self, case):
        pairs = case["a"].space(0.5)
        sub = pairs.select([1, 4])
        got = sub.first_edges()
        assert got.size == 2
        assert got.edge_owner_id == pairs.lay_id
        assert np.asarray(got.edge_array.poly_id).tolist() == [1, 4]
        whole = pairs.first_edges().edge_array
        rows = [[int(whole.x1[i]), int(whole.y1[i]), int(whole.x2[i]), int(whole.y2[i])]
                for i in (1, 4)]
        assert pc.edges_of(got) == sorted(rows)

    def test_it_reports_into_the_top_cell(self, case, tmp_path):
        pairs = case["a"].space(0.5)
        got = pairs.first_edges()
        out = str(tmp_path / "first.lyrdb")
        rep = declare(out, got.layout)
        assert rep.add_output(got, category="FIRST") == got.size
        assert rep.add_output(got.select([0, 2]), category="SUB") == 2
        rep.save(hierarchical=True)
        cells = {item.findtext("cell") for item in
                 ET.parse(out).getroot().iterfind(".//item")}
        assert cells == {ORACLE["top"]}

    def test_it_is_an_ordinary_edge_layer_downstream(self, case):
        pairs = case["a"].space(0.5)
        first = pairs.first_edges()
        assert first.extents().size >= 1
        assert first.merged().size <= first.size
        assert first.with_length(0.1, None).size <= first.size
        assert (first | pairs.second_edges()).size >= 1

    def test_joining_with_polygon_edges_zeroes_the_provenance(self, case):
        pairs = case["a"].space(0.5)
        first = pairs.first_edges()
        mixed = first.join(case["a"].to_edges())
        assert mixed.size == first.size + case["a"].to_edges().size
        assert not np.asarray(mixed.edge_array.poly_id).any()
        assert first.join(pairs.second_edges()).edge_array.poly_id.tolist() == \
            list(range(pairs.size)) * 2

    def test_refusals(self, case):
        with pytest.raises(TypeError):
            case["a"].first_edges()
        with pytest.raises(TypeError):
            case["ae"].first_edges()
