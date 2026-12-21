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
"""``second_edges`` -- the second edge of every pair, as an owning edge layer.

The twin of ``first_edges``: the OTHER layer's edge for a two-layer
check, for a one-layer one the edge the reference's box scanner reports
second (decision 349). ``test_cmd_first_edges`` carries the reasoning;
this file replays the stored answers and pins the half that differs.
"""

import numpy as np
import pytest

import _cmdpairconv as pc
import _cmdpairs as cp


ORACLE = pc.load("second_edges")


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request):
    """The case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    pc.assert_record(record, case)


class TestTheResult:
    """What a ``second_edges`` answer is."""

    def test_a_two_layer_check_puts_the_other_layer_second(self, case):
        pairs = case["b"].enclosed(case["a"], 0.5)
        arr = pairs.edge_pair_array
        b = sorted([int(arr.b_x1[i]), int(arr.b_y1[i]), int(arr.b_x2[i]), int(arr.b_y2[i])]
                   for i in range(pairs.size))
        assert pc.edges_of(pairs.second_edges()) == b

    def test_a_symmetric_check_answers_the_pairs_second_edge(self, case):
        pairs = case["a"].isolated(0.5)
        arr = pairs.edge_pair_array
        b = sorted([int(arr.b_x1[i]), int(arr.b_y1[i]), int(arr.b_x2[i]), int(arr.b_y2[i])]
                   for i in range(pairs.size))
        assert pc.edges_of(pairs.second_edges()) == b
        assert pairs.second_edges().size == pairs.size == 7

    def test_it_is_an_owning_edge_layer_over_the_pair_rows(self, case):
        pairs = case["a"].separation(case["b"], 0.5)
        got = pairs.second_edges()
        assert got.lay_type == "edge" and not got.is_ref
        assert got.edge_owner_id == pairs.lay_id
        assert np.asarray(got.edge_array.poly_id).tolist() \
            == list(range(pairs.size))
        sub = pairs.select([0]).second_edges()
        assert sub.size == 1
        assert np.asarray(sub.edge_array.poly_id).tolist() == [0]

    def test_refusals(self, case):
        with pytest.raises(TypeError):
            case["b"].second_edges()
        with pytest.raises(TypeError):
            case["be"].second_edges()
