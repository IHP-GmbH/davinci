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
"""``isolated`` -- the space check between DIFFERENT polygons only.

The reference's ``space_or_isolated_check`` with ``different_polygons``
set: the notch of a U is not reported, the gap between two wires is.
Polygon receivers only, which the reference refuses too.
"""

import davinci
import pytest

import _cmdpairs as cp


ORACLE = cp.load("isolated")


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, with its four receivers."""
    root = tmp_path_factory.mktemp("g7" + request.param)
    return cp.receivers(ORACLE, cp.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", cp.answers(ORACLE), ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = cp.pairs_of(cp.call(record, case), record["unordered"])
    assert got == record["pairs"], (
        f"{record[chr(99)+chr(97)+chr(116)+chr(101)+chr(103)+chr(111)+chr(114)+chr(121)]}: {len(got)} pairs against {record[chr(99)+chr(111)+chr(117)+chr(110)+chr(116)]}")


class TestTheScope:
    """Inter-polygon pairs, never intra."""

    def test_the_notch_is_not_reported(self, case):
        assert cp.block_count(case["a"].isolated(0.5), "notch") == 0
        assert cp.block_count(case["a"].space(0.5), "notch") == 1

    def test_the_wires_agree_with_space(self, case):
        assert cp.in_block(cp.pairs_of(case["a"].isolated(0.5)), "wires") == \
            cp.in_block(cp.pairs_of(case["a"].space(0.5)), "wires")

    def test_shielding_applies(self, case):
        assert cp.block_count(case["a"].isolated(1.0), "shield") == 2
        assert cp.block_count(case["a"].isolated(1.0, davinci.transparent), "shield") == 3

    def test_the_pairs_are_symmetric(self, case):
        got = case["a"].isolated(0.5)
        assert got.size and bool(got.edge_pair_array.symmetric.all())


class TestTheRefusals:
    def test_an_edge_receiver(self, case):
        with pytest.raises(TypeError):
            case["ae"].isolated(0.5)
