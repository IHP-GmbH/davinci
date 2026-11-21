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
"""``overlap`` -- two layers overlapping by less than the value.

The reference's WIDTH relation across two layers: the inside sides of
an A edge and a B edge facing each other. An overlap of 0.3 violates a
0.5 rule, an overlap of 0.8 does not.
"""

import pytest

import _cmdpairs as cp


ORACLE = cp.load("overlap")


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


class TestTheOverlaps:
    def test_only_the_shallow_overlap_violates(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].overlap(case["b"], 0.5)), "overlap")
        assert rows and all(r[1] < 2500 for r in rows)

    def test_a_bigger_rule_takes_both(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].overlap(case["b"], 1.0)), "overlap")
        assert any(r[1] < 2500 for r in rows) and any(r[1] >= 2500 for r in rows)

    def test_the_first_edge_is_the_receivers(self, case):
        # every first edge lies on an A box's boundary line, clipped
        rows = cp.in_block(cp.pairs_of(case["a"].overlap(case["b"], 0.5)), "overlap")
        assert rows and all(r[4] == "/" for r in rows)
        assert all(r[0] in (80000, 82000, 83000) or r[1] in (0, 2000, 2500, 3800) for r in rows)

    def test_abutting_shapes_overlap_by_zero(self, case):
        # the reference's width relation across two layers: an abutment
        # is an overlap of zero, which is less than the rule
        rows = cp.in_block(cp.pairs_of(case["a"].overlap(case["b"], 0.5)), "separation")
        assert [r for r in rows if r[1] >= 7000] == \
            [[101000, 8000, 101000, 7000, "/", 101000, 7000, 101000, 8000]]

    def test_the_edge_form(self, case):
        assert cp.block_count(case["ae"].overlap(case["be"], 0.5), "overlap") >= 1


class TestTheRefusals:
    def test_the_kinds_must_match(self, case):
        with pytest.raises(TypeError):
            case["a"].overlap(case["be"], 0.5)
