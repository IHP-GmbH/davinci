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
"""``enclosing`` -- the receiver encloses the other layer by less than the value.

The reference's OVERLAP relation with the receiver as the outer layer:
the same violations ``enclosed`` finds from the inside, with the two
edges in the other order.
"""

import pytest

import _cmdpairs as cp


ORACLE = cp.load("enclosing")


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


def _swapped(rows):
    return sorted([r[5:] + [r[4]] + r[:4] for r in rows], key=str)


class TestTheTwoViews:
    def test_it_is_enclosed_seen_from_outside(self, case):
        outer = cp.pairs_of(case["a"].enclosing(case["b"], 0.5))
        inner = cp.pairs_of(case["b"].enclosed(case["a"], 0.5))
        assert sorted(outer, key=str) == _swapped(inner)

    def test_the_bad_via_is_reported(self, case):
        assert cp.block_count(case["a"].enclosing(case["b"], 0.5), "enclosure") >= 2

    def test_the_first_edge_is_the_receivers(self, case):
        # every first edge lies on a metal's boundary line, clipped
        rows = cp.in_block(cp.pairs_of(case["a"].enclosing(case["b"], 0.5)), "enclosure")
        assert rows and all(r[4] == "/" for r in rows)
        assert all(r[0] in (60000, 63000) or r[1] in (0, 3000, 5000, 8000) for r in rows)

    def test_the_edge_form(self, case):
        assert cp.block_count(case["ae"].enclosing(case["be"], 0.5), "enclosure") >= 2


class TestTheRefusals:
    def test_the_kinds_must_match(self, case):
        with pytest.raises(TypeError):
            case["a"].enclosing(case["be"], 0.5)
