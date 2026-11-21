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
"""``enclosed`` -- the receiver's edges inside the other layer closer than the value.

The reference's INSIDE relation: the receiver is the inner layer (a via),
the other the outer (its metal), and the first edge of every marker is
the receiver's. A via enclosed by exactly the rule is clean; a via
hanging out of its metal is reported where it crosses.
"""

import pytest

import _cmdpairs as cp


ORACLE = cp.load("enclosed")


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


class TestTheEnclosure:
    """The third block: one good via, one bad, one hanging out."""

    def test_the_bad_via_is_reported_on_two_sides(self, case):
        rows = cp.in_block(cp.pairs_of(case["b"].enclosed(case["a"], 0.5)), "enclosure")
        bad = [r for r in rows if 62000 <= r[0] <= 63000 and r[1] < 4000]
        assert len(bad) == 2

    def test_the_good_via_is_clean_at_its_exact_enclosure(self, case):
        rows = cp.in_block(cp.pairs_of(case["b"].enclosed(case["a"], 1.0)), "enclosure")
        assert not any(61000 <= r[0] <= 61400 for r in rows)
        # enclosed by 1.0 on the left and the bottom, by 1.6 elsewhere
        rows = cp.in_block(cp.pairs_of(case["b"].enclosed(case["a"], 1.001)), "enclosure")
        assert sum(61000 <= r[0] <= 61400 and r[1] < 4000 for r in rows) == 2
        rows = cp.in_block(cp.pairs_of(case["b"].enclosed(case["a"], 1.601)), "enclosure")
        assert sum(61000 <= r[0] <= 61400 and r[1] < 4000 for r in rows) == 4

    def test_the_first_edge_is_the_receivers(self, case):
        # the receiver is B: every first edge lies on a via's boundary
        # line, clipped to the near part
        rows = cp.in_block(cp.pairs_of(case["b"].enclosed(case["a"], 0.5)), "enclosure")
        assert rows and all(r[4] == "/" for r in rows)
        assert all(r[0] in (62600, 62900, 62800, 63400) or r[1] in (2600, 2900, 4800, 5300)
                   for r in rows)

    def test_the_edge_form(self, case):
        assert cp.block_count(case["be"].enclosed(case["ae"], 0.5), "enclosure") >= 2


class TestTheRefusals:
    def test_the_kinds_must_match(self, case):
        with pytest.raises(TypeError):
            case["b"].enclosed(case["ae"], 0.5)
