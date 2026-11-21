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
"""``merged`` -- the flat command matrix: the cost of the overlap count.

The union over sixty thousand overlapping pairs, and the same union
asking for depth two. ``merged(N)`` must cost what ``merged()`` costs:
the overlap count changes ONE comparison inside the kernel -- the
covered predicate -- and touches no other step, so a count that had
grown its own code path would show here as a second budget.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

ROWS = bb.ROWS
PAIRS = ROWS // 2

# MEASURED 2026-09-04 on THIS subject, on a quiet machine (load
# average 3): `merged()` 0.588 s (4 898 ns/row), `merged(2)` 0.522 s and
# `merged(4)` 0.438 s over this file's own 120 000-row subject. The
# count is taken from the slowest of the three, because one budget
# covers all of them on purpose: the overlap count changes one
# comparison inside the kernel and must not cost more.
#
# THE FIRST ATTEMPT MEASURED THE BOX, NOT THE ENGINE, and the gap is
# worth recording: the same calls timed at load average ~90, with eight
# agent sessions on twenty-four cores, ran 63x slower. A bound taken
# there would have been meaningless in both directions.
#
# The budget is that per-row figure times ROWS, times the holder's
# margin, plus its floor.
MERGED_NS = 4898.0

CHECK = bb.BuilderCheck("merged", ("1", "2"),
                        per_row_ns=MERGED_NS,
                        memory_budget_gb=3.50)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject's first polygon layer, read once for the module.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    davinci.layer.Layer
        The 120 000-row layer, its file removed when the module ends.
    """
    import os

    root = str(tmp_path_factory.mktemp("merged_flatcmd"))
    path = bb.write_case(os.path.join(root, "merged_perf.gds"))
    yield Layout(path).read_layer(bb.LAYER, bb.DATATYPE)
    if os.path.exists(path):
        os.unlink(path)


class TestAtScale:
    """The cost, on a subject built to make the merge work."""

    def test_the_union_is_within_budget(self, big):
        got = CHECK.assert_cost(lambda: big.merged(), "merged()")
        assert got.size == PAIRS

    def test_depth_two_is_within_the_same_budget(self, big):
        got = CHECK.assert_cost(lambda: big.merged(2), "merged(2)")
        assert got.size == PAIRS

    def test_a_depth_no_shape_reaches_is_empty(self, big):
        got = CHECK.assert_cost(lambda: big.merged(4), "merged(4)")
        assert got.size == 0
