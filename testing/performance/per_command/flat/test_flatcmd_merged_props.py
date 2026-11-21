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
"""``merged_props`` -- the flat command matrix: the cost of the join.

The same union as ``merged``, over rows that CARRY a property. The
join itself is one ``maximum.at`` per column over the member table, so
the budget is the merge's and the property column must not be visible
in it.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

ROWS = bb.ROWS
PAIRS = ROWS // 2

# MEASURED 2026-09-04 on THIS subject, on a quiet machine (load
# average 3): `merged_props()` 0.434 s (3 620 ns/row) over an annotated
# 120 000-row subject -- the merge's own cost, with the property
# join invisible in it, which is the thing this bound is for.
#
# THE FIRST ATTEMPT MEASURED THE BOX, NOT THE ENGINE, and the gap is
# worth recording: the same calls timed at load average ~90, with eight
# agent sessions on twenty-four cores, ran 63x slower. A bound taken
# there would have been meaningless in both directions.
#
# The budget is that per-row figure times ROWS, times the holder's
# margin, plus its floor.
MERGED_PROPS_NS = 3620.0

CHECK = bb.BuilderCheck("merged_props", ("1", "2"),
                        per_row_ns=MERGED_PROPS_NS,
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

    root = str(tmp_path_factory.mktemp("merged_props_flatcmd"))
    path = bb.write_case(os.path.join(root, "merged_props_perf.gds"))
    yield Layout(path).read_layer(bb.LAYER, bb.DATATYPE)
    if os.path.exists(path):
        os.unlink(path)


class TestAtScale:
    """The cost, on a subject built to make the merge work."""

    def test_the_join_costs_what_the_merge_costs(self, big):
        marked = big.select(list(range(big.size))).evaluate("put('K', 3)")
        got = CHECK.assert_cost(lambda: marked.merged_props(),
                                "merged_props()")
        assert got.size == PAIRS
        assert got.props["K"] == [3.0] * PAIRS
