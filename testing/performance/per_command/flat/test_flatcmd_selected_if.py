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
"""``selected_if`` -- the flat command matrix: a predicate over 120 000 rows.

A predicate is one compare over a column and a select over the rows it
held for. Nothing here may be proportional to anything but the rows.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

ROWS = bb.ROWS
PAIRS = ROWS // 2

# MEASURED 2026-09-04 on THIS subject, on a quiet machine (load
# average 3): a predicate over a written property 0.043 s (358 ns/row) and
# one that selects nothing 0.034 s, over 120 000 rows.
#
# THE FIRST ATTEMPT MEASURED THE BOX, NOT THE ENGINE, and the gap is
# worth recording: the same calls timed at load average ~90, with eight
# agent sessions on twenty-four cores, ran 63x slower. A bound taken
# there would have been meaningless in both directions.
#
# The budget is that per-row figure times ROWS, times the holder's
# margin, plus its floor.
SELECTED_IF_NS = 358.0

CHECK = bb.BuilderCheck("selected_if", ("gt", "vars"),
                        per_row_ns=SELECTED_IF_NS,
                        memory_budget_gb=1.50)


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

    root = str(tmp_path_factory.mktemp("selected_if_flatcmd"))
    path = bb.write_case(os.path.join(root, "selected_if_perf.gds"))
    yield Layout(path).read_layer(bb.LAYER, bb.DATATYPE)
    if os.path.exists(path):
        os.unlink(path)


class TestAtScale:
    """The cost, on a subject with enough rows to see a per-row loop."""

    def test_a_property_predicate_is_within_budget(self, big):
        rows = big.select(list(range(big.size)))
        rows.evaluate("scales(\"put('ar', shape.area)\")")
        got = CHECK.assert_cost(
            lambda: rows.selected_if("value('ar') > 0.0"),
            "selected_if(value > N)")
        assert got.size == ROWS

    def test_a_predicate_that_selects_nothing_costs_the_same(self, big):
        rows = big.select(list(range(big.size)))
        rows.evaluate("put('k', 1)")
        got = CHECK.assert_cost(lambda: rows.selected_if("value('k') > 2"),
                                "selected_if(never)")
        assert got.size == 0
