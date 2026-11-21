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
"""``evaluate`` -- the flat command matrix: a program over 120 000 rows.

The expression runs over COLUMNS, so its cost is one numpy pass per
operator plus whatever shape measurement the program names -- and a
program that names none must pay for none, which is what the second
test bounds.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

ROWS = bb.ROWS
PAIRS = ROWS // 2

# MEASURED 2026-09-04 on THIS subject, on a quiet machine (load
# average 3): a program naming `shape.area` 0.033 s (278 ns/row) and one
# naming no measurement 0.032 s, over 120 000 rows.
#
# THE FIRST ATTEMPT MEASURED THE BOX, NOT THE ENGINE, and the gap is
# worth recording: the same calls timed at load average ~90, with eight
# agent sessions on twenty-four cores, ran 63x slower. A bound taken
# there would have been meaningless in both directions.
#
# The budget is that per-row figure times ROWS, times the holder's
# margin, plus its floor.
EVALUATE_NS = 278.0

CHECK = bb.BuilderCheck("evaluate", ("area", "skip"),
                        per_row_ns=EVALUATE_NS,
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

    root = str(tmp_path_factory.mktemp("evaluate_flatcmd"))
    path = bb.write_case(os.path.join(root, "evaluate_perf.gds"))
    yield Layout(path).read_layer(bb.LAYER, bb.DATATYPE)
    if os.path.exists(path):
        os.unlink(path)


class TestAtScale:
    """The cost, on a subject with enough rows to see a per-row loop."""

    def test_a_program_naming_a_measurement_is_within_budget(self, big):
        rows = big.select(list(range(big.size)))
        got = CHECK.assert_cost(
            lambda: rows.evaluate("scales(\"put('ar', shape.area)\")"),
            "evaluate(put(shape.area))")
        assert len(got.props["ar"]) == ROWS

    def test_a_program_naming_none_is_far_cheaper(self, big):
        rows = big.select(list(range(big.size)))
        got = CHECK.assert_cost(lambda: rows.evaluate("put('k', 1)"),
                                "evaluate(put(literal))")
        assert got.props["k"] == [1.0] * ROWS
