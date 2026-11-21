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
"""``area`` -- the flat command matrix: the committed answer.

VAR 1 of group 3. The correctness half replays the five committed
KLayout 0.30.9 records; the cost half runs the reduction over two
million rows of one known area, where the exact total is arithmetic and
a wrong answer cannot hide in a plausible number.

The memory bound is the sharp one here. ``area`` streams the owner's
vertices, doubles each ring's shoelace into an int64 per ROW and sums
that -- so the working set is proportional to the ROW count and not to
the vertex count, and an implementation that materialised coordinates
instead would blow a budget set from the row count alone.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_area.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import ScalarOracle

# 80.8 ns per row on the P5 calibration subject. The budget is that
# scaled to ROWS, tripled, plus the absolute floor.
CHECK = ScalarOracle("area", (1,))


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """A directory the committed layouts are rebuilt into.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    str
        The directory.
    """
    return str(tmp_path_factory.mktemp("area_cases"))


class TestTheStoredOracle:
    """Five sealed KLayout 0.30.9 records, replayed at case scale."""

    def test_the_fixture_names_its_oracle(self):
        CHECK.assert_matrix()

    @pytest.mark.parametrize("record", CHECK.records(), ids=CHECK.ids())
    def test_the_total_is_what_klayout_returned(self, record, cases):
        layer = CHECK.source(record, cases)
        # the stored total is the raw sum: every row alone, raw()
        assert layer.raw().area().record() == record["answers"]["polygon"]

    def test_every_receiver_shape_matches(self, cases):
        for fact, layer in CHECK.receivers(cases):       # loop-ok: fixed
            want = fact["answers"]["area@full_polygon_select"]
            assert layer.raw().area().record() == want, fact["name"]
