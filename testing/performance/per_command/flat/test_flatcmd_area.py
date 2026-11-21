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
"""``area`` -- the flat command matrix: the cost.

VAR 1 of group 3. The correctness half replays the five committed
KLayout 0.30.9 records; the cost half runs the reduction over two
million rows of one known area, where the exact total is arithmetic and
a wrong answer cannot hide in a plausible number.

The memory bound is the sharp one here. ``area`` streams the owner's
vertices, doubles each ring's shoelace into an int64 per ROW and sums
that -- so the working set is proportional to the ROW count and not to
the vertex count, and an implementation that materialised coordinates
instead would blow a budget set from the row count alone.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_area.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _scalar_batch as sb
from davinci.layout import Layout

# 80.8 ns per row on the P5 calibration subject. The budget is that
# scaled to ROWS, tripled, plus the absolute floor.
CHECK = sb.ScalarCheck("area", (1,), per_row_ns=80.8, memory_budget_gb=0.20)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject on disk, removed when the module is done.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Yields
    ------
    str
        Path to the written GDS.
    """
    import os

    root = str(tmp_path_factory.mktemp("area_flatcmd"))
    path = sb.write_case(os.path.join(root, "area_perf.gds"))
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture(scope="module")
def big_layer(big):
    """The perf subject's polygon layer, read once for the module.

    Parameters
    ----------
    big : str
        The written GDS.

    Returns
    -------
    davinci.layer.Layer
        Layer 1/0, ``ROWS`` rows.
    """
    return Layout(big).read_layer(sb.LAYER, sb.DATATYPE)


class TestTheCommandCost:
    """What the reduction costs, against what it was measured to cost."""

    def test_the_subject_is_the_shape_it_was_calibrated_for(self,
                                                            big_layer):
        assert big_layer.size == sb.ROWS
        assert big_layer.bbox.coords_dbu == sb.CASE_BOX

    def test_the_total_at_scale_is_exact(self, big_layer):
        assert big_layer.area().value == sb.CASE_AREA

    def test_it_stays_inside_its_budget(self, big_layer):
        got = CHECK.assert_cost(big_layer.area, "area")
        assert got.value == sb.CASE_AREA
        assert got.dimension == 2

    def test_a_reference_over_every_row_gives_the_same_total(self,
                                                             big_layer):
        half = big_layer.select(list(range(0, sb.ROWS, 2)))
        assert half.area().value == sb.CASE_AREA // 2
