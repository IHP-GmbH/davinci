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
"""``sized`` -- the flat command matrix: the cost.

VARs 21 to 25 of group 4, six variants over five corner modes. It is
the most expensive command in the group by construction: a merge to
split the holes out, a per-edge offset, and a second winding pass to
remove the self-intersections the offset created.

Two variants are held to a RECORDED difference rather than to equality.
Both are on a sloped edge, where
the true offset is irrational; every rectilinear shape agrees exactly.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_sized.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

# MEASURED on this file's own subject 2026-09-02, not scaled from the
# corpus: 6.538 s over 120 000 rows, the octagon mode being slowest. The budget is that per-row figure
# times ROWS, times the holder's margin, plus its floor -- wide on
# purpose, because this bound exists to catch a REGRESSION and the
# optimization phase re-derives it from a settled number.
SIZED_NS = 54485.0

CHECK = bb.BuilderCheck(
    "sized", ("21/0", "21/1", "22/0", "23/0", "24/0", "25/0"),
    per_row_ns=SIZED_NS, memory_budget_gb=3.50,
    adjudicated={"22/0": 604_585, "25/0": 1_001})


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

    root = str(tmp_path_factory.mktemp("sized_flatcmd"))
    path = bb.write_case(os.path.join(root, "sized_perf.gds"))
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture(scope="module")
def big_pair(big):
    """The perf subject's two polygon layers, read once for the module.

    Parameters
    ----------
    big : str
        The written GDS.

    Returns
    -------
    tuple
        ``(a, b)``.
    """
    layout = Layout(big)
    return (layout.read_layer(bb.LAYER, bb.DATATYPE),
            layout.read_layer(bb.OTHER, bb.DATATYPE))


class TestAtScale:
    """The cost, on a subject built to make the command work."""

    def test_growth_within_budget(self, big_pair):
        a, _b = big_pair
        got = CHECK.assert_cost(lambda: a.sized(0.05), "sized(N)")
        assert got.size == bb.PAIRS

    def test_a_mode_costs_the_same_shape(self, big_pair):
        a, _b = big_pair
        got = CHECK.assert_cost(lambda: a.sized(0.05, "octagon_limit"),
                                "sized(N, octagon_limit)")
        assert got.size == bb.PAIRS
