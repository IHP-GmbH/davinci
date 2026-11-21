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
"""``holes`` -- the flat command matrix: the cost.

VAR 16 of group 4. The cost is a merge with the hole-cutting turned
OFF plus a mask, so the budget is one union's worth -- and the at-scale
subject has no holes at all, which is the point: a `holes` that started
inventing them would fail the count and not the clock.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_holes.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

# MEASURED on this file's own subject 2026-09-02, not scaled from the
# corpus: 0.644 s over 120 000 rows. The budget is that per-row figure
# times ROWS, times the holder's margin, plus its floor -- wide on
# purpose, because this bound exists to catch a REGRESSION and the
# optimization phase re-derives it from a settled number.
HOLES_NS = 5364.0

CHECK = bb.BuilderCheck("holes", ("16/0",), per_row_ns=HOLES_NS,
                        memory_budget_gb=3.50)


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

    root = str(tmp_path_factory.mktemp("holes_flatcmd"))
    path = bb.write_case(os.path.join(root, "holes_perf.gds"))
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

    def test_holes_within_budget(self, big_pair):
        a, _b = big_pair
        got = CHECK.assert_cost(lambda: a.holes(), "holes()")
        # Overlapping PAIRS of rectangles enclose nothing.
        assert got.size == 0
