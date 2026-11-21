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
"""``extents`` -- the flat command matrix: the cost.

VAR 14 and VAR 15 of group 4. The polygon form MERGES its receiver
first -- measured against the reference, not read off a page -- so its
cost is a union plus four segment reductions. The edge form does not:
an edge's box is its two endpoints, and there is nothing to merge.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_extents.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _builder_batch as bb
from davinci.layout import Layout

# MEASURED on this file's own subject 2026-09-02, not scaled from the
# corpus: 1.713 s over 120 000 rows. The budget is that per-row figure
# times ROWS, times the holder's margin, plus its floor -- wide on
# purpose, because this bound exists to catch a REGRESSION and the
# optimization phase re-derives it from a settled number.
EXTENTS_NS = 14279.0

CHECK = bb.BuilderCheck("extents", ("14/0", "15/0"),
                        per_row_ns=EXTENTS_NS, memory_budget_gb=3.50)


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

    root = str(tmp_path_factory.mktemp("extents_flatcmd"))
    path = bb.write_case(os.path.join(root, "extents_perf.gds"))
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

    def test_polygon_extents_within_budget(self, big_pair):
        a, _b = big_pair
        got = CHECK.assert_cost(lambda: a.extents(), "extents()")
        assert set(got.sizes.tolist()) == {4}

    def test_edge_extents_within_budget(self, big_pair):
        a, _b = big_pair
        ae = a.to_edges()
        got = CHECK.assert_cost(lambda: ae.extents(), "extents() edges")
        assert got.size == ae.size
