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
"""``bbox`` -- the flat command matrix: the cost.

VARs 2 AND 3 of group 3, which are one command on two receivers. Both
halves run here because both are the same fixture and the same answer:
a layer's box and the box of the edges derived from it are four
identical integers, and asserting that at two million rows is the point.

THE EDGE LAYER IS BUILT OUTSIDE THE TIMER. ``to_edges`` is group 2's
command and costs an order of magnitude more than this reduction does;
timing them together would measure the builder and call it ``bbox``.

THE MEMORY BOUND IS NEAR ZERO ON PURPOSE. This reduction is two
``aminmax`` passes over columns that already exist -- it allocates four
scalars. A budget with room in it would not notice an implementation
that gathered the vertices first, which is exactly the mistake worth
catching.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_bbox.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _scalar_batch as sb
from davinci.layout import Layout

# 0.104 ns per vertex on the P5 calibration subject, and this subject
# has four vertices per row.
CHECK = sb.ScalarCheck("bbox", (2, 3), per_row_ns=0.416,
                       memory_budget_gb=0.05)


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

    root = str(tmp_path_factory.mktemp("bbox_flatcmd"))
    path = sb.write_case(os.path.join(root, "bbox_perf.gds"))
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


@pytest.fixture(scope="module")
def big_edges(big_layer):
    """The same geometry as an owning edge layer, built ONCE.

    Parameters
    ----------
    big_layer : davinci.layer.Layer
        The polygon subject.

    Returns
    -------
    davinci.layer.Layer
        A generated ``edge`` owner, four rows per polygon.
    """
    return big_layer.to_edges()


class TestTheCommandCost:
    """What the reduction costs, against what it was measured to cost."""

    def test_the_subject_is_the_shape_it_was_calibrated_for(self,
                                                            big_layer):
        assert big_layer.size == sb.ROWS

    def test_the_polygon_form_stays_inside_its_budget(self, big_layer):
        got = CHECK.assert_cost(lambda: big_layer.bbox, "bbox polygons")
        assert got.coords_dbu == sb.CASE_BOX
        assert got.coord_width == 32

    def test_the_edge_form_stays_inside_its_budget(self, big_edges):
        assert big_edges.size == sb.ROWS * 4
        got = CHECK.assert_cost(lambda: big_edges.bbox, "bbox edges")
        assert got.coords_dbu == sb.CASE_BOX

    def test_the_two_receivers_agree_at_scale(self, big_layer, big_edges):
        assert big_layer.bbox == big_edges.bbox

    def test_a_reference_bounds_only_its_own_rows(self, big_layer):
        one = big_layer.select([0])
        assert one.bbox.coords_dbu == (0, 0, sb.SIDE, sb.SIDE)
