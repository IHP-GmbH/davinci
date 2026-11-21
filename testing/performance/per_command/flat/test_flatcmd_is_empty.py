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
"""``is_empty`` -- the flat command matrix: the cost.

VAR 4 of group 3, and the one command here whose cost must NOT scale.
It answers from a row count, so two million rows and zero rows have to
cost the same thing -- the budget below is the absolute floor with no
per-row term at all, which is what makes it a real bound rather than a
formality.

The oracle half is small because the answer is a bool: what is worth
replaying is that a zero-AREA layer is not an empty one, and that a
reference counts its own rows rather than its owner's.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_is_empty.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _scalar_batch as sb
from davinci.layout import Layout

# NO per-row term. A metadata operation that grew with the layer would
# fail this, which is the whole point of the zero.
CHECK = sb.ScalarCheck("is_empty", (4,), per_row_ns=0.0,
                       memory_budget_gb=0.01)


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

    root = str(tmp_path_factory.mktemp("isempty_flatcmd"))
    path = sb.write_case(os.path.join(root, "is_empty_perf.gds"))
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
    """A metadata answer, and a budget with no per-row term in it."""

    def test_the_subject_is_the_shape_it_was_calibrated_for(self,
                                                            big_layer):
        assert big_layer.size == sb.ROWS

    def test_it_stays_inside_its_budget(self, big_layer):
        assert CHECK.assert_cost(big_layer.is_empty, "is_empty") is False

    def test_an_empty_reference_over_it_is_empty_and_as_cheap(self,
                                                              big_layer):
        empty = big_layer.select([])
        assert CHECK.assert_cost(empty.is_empty, "is_empty on a ref") is True

    def test_zero_area_at_scale_is_still_not_empty(self, big_layer):
        assert big_layer.area().value == sb.CASE_AREA
        assert not big_layer.is_empty()
