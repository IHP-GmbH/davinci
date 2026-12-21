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
"""The timing guards of ``testing/unit/test_cluster_grid.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import pytest

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_cluster_grid as unit  # noqa: E402

_merge = unit._merge
_pairs_row = unit._pairs_row


@pytest.mark.parametrize("turned", [False, True])
def test_one_row_of_boxes_tests_neighbours_only(turned):
    """One row of overlapping pairs: the pairs tested inside cells grow linearly -- at most a few per box, at 4,000
    and at 40,000 boxes alike (the g x g grid tested n / g boxes against each other in every cell)."""
    small = _merge(_pairs_row(2_000, turned))
    large = _merge(_pairs_row(20_000, turned))
    assert small[0].count() == 2_000 and large[0].count() == 20_000
    assert large[1] <= 10 * 40_000
    assert large[1] <= 12 * small[1]
