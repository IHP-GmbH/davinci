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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy09.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy09 as unit  # noqa: E402

boxes = unit.boxes
hierarchy = unit.hierarchy
ids = unit.ids
pytestmark = unit.pytestmark


assert_hierarchy_scaling = assert_scaling


@pytest.mark.parametrize("walk", ["fold", "descend"])
def test_walk_scaling(walk):
    def prepare(n):
        h = hierarchy(np.int32)
        b = boxes([(0, 0, 2, 3)], np.int32)
        empty = boxes([], np.int32)
        queries = [np.full(n, v, np.int32) for v in (0, 0, 2, 3)]
        cells = np.zeros(n, np.int64)
        skip = np.full(n, -1, np.int64)
        if walk == "fold":
            return lambda: _core.lift_fold(h, queries, cells, empty, ids())
        return lambda: _core.lift_descend(h, b, ids(0), ids(), empty, queries, cells, skip)

    assert_hierarchy_scaling(prepare, 280_000 if walk == "fold" else 35_000)
