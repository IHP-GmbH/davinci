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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy10.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_cy09_scaling import assert_hierarchy_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy09 import boxes, hierarchy, ids  # noqa: E402
import test_py2cpp_full_cy10 as unit  # noqa: E402

pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["outside", "contexts", "touched", "entries"])
def test_region_scaling(operation):
    def prepare(n):
        zeros = np.zeros(n, np.int64)
        ix = np.arange(n, dtype=np.int64)
        coords = np.zeros(n, np.int32)
        b = [coords, coords, coords + 1, coords + 1]
        if operation == "outside":
            return lambda: _core.lift_outside(ids(0), zeros, ix, zeros, coords, coords, b)
        if operation == "contexts":
            h = hierarchy(np.int32, [(0, 1, 0, 0, 0, 0)], 2, 2)
            return lambda: _core.lift_contexts(h, ids(0, 1), zeros, ix, zeros, coords, coords,
                                               b, ids(), boxes([], np.int32), n)
        if operation == "touched":
            xy = np.tile(np.array([0, 1], np.int32), n)
            sizes = np.full(n, 2, np.int64)
            box = boxes([(0, 0, 1, 1)], np.int32)
            return lambda: _core.lift_touched(xy, xy, sizes, zeros, ids(0), box, 1)
        angles = ix.astype(float)
        return lambda: _core._linear_entry_handles(angles, angles, coords)

    assert_hierarchy_scaling(prepare, 100_000 if operation in ("entries", "touched") else 24_000)
