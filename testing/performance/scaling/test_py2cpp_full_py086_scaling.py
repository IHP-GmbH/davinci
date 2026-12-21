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
"""The timing guards of ``testing/unit/test_py2cpp_full_py086.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel

from test_py2cpp_full_py085_scaling import boxes_region
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py085 import KEY, FEW  # noqa: E402
import test_py2cpp_full_py086 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def scene(n):
    """N rows and one partner box beside every 64th: the same share of rows reached at any N."""
    at = 1000 * np.arange(n, dtype=np.int64)
    zero, side = np.zeros(n, dtype=np.int64), np.full(n, 100, dtype=np.int64)
    xs = np.stack((at, at, at + 100, at + 100), axis=1).reshape(-1)
    ys = np.stack((zero, side, side, zero), axis=1).reshape(-1)
    rows = _kernel.Region.from_rings(KEY, xs, ys, np.full(n, 4, dtype=np.int64), merge=False)
    near = at[::64] + 150
    count = len(near)
    partner = boxes_region(near, np.zeros(count, dtype=np.int64), near + 100, np.full(count, 100, dtype=np.int64))
    return rows, partner


def test_scaling_is_linear():
    def prepare(n):
        rows, partner = scene(n)
        state, reached = _kernel.distance_reached_rows(rows, partner, FEW, 100, 100, True)
        assert state == 2 and len(reached) == -(-n // 64)
        return lambda: _kernel.distance_reached_rows(rows, partner, FEW, 100, 100, True)

    assert_scaling(prepare, 8192)
