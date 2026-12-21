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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy35.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_cy34_scaling import check_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy35 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def test_frame_scaling():
    def make(n):
        x = np.tile([0, 0, 12, 12], n).astype(np.int32)
        y = np.tile([0, 12, 12, 0], n).astype(np.int32)
        cols = (x, y, np.full(n, 4, np.int32))
        ids = np.arange(n, dtype=np.int64)
        return lambda: kernel.port_p1_generator_frames(1, cols, ids, ids, 1, (), 32)

    check_scaling(make, 128)


def _scaling_call(op, n):
    if op == "isolated":
        # All metadata and sizes are read. A nonidentity row refuses before the geometry join.
        s = np.ones(n, np.uint32)
        x = np.arange(n, dtype=np.int32)
        return lambda: kernel.port_p1_isolated_cell_rows((x, x, s), x, [0], [0], threads=1)
    data = np.arange(n, dtype=np.int32)
    if op == "select":
        return lambda: kernel.port_p1_select((data,), data, 32)
    if op == "store_pairs":
        return lambda: kernel.port_p1_store_pairs((data,) * 9, 32)
    if op == "store_columns":
        return lambda: kernel.port_p1_store_columns((data,) * 3, 33)
    a = np.ones(n, np.float64)
    return lambda: kernel.port_p1_regular(a, a)


@pytest.mark.parametrize("op", ["store_pairs", "store_columns", "select", "isolated", "regular"])
def test_native_scaling(op):
    check_scaling(lambda n: _scaling_call(op, n), 16384)
