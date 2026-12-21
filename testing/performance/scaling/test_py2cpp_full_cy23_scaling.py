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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy23.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy23 as unit  # noqa: E402

L_SHAPE = unit.L_SHAPE
_rings = unit._rings
cpu = unit.cpu
pytestmark = unit.pytestmark


def _scaling_call(operation, n):
    if operation == "extend":
        x = np.arange(n, dtype=np.int32)
        y = x + 4
        return lambda: _kernel.extend_edges(x, x, x, y, 4, 3, 2, 1, 1)
    if operation == "empty":
        sizes = np.zeros(n, dtype=np.int64)
        frames = np.arange(n, dtype=np.int64)
        empty = np.empty(0, np.int32)
        return lambda: _kernel.corner_marks_per_frame(0, empty, empty, sizes, frames, [])
    xs, ys, _ = _rings([L_SHAPE], np.int32)
    x, y, sizes = np.tile(xs, n), np.tile(ys, n), np.full(n, len(xs), np.int64)
    if operation == "tidy":
        return lambda: _kernel.tidy_rings(x, y, sizes, True, True, 1)
    frames = np.arange(n, dtype=np.int64)[::-1]
    return lambda: _kernel.corner_marks_per_frame(0, x, y, sizes, frames, [90])


@pytest.mark.parametrize("operation,base", [("corner", 150), ("empty", 8000), ("extend", 8000), ("tidy", 4000)])
def test_stream_scaling(operation, base):
    assert_scaling(lambda n: _scaling_call(operation, n), base)
