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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy18.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy18 as unit  # noqa: E402

_cpu = unit._cpu
pytestmark = unit.pytestmark


@pytest.mark.parametrize("single_frame", [False, True])
def test_sizing_and_gather_scaling(single_frame):
    def prepare(n):
        frames = np.arange(n, dtype="i8")[::-1]
        x = np.tile(np.array([0, 0, 8, 8], np.int32), n)
        y = np.tile(np.array([0, 8, 8, 0], np.int32), n)
        if single_frame:
            frames.fill(0)
            x += np.repeat(np.arange(n, dtype=np.int32)*16, 4)
        inputs = tuple(_kernel.facade_column(a, _native=True) for a in (x, y, np.full(n, 4, "i8"), frames))
        return lambda: _kernel.sized_per_frame(0, *inputs, -1, -1, 2, owned=True)

    assert_scaling(prepare, 64)
