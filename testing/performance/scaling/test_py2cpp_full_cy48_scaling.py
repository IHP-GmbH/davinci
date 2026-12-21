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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy48.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy48 as unit  # noqa: E402

_antenna = unit._antenna
_lift = unit._lift
cpu = unit.cpu
pytestmark = unit.pytestmark


def _scaling_call(path, size):
    values = np.arange(size * 2, dtype=">i4")[::-2]
    if path == "flags":
        source = np.arange(size, dtype=np.int32)
        return lambda: _kernel.port_p5_rows_and_forks(values, source, size)
    if path == "coordinate_width":
        narrow = values.astype(np.int32)
        return lambda: _lift(narrow, values)
    gates = np.zeros(size, dtype=np.int16)
    return lambda: _antenna(gates, values)


@pytest.mark.parametrize("path", ["flags", "coordinate_width", "owned_copy_and_boolean"])
def test_column_scaling(path):
    assert_scaling(lambda n: _scaling_call(path, n), 4000)
