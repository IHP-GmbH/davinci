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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp01.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci.arrays import BBoxArray, EdgeArray, InteractionArray, LatticeInteractionArray
from davinci.arrays.edge import native_column

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_sp01 as unit  # noqa: E402

pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["admit", "edge", "alias", "box", "occupied", "distinct"])
def test_scaling(operation):
    def prepare(n):
        column = np.arange(n, dtype="i4")
        if operation == "edge":
            ids = column.astype(np.int64)
            return lambda: EdgeArray(ids, column, column, column, column)
        if operation == "admit":
            return lambda: InteractionArray(column, column)
        if operation == "alias":
            native = native_column(column)
            return lambda: InteractionArray(native, native)
        if operation == "distinct":
            return LatticeInteractionArray(None, None, column, None, None, None)._array_count
        box = BBoxArray(column, column, column, column, column % 3 == 0)
        return box._occupied if operation == "occupied" else lambda: box.of(0)

    if operation in ("alias", "box"):
        assert_access_scaling(prepare, 4096, constant=True)
    else:
        assert_scaling(prepare, 4096)
