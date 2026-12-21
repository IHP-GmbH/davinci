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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy60.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel as kernel

from test_py2cpp_full_cy57_scaling import _scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy57 import _pin  # noqa: E402
import test_py2cpp_full_cy60 as unit  # noqa: E402

_cpu = unit._cpu
_inputs = unit._inputs
_table = unit._table
pytestmark = unit.pytestmark


def test_scale_ring_column_publication():
    table = _inputs(_table([[0, 0, 10, 10]], [0], np.int32), True)
    other = _inputs(_table([[5, -1, 11, 11]], [0], np.int32), True)

    def make(n):
        ids = _pin(np.zeros(n, np.int64))
        cuts = kernel.P7CellCuts(0, table, ids, other, "not", _native=True)
        flags = _pin(np.zeros(n, np.uint8))
        return lambda: cuts.resolve(flags)

    _scaling(make, 4096)


def test_scale_relation_reduction():
    def make(n):
        column = kernel.p7_byte_column(n, 255, _native=True)
        return lambda: kernel.p7_relation_union((column, column, column), _native=True)

    _scaling(make, 1048576)
