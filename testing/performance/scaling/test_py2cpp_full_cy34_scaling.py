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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy34.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy34 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


check_scaling = assert_scaling


def _scaling_call(operation, n):
    s = np.full(n, 4, np.int32)
    x = (np.arange(4 * n, dtype=np.int32) // 4) * 16 + np.tile(np.array([0, 0, 8, 8], np.int32), n)
    y = np.tile(np.array([0, 8, 8, 0], np.int32), n)
    cols = x, y, s
    if operation == "region":
        return lambda: kernel.port_p1_region(1, cols, False)
    if operation == "matrix":
        a = np.full(n, 42.5)
        return lambda: kernel.port_p1_variant_matrix(dict(angle=a, mag=a, mirror=s))
    if operation == "vertices":
        return lambda: kernel.port_p1_vertices(cols)
    if operation == "rings":
        return lambda: kernel.port_p1_rings(cols, width=32)
    if operation == "edges":
        return lambda: kernel.port_p1_edges((s,) * 5, width=32)
    if operation == "pairs":
        return lambda: kernel.port_p1_pairs((s,) * 9, width=32)
    if operation == "metadata":
        return lambda: kernel.port_p1_metadata(s)
    rows = np.arange(n - 1, -1, -1)
    return lambda: kernel.port_p1_gather(cols, rows, 32)


@pytest.mark.parametrize("operation", ["rings", "edges", "pairs", "gather", "metadata", "matrix", "region", "vertices"])
def test_column_scaling(operation):
    check_scaling(lambda n: _scaling_call(operation, n), 4096)
