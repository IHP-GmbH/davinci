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
"""The timing guards of ``testing/unit/test_py2cpp_full_py035.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel, cpproute as route

from test_py2cpp_full_py030_scaling import scaling
from test_py2cpp_full_scaling import assert_access_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_cmd_edges import _source  # noqa: E402
from test_py2cpp_full_py030 import box  # noqa: E402
from test_py2cpp_full_py033 import region  # noqa: E402
import test_py2cpp_full_py035 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def test_width_and_materialisation_scaling():
    def widths(n):
        table = np.arange(4 * n, dtype=np.int64).reshape(n, 4)[:, ::-1]
        return lambda: route._checked_width(np.int32, table)
    scaling(widths, 150_000)

    def edges(n):
        x = np.arange(n, dtype=np.int32)
        handle = _kernel.Edges.from_rows(1, np.column_stack((x, x, x + 1, x)))
        like = _source([])
        return lambda: route.CppLayer.born("edge", like, handle).edge_array
    scaling(edges, 45_000)


def test_deferred_birth_is_independent_of_polygon_count():
    def prepare(n):
        rows = region([box(i * 10) for i in range(n)])
        like = _source([])
        return lambda: route.CppLayer.born("polygon", like, rows, False)
    assert_access_scaling(prepare, 1_000, constant=True)
