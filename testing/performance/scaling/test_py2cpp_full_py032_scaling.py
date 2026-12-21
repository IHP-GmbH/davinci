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
"""The timing guards of ``testing/unit/test_py2cpp_full_py032.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel as kernel
from davinci.cpproute import CppLayer

from test_py2cpp_full_py030_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_cmd_edges import _source  # noqa: E402
from test_py2cpp_full_py030 import box  # noqa: E402
import test_py2cpp_full_py032 as unit  # noqa: E402

_rows = unit._rows
cpu = unit.cpu
pytestmark = unit.pytestmark


def test_reference_gather_scaling():
    # Keep one polygon allocation. The reference index is the changing data.
    like = CppLayer.born("polygon", _source([]), _rows([box(0)]))
    parent = like._cpp_reference("select", like._handle, [0], like._handle)

    def prepare(n):
        within = np.zeros(n, dtype=np.int64)
        return lambda: parent._cpp_reference("select", parent._handle, within, parent._handle)
    scaling(prepare, 450_000)


def test_ring_export_scaling():
    like = _source([])

    def prepare(n):
        xs = (np.arange(n, dtype=np.int64)[:, None] * 8 + [0, 0, 5, 5]).ravel()
        ys = np.tile([0, 5, 5, 0], n).astype(np.int64)
        rows = kernel.Region.from_rings(0, xs, ys, np.full(n, 4, dtype=np.int64), merge=False)
        return lambda: CppLayer.born("polygon", like, rows)._cpp_stream()
    scaling(prepare, 4_000)
