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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy59.py``, moved here: performance, not correctness.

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
import test_py2cpp_full_cy59 as unit  # noqa: E402

_cpu = unit._cpu
pytestmark = unit.pytestmark


def test_scaling_constant():
    _scaling(lambda n: lambda: kernel.p7_constant(n, -3, _native=True), 1 << 18)


def test_scaling_table_admission():
    def make(n):
        col = _pin(np.zeros(n, np.int16))
        t = dict.fromkeys(("x", "y", "starts", "sizes", "cell", "owner"), col)
        return lambda: kernel._P7Table(t)

    _scaling(make, 131072)


def test_scaling_unaligned_table_read():
    def make(n):
        x = np.ndarray(n, dtype=np.int64, buffer=bytearray(8*n+1), offset=1)
        starts = _pin(np.arange(n, dtype=np.int64))
        ones = _pin(np.ones(n, dtype=np.int64))
        table = kernel._P7Table(dict(x=x, y=starts, sizes=ones, starts=starts, cell=ones, owner=ones))
        return lambda: kernel.p7_signed_areas(table)

    _scaling(make, 131072)
