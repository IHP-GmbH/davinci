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
"""The timing guards of ``testing/unit/test_py2cpp_full_py120.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py120 as unit  # noqa: E402

assert_same_answer = unit.assert_same_answer
pytestmark = unit.pytestmark


def test_row_answer_scaling_is_linear_in_the_copies():
    def make(n):
        src = np.arange(n, dtype=np.int64)[::-1].copy()
        dense = np.arange(n, dtype=np.int64) % 97
        got = _kernel.port_netstack_rows_and_forks(dense, [src], [n], [0, n], ())
        assert got is not None, "the one-call answer declined an ordinary input"
        return lambda: _kernel.port_netstack_rows_and_forks(dense, [src], [n], [0, n], ())

    assert_same_answer(np.arange(1000, dtype=np.int64) % 97, [np.arange(1000, dtype=np.int64)[::-1].copy()],
                       [1000], [0, 1000], ())
    assert_scaling(make, 1 << 21)


def test_cast_scaling_is_linear_in_the_rows():
    def make(n):
        rows = np.arange(n, dtype=np.int64)
        return lambda: _kernel.port_netstack_uint32(rows)

    assert_scaling(make, 1 << 22)
