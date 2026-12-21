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
"""The timing guards of ``testing/unit/test_py2cpp_full_py101.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppfilters as filters

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py048 import cpu  # noqa: E402, F401
import test_py2cpp_full_py101 as unit  # noqa: E402

pytestmark = unit.pytestmark


def squares(n):
    ring = np.array([[0, 0], [0, 5], [5, 5], [5, 0]], dtype=np.int64)
    base = np.repeat(np.arange(n, dtype=np.int64)[:, None] * 10, 4, axis=1).reshape(-1)
    return np.tile(ring[:, 0], n) + base, np.tile(ring[:, 1], n), np.full(n, 4, dtype=np.int64)


def test_square_rows_scale_linearly():
    # the shared judge (one thread, CPU time, N vs 10N vs 100N below 2**17 rows) rather than
    # wall time past the cache, where a memory step cannot be told from growth in work
    x, y, s = squares(64)
    assert filters.square_rows(x, y, s).all()

    def prepare(n):
        x, y, s = squares(n)
        return lambda: filters.square_rows(x, y, s)

    assert_scaling(prepare, 1 << 12)
