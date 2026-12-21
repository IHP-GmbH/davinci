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
"""The timing guards of ``testing/unit/test_py2cpp_full_py085.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppchecks, _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py085 as unit  # noqa: E402

KEY = unit.KEY
cpu = unit.cpu
pytestmark = unit.pytestmark


def boxes_region(x0, y0, x1, y1):
    n = len(x0)
    xs = np.stack((x0, x0, x1, x1), axis=1).reshape(-1)
    ys = np.stack((y0, y1, y1, y0), axis=1).reshape(-1)
    return _kernel.Region.from_rings(KEY, xs, ys, np.full(n, 4, dtype=np.int64))


def scene(n):
    """N receiver boxes and one partner box beside every 64th: the same share of rows reached at any N."""
    at = 1000 * np.arange(n, dtype=np.int64)
    zero, side = np.zeros(n, dtype=np.int64), np.full(n, 100, dtype=np.int64)
    receiver = boxes_region(at, zero, at + 100, side)
    near = at[::64] + 150
    count = len(near)
    partner = boxes_region(near, np.zeros(count, dtype=np.int64), near + 100, np.full(count, 100, dtype=np.int64))
    return receiver, partner


def test_scaling_is_linear():
    def prepare(n):
        receiver, partner = scene(n)
        got = _cppchecks._near_partner(receiver, partner, 100, 100)
        assert got is not receiver and got.count() == -(-n // 64)
        return lambda: _cppchecks._near_partner(receiver, partner, 100, 100)

    assert_scaling(prepare, 8192)
