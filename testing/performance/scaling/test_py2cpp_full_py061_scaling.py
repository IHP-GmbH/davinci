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
"""The timing guards of ``testing/unit/test_py2cpp_full_py061.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppcmds as cmds, _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py061 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def grid(count, shift):
    side = int(count ** 0.5) + 1
    at = np.arange(count, dtype=np.int64)
    x0, y0 = (at % side) * 10 + shift, (at // side) * 10 + shift
    x = np.stack([x0, x0, x0 + 6, x0 + 6], axis=1).ravel()
    y = np.stack([y0, y0 + 6, y0 + 6, y0], axis=1).ravel()
    return _kernel.Region.from_rings(1, x, y, np.full(count, 4, dtype=np.int64), merge=True)


def test_the_boolean_of_scales_linearly():
    def prepare(n):
        mine, theirs = grid(n, 0), grid(n, 3)
        return lambda: cmds._boolean_of(mine, theirs, "or")

    assert_scaling(prepare, 2000)
