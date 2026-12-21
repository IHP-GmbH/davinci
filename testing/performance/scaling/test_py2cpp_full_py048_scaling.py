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
"""The timing guards of ``testing/unit/test_py2cpp_full_py048.py``, moved here: performance, not correctness.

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

from test_port_p7_rows import _audit  # noqa: E402
import test_py2cpp_full_py048 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def fixture(n):
    """``n`` disjoint rectangles of one cell and one loose box on each."""
    left = np.arange(n, dtype=np.int64) * 10
    boxes = np.stack([left, np.zeros(n, np.int64), left + 4, np.full(n, 4, np.int64)], axis=1)
    audit, native = _audit(boxes)
    rows = np.arange(n, dtype=np.int64)
    audit.placed_rows_touching(boxes[:1])  # the placement index is built once, outside the clock
    return lambda: _kernel.hier_touch_exceeds(audit, native, rows, boxes, 0, 1 << 40)


def test_touch_budget_scales_linearly():
    assert_scaling(fixture, 2000)
