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
"""The timing guards of ``testing/unit/test_py2cpp_full_py031.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _cppcmds as cmds
from davinci.cpproute import CppLayer

from test_py2cpp_full_py030_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_cmd_edges import _source  # noqa: E402
from test_py2cpp_full_py030 import box  # noqa: E402
import test_py2cpp_full_py031 as unit  # noqa: E402

_polygon = unit._polygon
cpu = unit.cpu
pytestmark = unit.pytestmark


def test_pending_merge_scaling():
    like = _source([])

    def prepare(n):
        rows = _polygon([box(8 * i) for i in range(n)])
        return lambda: CppLayer.born("polygon", like, rows, merged=False)._cpp_region()
    scaling(prepare, 1_000)


@pytest.mark.parametrize("operation", ["join", "stitch", "windows"])
def test_operand_scaling(operation):
    like = _source([])

    def prepare(n):
        if operation == "windows":
            origins = np.arange(n, dtype=np.int64)
            return lambda: cmds._RegionMeasure(like, None).windows((origins, origins), (3, 4))
        handle = _polygon([box(i * 9) for i in range(n)])
        if operation == "stitch":
            return lambda: cmds._stitchable("join", handle)
        left = CppLayer.born("polygon", like, handle)
        return lambda: cmds._joined_view(left, left)
    scaling(prepare, 3_000)
