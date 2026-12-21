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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy29.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy29 as unit  # noqa: E402

SINGLE = unit.SINGLE
_cpu = unit._cpu
add_placements = unit.add_placements
frame_plan = unit.frame_plan
pytestmark = unit.pytestmark


def separated_rows(n):
    rows = np.arange(n, dtype=np.int32)[:, None]
    across = max(1, int(np.sqrt(n)))
    x = (24 * (rows % across) + np.array([0, 0, 10, 10], np.int32)).ravel()
    y = (24 * (rows // across) + np.array([0, 4, 4, 0], np.int32)).ravel()
    return (x, y, np.arange(n, dtype=np.int64) * 4,
            np.full(n, 4, np.uint32), np.zeros(n, np.int64))


assert_frame_scaling = assert_scaling


@pytest.mark.parametrize("command", ["width", "patch", "operand", "plan"])
def test_scaling(command):
    def prepare(n):
        if command == "width":
            x = np.arange(n, dtype=np.int64)
            return lambda: kernel.frame_run_width((x, x, ()), np.int32)
        plan = frame_plan()
        if command == "plan":
            add_placements(plan, SINGLE, np.ones(n, np.int16), np.ones(n, np.uint32), np.arange(n))
            plan["ct_mag"] = np.ones(n + 5)
            plan["ct_angle"] = np.zeros(n + 5)
            plan["ct_mirror"] = np.zeros(n + 5, bool)
            plan["cell_of"] = np.zeros(n + 5, np.int32)
            plan["cell_of"][1] = 1
            return lambda: kernel.retained_plan(plan, [1], _native=True)
        x, y, starts, sizes, owners = separated_rows(n)
        if command == "patch":
            return lambda: kernel.sized_frame_patch(0, x, y, sizes, -1, -1, 2, 9, _native=True)
        return lambda: kernel.regular_frame_operand(plan, x, y, starts, sizes, owners, 0, _native=True)
    assert_frame_scaling(prepare, {"width": 262144, "plan": 8192}.get(command, 512))
