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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy30.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel
from davinci.arrays import EdgePairArray

from test_py2cpp_full_cy29_scaling import assert_frame_scaling
from test_py2cpp_full_cy29_scaling import separated_rows

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy29 import frame_plan  # noqa: E402
import test_py2cpp_full_cy30 as unit  # noqa: E402

NAMES = unit.NAMES
_cpu = unit._cpu
_measure_layer = unit._measure_layer
_options = unit._options
pytestmark = unit.pytestmark


@pytest.mark.parametrize("command", ["join", "distance", "halo", "real_copy"])
def test_column_scaling(command):
    def prepare(n):
        if command == "join":
            col = np.arange(n, dtype=np.int32)
            side = EdgePairArray(*(col for _ in NAMES))
            return lambda: kernel.join_check_pairs(side, side, True, _native=True)
        plan, spec, rows = frame_plan(), _options(), separated_rows(n)
        if command == "real_copy":
            layer = _measure_layer(rows)
            return lambda: kernel.port_p4_measure(layer, "bbox.width")
        if command == "distance":
            return lambda: kernel.regular_distance(plan, rows, None, spec, 1, 7, _native=True)
        return lambda: kernel.retained_halo(plan, *rows, 0, True, _native=True)
    assert_frame_scaling(prepare, 4096 if command == "join" else 512)
