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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy57.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy57 as unit  # noqa: E402

_cpu = unit._cpu
_pin = unit._pin
pytestmark = unit.pytestmark


_scaling = assert_scaling


def test_scaling_gather():
    table = dict(x=[0, 1], y=[1, 0], sizes=[2], starts=[0], cell=[0], owner=[-1])
    pins = {k: _pin(np.array(v, np.int64)) for k, v in table.items()}

    def make(n):
        rows = _pin(np.zeros(n, np.int64))
        return lambda: kernel.p7_gather(pins, rows, _native=True)

    _scaling(make, 65536)


def test_scaling_packed_ring_halves():
    def make(n):
        boxes = _pin(np.zeros(4*n, np.int32))
        return lambda: kernel.p7_box_rings(boxes, _native=True)

    _scaling(make, 32768)
