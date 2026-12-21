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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy61.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_cy57_scaling import _scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy57 import _pin  # noqa: E402
import test_py2cpp_full_cy61 as unit  # noqa: E402

_cpu = unit._cpu
_region = unit._region
_ring = unit._ring
pytestmark = unit.pytestmark


def test_scale_unaligned_orientation():
    def make(n):
        x = np.ndarray(n, np.int32, buffer=bytearray(4*n+1), offset=1)
        x.fill(2)
        y = _pin(x.copy())
        start, size = _pin([0]), _pin([n])
        return lambda: kernel.p7_counter_clockwise(x, y, start, size, _native=True)

    _scaling(make, 524288)


@pytest.mark.parametrize("native", [False, True])
def test_scale_frame_owners_and_resolution(native):
    def make(n):
        x, y = _ring((0, 0, 3, 3))
        sizes, owners = np.zeros(n, np.uint32), np.zeros(n, np.int32)
        sizes[-1], owners[-1] = 4, 1
        args = tuple(map(_pin, (x, y, np.zeros(n, np.int64), sizes, owners, [0, 1], [0, 1])))
        return lambda: kernel.p7_resolve_frames(*args, 4, 100, _native=native)

    _scaling(make, 65536)


def test_scale_frame_merge_admission():
    def make(n):
        x, y = _ring((0, 0, 3, 3))
        rows = _pin(np.zeros(n, np.int32))
        args = tuple(map(_pin, (x, y, [0], [4], [1])))
        # All picks are admitted and reduced to one band before its span exceeds the limit.
        return lambda: kernel.p7_merge_frames(*args, rows, rows, 64, 1, _native=True)

    _scaling(make, 65536)


def test_scale_signed_region_admission():
    part = (_region((0, 0, 2, 2)), 1)
    _scaling(lambda n: (lambda terms=(part,)*n: kernel._P7SignedRegions(terms)), 65536)


def test_scale_signed_window_result():
    parts = kernel._P7SignedRegions([(_region((0, 0, 4, 4)), 1)])
    _scaling(lambda n: lambda: kernel.p7_signed_windows(parts, (0, 0), (n, 1), (4, 4), (4, 4), _native=True), 32768)
