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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy56.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy56 as unit  # noqa: E402

_cpu = unit._cpu
pytestmark = unit.pytestmark


def _timing(name, n):
    values = np.arange(n, dtype=np.int64)
    short = np.full(n, 2, dtype=">i2")[::-1]
    mask = np.arange(n, dtype=np.uint8)[::-1]
    pin = kernel.facade_column(values, _native=True)
    if name == "take":
        return lambda: kernel.p7_take(pin, values[::-1], _native=True)
    if name == "choose":
        return lambda: kernel.p7_choose(pin, mask)
    if name == "count":
        return lambda: kernel.p7_row_count(values, values[::-1])
    if name == "starts":
        return lambda: kernel.p7_starts(short)
    if name == "boxes":
        boxes = short.reshape(-1, 4)
        return lambda: kernel.p7_box_rings(boxes)
    return lambda: kernel._p7_narrow(pin)


@pytest.mark.parametrize("name", ["starts", "take", "choose", "count", "boxes", "narrow"])
def test_tenfold_stored_row_columns(name):
    assert_scaling(lambda n: _timing(name, n), 4096)
