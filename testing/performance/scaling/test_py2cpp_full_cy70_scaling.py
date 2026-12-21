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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy70.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy70 as unit  # noqa: E402

_cpu = unit._cpu
pytestmark = unit.pytestmark


def _measure(n, name):
    x = (np.arange(n, dtype=np.int32)[:, None] * 8 + np.array([0, 4, 4, 0], np.int32)).ravel()
    stream = x, np.tile(np.array([0, 0, 4, 4], np.int32), n), np.full(n, 4, np.uint32)
    ids = np.arange(n, dtype=np.int32)
    if name == "split":
        return lambda: kernel.component_ring_split(*stream, ids, threads=1)
    return lambda: kernel.component_merged_totals(*stream, ids, n, True, threads=1)


@pytest.mark.parametrize("name,n", [("split", 24000), ("merge", 1024)])
def test_tenfold_split_and_merge(name, n):
    assert_scaling(lambda size: _measure(size, name), n)
