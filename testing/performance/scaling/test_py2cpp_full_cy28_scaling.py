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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy28.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy28 as unit  # noqa: E402

_cpu = unit._cpu
_hier = unit._hier
pytestmark = unit.pytestmark


def _scale(name, n):
    x = (np.arange(n, dtype=np.int32)[:, None] * 8 + np.array([0, 0, 4, 4], np.int32)).ravel()
    y = np.tile(np.array([0, 4, 4, 0], dtype=np.int32), n)
    sizes = np.full(n, 4, np.uint32)
    if name == "winding":
        return lambda: kernel.strange_polygon_check(x, y, sizes)
    if name == "scanner":
        cols = x, y, x, y
        owner = np.repeat(np.arange(n, dtype=np.int64), 4)
        ids = np.arange(len(x), dtype=np.int64)
        layer = np.zeros(len(x), np.int32)
        return lambda: kernel.rect_filter_keep(cols, cols, owner, layer, 4, ids)
    rows = dict(x=x, y=y, sizes=sizes, cell=np.zeros(n, np.int32))
    hier = _hier()
    if name == "build":
        return lambda: kernel.HierMerge(hier, rows, 0, threads=1)
    merge = kernel.HierMerge(hier, rows, 0, threads=1)
    return getattr(merge, name)


@pytest.mark.parametrize("name,n", [("build", 1024), ("merged", 2048), ("marks", 4096), ("flat_view", 4096),
                                    ("winding", 20000), ("scanner", 4096)])
def test_tenfold_geometry_and_export_work(name, n):
    guard = assert_access_scaling if name in ("merged", "marks") else assert_scaling
    guard(lambda size: _scale(name, size), n)
