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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy15.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy15 as unit  # noqa: E402

HULL = unit.HULL
_columns = unit._columns
_open = unit._open
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["expand", "project"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_width_fill_scaling(tmp_path, dtype, operation):
    db, tree, ids, _ = _open(tmp_path, dtype)

    def prepare(n):
        args = _columns([("TOP", HULL)] * n, ids, dtype)
        if operation == "expand":
            return lambda: tree.expand(*args, with_source=True)
        return lambda: tree.project(*args, windows=[[0, 0, 6, 6]])

    assert_scaling(prepare, 1000)
