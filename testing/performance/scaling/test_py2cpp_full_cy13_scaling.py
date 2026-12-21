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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy13.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy13 as unit  # noqa: E402

OPS = unit.OPS
TRI = unit.TRI
_columns = unit._columns
_setup = unit._setup
pytestmark = unit.pytestmark


def _row_call(tree, cols, name):
    return {"patch": lambda: tree.check_partition(cols, None, 1),
            "own": lambda: tree.own_frame_cells(*cols),
            **{op: (lambda op=op: tree.scalar_reduce(*cols, op)) for op in OPS}}[name]


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("name", ["patch", "own", *OPS])
def test_tenfold_row_batches(tmp_path, width, name):
    db, tree, owners, _ = _setup(tmp_path, width)

    def prepare(n):
        # Every row is seeded. The patch has no quadratic neighbour growth.
        return _row_call(tree, _columns([("BENT", TRI)] * n, width, owners), name)

    assert_scaling(prepare, 160)
    assert db.cells.names
