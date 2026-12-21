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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy63.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy63 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def _timed_command(name, n):
    a = np.arange(n, dtype=np.int64)
    one = np.ones(n, dtype=np.int32)
    mask = np.ones(n, dtype=bool)
    args = {
        "gather_rings": (a, a, one, a[::-1]), "local_boxes": (a, a, one, a, n),
        "graph_columns": (a, a, a), "graph_info": (a[1:], a[:-1], n, [0]),
        "scoped_rows": (mask, a, a), "matrix_info": (a, one, mask, a, n),
        "checked_rows": (a, n), "tops": (a, n), "name_rows": (["é"] * n, "é"),
        "max": (a,), "split_pairs": ([a] * 8, None, a, 2), "transform": (a, a),
        "round": (a, "i4", True, mask), "equal": (a, a),
    }[name]
    command = getattr(_kernel, "facade_" + name)
    return lambda: command(*args)


@pytest.mark.parametrize("name", ["gather_rings", "local_boxes", "graph_columns", "graph_info", "scoped_rows",
                                  "matrix_info", "checked_rows", "tops", "name_rows", "max", "split_pairs",
                                  "transform", "round", "equal"])
def test_column_scaling(name):
    assert_scaling(lambda n: _timed_command(name, n), 4096)


def test_packed_pair_selection_scaling():
    from davinci.arrays import EdgePairArray

    def prepare(n):
        coords = np.tile(np.array([0, 0, 5, 0, 5, 2, 0, 2], np.int32), (n, 1))
        packed, _, _ = _kernel.port_p4_distance_filter(EdgePairArray(*coords.T), 2, 3, False, owned=True)
        assert packed.size == n
        rows = np.arange(1, n, 2, dtype=np.int64)
        return lambda: _kernel._p8_packed_pair_edges(packed, rows, 0, gather=True)

    assert_scaling(prepare, 4_096)
