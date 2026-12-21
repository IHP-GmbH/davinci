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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy19.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from math import isqrt

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy19 as unit  # noqa: E402

KEY = unit.KEY
cpu = unit.cpu


def scaling(prepare, n, constant=False, max_rows=None):
    assert_scaling(prepare, n, constant=constant, max_size=max_rows)


@pytest.mark.parametrize("op", ["build", "export", "select", "positions", "length", "self", "two"])
def test_edge_scaling(op):
    def prepare(n):
        x = np.arange(n, dtype=np.int32) * 32
        rows = np.column_stack((x, x, x + 8, x))
        if op in ("self", "two"):
            # A lattice spreads the edges evenly: one edge per grid cell at every n. The diagonal above
            # packs about sqrt(n) edges into each occupied cell, which is the uniform grid's worst case.
            side = isqrt(max(n - 1, 0)) + 1
            index = np.arange(n, dtype=np.int32)
            x, y = (index % side) * 32, (index // side) * 32
            rows = np.column_stack((x, y, x + 8, y))
        if op == "build":
            # Foreign integer rows take the ordinary parser and the checked narrowing pass.
            rows = [(0, 2, 3, 4)] * n
            return lambda: kernel.Edges.from_rows(KEY, rows)
        owner = kernel.Edges.from_rows(KEY, rows)
        ids = np.arange(0, n, 2, dtype=np.int64)
        if op == "select":
            selected = ids.tolist()
            return lambda: owner.select(selected)
        subset = owner.select(ids)
        return {"export": owner.rows,
                "positions": lambda: owner.rows_of(subset),
                "length": lambda: owner.length_rows(0, None, False, False),
                "self": lambda: owner.self_pairs("empty", 1, False, "projection", 90., "never", 0, -1, False, False),
                "two": lambda: owner.two_layer_pairs(subset, "empty", "empty", 1, False, "projection",
                                                     90., "never", 0, -1, False, False)}[op]
    scaling(prepare, 2048 if op in ("self", "two") else 64_000, max_rows=1_280_000 if op in ("build", "select") else None)
