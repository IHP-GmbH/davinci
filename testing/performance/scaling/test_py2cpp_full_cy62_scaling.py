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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy62.py``, moved here: performance, not correctness.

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

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy62 as unit  # noqa: E402

_seed_args = unit._seed_args
cpu = unit.cpu
pytestmark = unit.pytestmark


def _timed_call(op, n):
    col = np.arange(n, dtype=np.int32)
    sizes = np.ones(n, np.uint32)
    if op == "column":
        return lambda: _kernel.facade_column(col, "float64", col[::-1])
    if op == "byte_order":
        swapped = col.astype(col.dtype.newbyteorder("S"))[::-1]
        return lambda: _kernel.facade_column(swapped)
    if op == "sequence":
        return lambda: _kernel.facade_sequence(n, "int32", -12, True)
    if op == "offsets":
        return lambda: _kernel.facade_offsets(sizes)
    if op == "reduce":
        return lambda: _kernel.facade_reduce(col, True)
    if op == "fits":
        return lambda: _kernel.facade_fits(col, "int32")
    if op == "polygon_facts":
        return lambda: _kernel.facade_polygon_facts(col, col, sizes)
    boxes, variants = _seed_args(n, col)
    return lambda: _kernel.facade_cell_box_seed(boxes, variants)


@pytest.mark.parametrize("op", ["column", "byte_order", "sequence", "offsets", "reduce", "fits",
                                "polygon_facts", "cell_box_seed"])
def test_n_vs_ten_n(op):
    assert_scaling(lambda n: _timed_call(op, n), 4096)


def test_extent_snapshot_and_sweep_scale_with_cells(tmp_path):
    from davinci.layout import Layout

    def timed(n):
        ring = gds.boundary(1, 0, [(0, 0), (0, 5), (7, 5), (7, 0)])
        leaves = b"".join(gds.structure(f"C{i}", ring) for i in range(n))
        refs = b"".join(gds.sref(f"C{i}", i, 0) for i in range(n))
        path = tmp_path / f"extent_{n}.gds"
        path.write_bytes(gds.library(leaves + gds.structure("TOP", refs)))
        layout = Layout(str(path))
        assert layout._extent_from_cell_boxes() == (0, 0, n + 6, 5)
        return layout._extent_from_cell_boxes

    assert_scaling(timed, 128)
