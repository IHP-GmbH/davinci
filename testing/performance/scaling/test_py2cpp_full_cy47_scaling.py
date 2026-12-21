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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy47.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_cy46_scaling import assert_linear

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy47 as unit  # noqa: E402

cpu_route = unit.cpu_route
layer = unit.layer
separated = unit.separated


@pytest.mark.parametrize("operation", ["measure", "edge", "ring", "gather"])
def test_scaling(operation):
    def prepare(n):
        if operation == "edge":
            rows = np.tile(np.array([0, 0, 1, 0], np.int32), (n, 1))
            edges = _kernel.Edges.from_rows(0, rows)
            return lambda: _kernel.port_p4_edge_windows_rows(edges, 2)
        if operation == "gather":
            data = np.resize(np.array([None, "a"], object), n)
            pairs = _kernel.PairRows.from_array(separated(np.ones(n, np.int32)))
            ids = _kernel.facade_sequence(n, dtype="uint32", increment=True, _native=True)
            return lambda: _kernel.port_p4_distance_filter(pairs, 0, 2, False, ids, {"v": data})
        x = np.arange(n*3, dtype=np.int32)
        sizes = np.full(n, 3, dtype=np.int32)
        if operation == "ring":
            return lambda: _kernel.port_p4_ring_boxes(x, x, sizes)
        obj = layer(x, x, sizes, np.arange(n, dtype=np.int64)*3, 1)
        return lambda: _kernel.port_p4_measure(obj, "bbox.width")

    assert_linear(prepare, 32768)


def test_stable_compaction_scaling():
    def prepare(n):
        skipped = np.arange(n, dtype=np.uint8) & 3
        return lambda: _kernel.port_p4_kept(skipped, _native=True)

    assert_linear(prepare, 131072)
