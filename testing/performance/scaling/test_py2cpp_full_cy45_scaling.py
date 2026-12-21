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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy45.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from davinci import _kernel
from davinci.arrays import EdgePairArray

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy45 as unit  # noqa: E402

box = unit.box
cpu = unit.cpu
horizontal = unit.horizontal
plan = unit.plan
ring_columns = unit.ring_columns


def geometry_scaling_call(operation, n):
    rings = [box(40 * k, 0) for k in range(n)]
    x, y, sizes = ring_columns(rings)
    labels = np.arange(n, dtype=np.int64)
    if operation == "merge":
        return partial(_kernel.port_p4_merge_net_rings, 1, x, y, sizes, labels)
    if operation == "edge_expression":
        a = np.column_stack((x[2::4], y[2::4], x[3::4], y[3::4]))
        b = a[:, [2, 3, 0, 1]].copy()
        b[:, ::2] += 4
        edges = [_kernel.Edges.from_rows(k, row) for k, row in enumerate((a, b), 1)]
        return partial(_kernel.port_p4_edge_expression, *edges, plan(), 5, 4, False, False)
    left = _kernel.Region.from_rings(1, x, y, sizes)
    right = _kernel.Region.from_rings(2, x + 14, y, sizes)
    if operation == "pairs":
        return partial(_kernel.port_p4_net_pairs, left, right, plan("any", True), labels, labels, False)
    return partial(_kernel.port_p4_expression, left, right, plan(), 5, 4, False, False)


def column_scaling_call(operation, n):
    ids = np.arange(n, dtype=np.int64)
    zero = np.zeros(n, np.int64)
    if operation == "top":
        return partial(_kernel.port_p4_top_nets, ids, zero, 0)
    if operation == "singleton":
        return partial(_kernel.port_p4_singleton_nets, ids, zero, [1])
    if operation in ("filter", "owned_filter"):
        rows = _kernel.PairRows.from_array(EdgePairArray(*horizontal(ids % 7, np.int32).T))
        if operation == "owned_filter":
            return partial(_kernel.port_p4_distance_filter, rows, 1, 4, False, ids.astype(np.uint32), owned=True)
        return partial(_kernel.port_p4_distance_filter, rows, 1, 4, False, ids, {"rank": ids})
    coords = np.arange(n, dtype=np.int32)
    ones = np.ones(n, np.int64)
    owners = ids.astype(np.uint32)
    if operation == "net_columns":
        base = SimpleNamespace(polygon_array=SimpleNamespace(cell_trans_id=owners))
        layer = SimpleNamespace(_refbase=lambda: base, _index_ref=ids,
                                _host_row_vertices=lambda: (coords, coords, ones, ids))
        return partial(_kernel.port_p4_net_columns, layer)
    tree = SimpleNamespace(expand=lambda *args, **kwargs: (ones, coords, coords, ids))
    return partial(_kernel.port_p4_project_net_rings, tree, (coords, coords, ones, owners), ids, n * 100)


@pytest.mark.parametrize("operation,base,prepare", [
    ("merge", 128, geometry_scaling_call), ("pairs", 128, geometry_scaling_call),
    ("expression", 128, geometry_scaling_call), ("edge_expression", 128, geometry_scaling_call),
    ("top", 16384, column_scaling_call), ("singleton", 16384, column_scaling_call),
    ("net_columns", 16384, column_scaling_call), ("project", 16384, column_scaling_call),
    ("filter", 8192, column_scaling_call), ("owned_filter", 8192, column_scaling_call),
])
def test_batched_work_scales_with_rows(operation, base, prepare):
    assert_scaling(lambda n: prepare(operation, n), base)
