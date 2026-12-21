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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy43.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel
from davinci.props import Props

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy43 as unit  # noqa: E402

PAIR = unit.PAIR
cpu_route = unit.cpu_route
pairs = unit.pairs
plan = unit.plan


PAIR_OPS = ("pair_length", "pair_angle_limit", "pair_angle", "pair_edges")


ROW_OPS = ("implicit", "raw_area", "edge_angle", "expression", "weighted_totals",
           "region_edge_relation", "payload_map", "deep_inside")


def scaling_call(operation, n):
    """Prepare both receiver and payload before timing one batched call."""
    if operation in PAIR_OPS:
        owner = pairs(np.resize(np.array(PAIR, np.int32), (n, 8)))
        return {"pair_length": lambda: _kernel.port_p3_pair_length(owner, 5, 5, True, False, False),
                "pair_angle_limit": lambda: _kernel.port_p3_pair_angle_limit(owner),
                "pair_angle": lambda: _kernel.port_p3_pair_angle(owner, (1, 0), (0, 1), *([False]*6)),
                "pair_edges": lambda: _kernel.port_p3_pair_edges(owner, 1)}[operation]
    indices = np.arange(n, dtype=np.int64)
    starts, sizes = indices*4, np.full(n, 4, np.int64)
    if operation == "implicit":
        return lambda: _kernel.port_p3_implicit(starts, sizes, starts)
    a = np.arange(n, dtype=np.int32) * 16
    x = (a[:, None] + np.array([0, 4, 4, 0], np.int32)).ravel()
    y = np.tile(np.array([0, 0, 4, 4], np.int32), n)
    if operation == "raw_area":
        return lambda: _kernel.port_p3_raw_area(x, y, sizes, starts)
    if operation == "deep_inside":
        # One containing rectangle for every subject, ordered independently by frame and position.
        outer = (a[:, None] + np.array([0, 8, 8, 0], np.int32)).ravel()
        xx = np.concatenate([x+1, outer])
        yy = np.concatenate([y+1, y*2])
        ss, ids = np.tile(sizes, 2), np.concatenate([indices, indices+n])
        frames = np.zeros(2*n, np.int32)
        return lambda: _kernel.port_p3_deep_inside(xx, yy, ss, frames, ids, n)
    if operation in ("edge_angle", "region_edge_relation"):
        edges = _kernel.Edges.from_rows(1, np.column_stack((a-1, np.ones(n, np.int32), a+5, np.ones(n, np.int32))))
        if operation == "edge_angle":
            return lambda: _kernel.port_p3_edge_angle(edges, (1, 0), (1, 0), exact=True)
    polygons = _kernel.Region.from_rings(1, x, y, sizes, merge=False)
    if operation == "region_edge_relation":
        return lambda: _kernel.port_p3_region_edge_relation(polygons, edges)
    if operation == "weighted_totals":
        owners, p = indices % 4, plan()
        return lambda: _kernel.port_p3_weighted_totals(polygons, owners, p)
    properties = Props(n)
    properties.put("v", indices)
    if operation == "payload_map":
        return lambda: _kernel.port_p3_payload_map(polygons, polygons, properties, indices)
    code = [("name", "v", 0, []), ("num", "", n/2, []), ("bin", ">", 0, [0, 1])]
    return lambda: _kernel.port_p3_expression(polygons, code, 2, properties, 1)


@pytest.mark.parametrize("operation", PAIR_OPS + ROW_OPS)
def test_tenfold_growth(operation):
    size = 512 if operation in ("deep_inside", "region_edge_relation", "payload_map") else 4096
    assert_scaling(lambda n: scaling_call(operation, n), size)
