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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy49.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy49 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


GRAPH_OPERATIONS = (
    "components", "pairs_ptr", "group_csr", "segment", "dominators", "lca", "group_dominators",
    "combine_dominators", "interaction_groups", "sparse_graph", "graph_depth", "ring_starts",
    "take_rings", "ring_areas", "rows_and_forks", "first_ring_order",
)


def _scaling_call(name, n):
    # A star keeps ancestor walks bounded independently of the number of cells.
    nodes = np.arange(n, dtype=np.int32)
    parents = np.zeros(n, dtype=np.int64)
    depth = np.ones(n, dtype=np.int64)
    depth[0] = 0
    sizes = np.ones(n, dtype=np.uint8)
    ptr = np.arange(n + 1, dtype=np.int64)
    args = {
        "components": (nodes, parents, n, 0, False, True, 1),
        "pairs_ptr": (nodes, parents, n),
        "group_csr": (nodes, n),
        "segment": (ptr, nodes),
        "dominators": (parents[1:], nodes[1:], depth, 0),
        "lca": (nodes, nodes[::-1], parents, depth),
        "group_dominators": (ptr, nodes, parents, depth),
        "combine_dominators": (nodes, nodes, n, parents, depth),
        "interaction_groups": (nodes, parents, n),
        "sparse_graph": (nodes, parents, n),
        "graph_depth": (nodes[1:], parents[1:], n, [0]),
        "ring_starts": (sizes,),
        "take_rings": (nodes, nodes, sizes, nodes, 1),
        "ring_areas": (nodes, nodes, sizes, 1),
        "rows_and_forks": (parents, nodes, n),
        "first_ring_order": (nodes, nodes, n),
    }
    return partial(getattr(_kernel, "port_p5_" + name), *args[name], _retain=True)


@pytest.mark.parametrize("name", GRAPH_OPERATIONS)
def test_graph_column_scaling(name):
    assert_scaling(lambda n: _scaling_call(name, n), 5000)
