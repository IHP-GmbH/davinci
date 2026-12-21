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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy44.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy44 as unit  # noqa: E402

BUDGET = unit.BUDGET
I64 = unit.I64
SINGLE = unit.SINGLE
_columns = unit._columns
_edge_input = unit._edge_input
_plan = unit._plan
cpu_route = unit.cpu_route


def _scaling_call(name, n):
    """Allocate operands before timing, including the placement columns for plan admission."""
    plan = _plan()
    owners = np.full(n, 2, dtype=I64)
    if name == "plan":
        plan.update({key: np.repeat(plan[key], n) for key in SINGLE})
        return lambda: _kernel.port_p4_row_net_frames(plan, _columns([]), [], [])
    if name == "edges":
        edges = _edge_input(np.zeros((n, 4), dtype=np.int32), np.int32)
        selected = np.arange(n, dtype=I64)
        return lambda: _kernel.port_p4_project_edges(plan, edges, owners, selected, BUDGET)
    columns = (np.ones(n, dtype=np.int32), np.ones(n, dtype=I64), np.ones(n, dtype=np.uint32), owners)
    labels = np.arange(n, dtype=I64)
    if name == "scope":
        return lambda: _kernel.port_p4_local_scope(plan, columns, labels, columns, labels)
    if name == "frames":
        return lambda: _kernel.port_p4_row_net_frames(plan, columns, labels, owners, columns, labels)
    return lambda: _kernel.port_p4_local_net_rings(plan, columns, labels, owners, BUDGET)


@pytest.mark.parametrize("name", ["plan", "edges", "scope", "frames", "rings"])
def test_scaling(name):
    """A tenfold increase in placements or rows must cost far less than quadratic growth."""
    before = _kernel.max_threads()
    try:
        _kernel.set_threads(min(2, before))
        assert_scaling(lambda n: _scaling_call(name, n), 3000)
    finally:
        _kernel.set_threads(before)
