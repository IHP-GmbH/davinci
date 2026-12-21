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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy38.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import copy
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

import test_py2cpp_full_cy38 as unit  # noqa: E402

_cpu = unit._cpu
boxes = unit.boxes
layout = unit.layout
pytestmark = unit.pytestmark


@pytest.mark.parametrize("command", ["windows", "edges", "compose", "join", "project"])
def test_row_commands_scale(tmp_path, command):
    core, layer = layout(tmp_path)
    variant = int(layer.polygon_array.cell_trans_id[0])

    def prepare(n):
        x = np.arange(n, dtype=np.int32)
        ids = np.arange(n-1, -1, -1, dtype="i8")
        ones = np.ones(n, np.int16)
        if command == "windows":
            return lambda: _kernel.port_p2_check_windows(x, x, ones, x)
        if command == "edges":
            return lambda: _kernel.port_p2_edge_columns(x, x, x, x, owned=True)
        if command == "compose":
            return lambda: _kernel.port_p2_compose_rows(x, ids, owned=True)
        if command == "join":
            return lambda: _kernel.port_p2_join_column(x, ids, owned=True)
        packed = _kernel.port_p2_edge_columns(x, x, x, x, owned=True)
        owners = _kernel.facade_column(np.full(n, variant, "u4"), _native=True)
        return lambda: _kernel.port_p2_project_edges(core, packed, owners)

    assert_scaling(prepare, 8192)


@pytest.mark.parametrize("area", [False, True])
def test_property_copy_and_image_scaling(area):
    def prepare(n):
        region = boxes(n)
        values = np.arange(n)
        props = _kernel.P2Props(n)
        props.put("p", values)
        idx = values[::-1]
        tree = ("bin", ">", ("name", "v"), ("call", "value", [("name", "p")]))

        if area:
            tree = ("bin", "&&", tree, ("attr", ("name", "shape"), "area"))

        def call():
            cloned = copy.deepcopy(props)
            _kernel.port_p2_expression_rows(region, tree, cloned, {"v": values}, 1, original=idx, stored_rows=n)

        return call

    assert_scaling(prepare, 512)
