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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy39.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy39 as unit  # noqa: E402

KEY = unit.KEY
_box = unit._box
_columns = unit._columns
_cpu = unit._cpu
_layout = unit._layout
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["projection", "wide windows", "narrow windows"])
def test_tenfold_native_work(tmp_path, operation):
    core, variant = _layout(tmp_path / "scaling.gds")

    def prepare(n):
        if operation == "projection":
            rows = np.arange(n * 4, dtype=np.int64).reshape(n, 4)
            owners = np.full(n, variant, dtype=np.int64)
            return lambda: _kernel.port_p2_project_edges(core, rows, owners, key=KEY)
        coords = np.arange(4 * n, dtype=np.int32 if operation == "narrow windows" else np.int64)
        starts = np.arange(0, 4 * n, 4, dtype=np.int64)
        sizes = np.full(n, 4, dtype=np.int64)
        return lambda: _kernel.port_p2_window_rings(coords, coords, starts, sizes, owned=True)

    assert_scaling(prepare, 5000)


@pytest.mark.parametrize("operation", ["membership", "selected", "first", "positions", "constant", "cutters"])
def test_tenfold_retained_columns(operation):
    def prepare(n):
        if operation == "positions":
            return lambda: _kernel.port_p2_positions(n, owned=True)
        if operation == "constant":
            return lambda: _kernel.port_p2_constant(n, 31, owned=True)
        if operation == "membership":
            values = np.arange(n, dtype="i8")
            return lambda: _kernel.port_p2_membership_positions(values, values[::8], owned=True)
        stream = _columns([_box(8 * i) for i in range(n)])
        source = _kernel.Region.from_rings(KEY, *stream, merge=False)
        if operation == "first":
            merged, groups = _kernel.port_p2_merge_groups(source)
            return lambda: _kernel.port_p2_merge_members(source, merged, groups, owned=True)
        if operation == "selected":
            picked = source.select(np.arange(0, n, 2))
            return lambda: _kernel.port_p2_selected_rows(source, picked, owned=True)
        material = _kernel.Region.from_rings(KEY, *stream, merge=True)
        return lambda: _kernel.port_p2_clip_cutters(stream, material)

    if operation == "first":
        assert_access_scaling(prepare, 2000)
    else:
        assert_scaling(prepare, 10000 if operation in ("membership", "positions", "constant") else 200)
