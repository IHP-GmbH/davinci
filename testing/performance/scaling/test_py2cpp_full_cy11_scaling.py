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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy11.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling
from test_py2cpp_full_scaling import assert_work_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy11 as unit  # noqa: E402

BOX = unit.BOX
_col = unit._col
_layout = unit._layout
pytestmark = unit.pytestmark


@contextmanager
def _tree_call(tmp_path, n, name):
    cell_operation = name in ("indices", "levels", "multiplicities", "reached", "profile", "neighbours")
    cells = [(f"C{i}", b"") for i in range(n if cell_operation else 1)]
    refs = b"".join(gds.sref(name, 0, 0) for name, _ in cells)
    db = _layout(tmp_path, [*cells, ("TOP", gds.boundary(1, 0, BOX) + refs)])
    owner = int(db.read_layer(1).polygon_array.cell_trans_id[0])
    tree = _core.PlacementTree(db)
    x, y = np.array(BOX, np.int32).T
    rows = 1 if cell_operation else n
    starts = np.zeros(rows, np.int64)
    sizes = np.full(rows, 4, np.int64)
    owners = np.zeros(rows, np.uint32)
    windows = np.broadcast_to(np.array([0, 0, 0, 0]), (rows, 4))
    keys = np.full(rows, 1 << 16, np.uint32)
    distances = np.zeros(rows, np.int64)
    yield {
        "projection_bytes": lambda: _core._check_projection(0., n, 4 * n, 4, {"budget": -1}),
        "parameters": lambda: tree.neighbour_checks(keys, distances, 0., .5),
        "areas": lambda: _core.native_ring_measures(x, y, starts, sizes),
        "weighted": lambda: _core.native_weighted_total(sizes, owners, [1.5]),
        "columns": lambda: _core._ring_columns(x, y, starts, sizes, owners, "project"),
        "windows": lambda: tree.project(x, y, [0], [4], [owner], windows=windows),
        "indices": tree.live_edges, "levels": tree.levels,
        "multiplicities": tree.multiplicity, "reached": tree.reached,
        "profile": lambda: tree.hier_profile(0., .5),
        "neighbours": lambda: tree.neighbour_checks([1 << 16], [0], 0., .5),
    }[name]


@pytest.mark.parametrize("name", [
    "projection_bytes", "parameters", "areas", "weighted", "columns", "windows", "indices",
    "levels", "multiplicities", "reached", "profile", "neighbours",
])
def test_tenfold_rows_and_cells(tmp_path, name):
    def prepare(n):
        return _tree_call(tmp_path, n, name)

    if name in ("projection_bytes", "columns"):
        assert_access_scaling(prepare, 400, constant=True)
    elif name in ("indices", "levels", "multiplicities", "reached"):
        assert_access_scaling(prepare, 1024)
    else:
        # A fresh tree measures a cold query and releases its cached profile after each call.
        assert_scaling(prepare, 400, fresh=name == "neighbours")
        if name in ("profile", "neighbours"):
            counters = ("rows_visited",) if name == "profile" else ("rows_visited", "box_pairs_tested")

            def profile(n):
                with prepare(n) as call:
                    return {key: call()[key] for key in counters}

            assert_work_scaling(profile, 100)


@contextmanager
def _pinned_cast_call(tmp_path, n, dtype):
    box = [(x - 8, y - 8) for x, y in BOX]
    db = _layout(tmp_path, [("TOP", gds.boundary(1, 0, box) * n)])
    layer = db.read_layer(1)
    pin = db._column_token(1, 0, "x")
    source = layer.x
    assert len(source) == len(box) * n
    external = np.zeros(len(source), dtype=dtype)
    cmd = partial(_core._ring_columns, external, pin, [], [], [], "project")
    _col(np.asarray(cmd()[1]), source.astype(dtype))
    yield cmd


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64, np.uint8, np.float64, np.bool_])
def test_native_input_conversions_scale(tmp_path, dtype):
    def prepare(n):
        return _pinned_cast_call(tmp_path, n, dtype)

    if dtype == np.int32:
        assert_access_scaling(prepare, 2048, constant=True)
    else:
        assert_scaling(prepare, 2048)
