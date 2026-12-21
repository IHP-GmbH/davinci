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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy05.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _core
from davinci.arrays import EdgePairArray
from davinci.layer import Layer

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy05 as unit  # noqa: E402

HULL = unit.HULL
cpu = unit.cpu
design = unit.design
edges = unit.edges
packed_pairs = unit.packed_pairs
polygon = unit.polygon
pytestmark = unit.pytestmark
top_reference = unit.top_reference


def test_first_top_lookup_scaling(tmp_path):
    def prepare(n):
        path = tmp_path / f"tops{n}.gds"
        names = [f"LEAF{i}" for i in range(n)]
        leaves = b"".join(gds.structure(name, b"") for name in names)
        top = gds.structure("TOP", b"".join(gds.sref(name, 0, 0) for name in names))
        path.write_bytes(gds.library(leaves + top))
        core = _core.Layout(str(path))
        assert _core._top_cell_index(core) == top_reference(core)
        return lambda: _core._top_cell_index(core)

    assert_access_scaling(prepare, 1024)


@pytest.mark.parametrize("kind", ["polygon", "edge", "pair", "packed pair", "deep edge", "deep polygon"])
def test_report_preparation_scaling(tmp_path, kind):
    core = design(tmp_path, 2)
    read = core.read_layer(7, 1)

    def prepare(n):
        z = np.arange(n, dtype=np.int32)
        rows = np.arange(0, n, 2, dtype=np.int64)
        if kind == "polygon":
            layer = polygon(core, [HULL] * n)
            return lambda: _core._generated_polygon_report_arrays(layer, rows)
        if kind == "deep polygon":
            variants = np.full(n, read.polygon_array.cell_trans_id[0], np.uint32)
            layer = polygon(core, [HULL[:-1]] * n, variants=variants, deep=True)
            return lambda: _core._deep_report_source(layer, rows)
        if kind == "packed pair":
            layer = packed_pairs(core, n, False)
            return lambda: _core._generated_edge_pair_report_arrays(layer, rows)
        if kind == "pair":
            layer = Layer("edge_pair", 7, 1, layout=core, edge_pair_array=EdgePairArray(*([z] * 8)))
            return lambda: _core._generated_edge_pair_report_arrays(layer, rows)
        flat = polygon(core, [HULL]) if kind == "edge" else read
        variants = np.full(n, read.polygon_array.cell_trans_id[0], np.uint32) if kind == "deep edge" else None
        layer = edges(core, (np.zeros(n, np.int64), z, z, z, z), flat.lay_id, variants)
        if kind == "edge":
            return lambda: _core._generated_edge_report_arrays(layer, rows)
        return lambda: _core._deep_edge_report_source(layer, rows)

    assert_scaling(prepare, 2048)
