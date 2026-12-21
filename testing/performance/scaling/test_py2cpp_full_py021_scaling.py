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
"""The timing guards of ``testing/unit/test_py2cpp_full_py021.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _core, placement

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
from test_py2cpp_full_py020 import design  # noqa: E402
import test_py2cpp_full_py021 as unit  # noqa: E402

cpu = unit.cpu
drawing = unit.drawing
pytestmark = unit.pytestmark
stored_reference = unit.stored_reference


@pytest.mark.parametrize("operation", ["host", "stored_rings", "flatten"])
def test_host_kernel_scaling(tmp_path, operation):
    def prepare(n):
        core = design(tmp_path / "scale.gds", copies=n)
        layer = drawing(tmp_path / "rows.gds", n, 12)
        ref = layer.select(np.arange(0, layer.size, 2))

        def host():
            core.chosen_top_cells = [2]
            placement.host_plan(core)
            placement.host_cell_counts(core, [])

        return {"host": host, "stored_rings": lambda: placement._stored_rings(ref),
                "flatten": lambda: placement.native_flatten(layer, with_source=True)}[operation]

    assert_scaling(prepare, 250)


def test_resolved_rows_scaling(tmp_path):
    def prepare(n):
        path = tmp_path / "disjoint.gds"
        triangles = b"".join(gds.boundary(1, 0, [(i * 10, 0), (i * 10 + 3, 4), (i * 10 + 6, 0)])
                             for i in range(n))
        path.write_bytes(gds.library(gds.structure("LEAF", triangles) + gds.structure("TOP", gds.sref("LEAF", 4, 0))))
        layer = _core.Layout(str(path)).read_layer(1)
        tree = placement.layout_tree(layer._layout)
        raw = stored_reference(layer)
        once = placement._resolved_in_own_frames(tree, layer, *raw)
        assert len(once[3]) == n and once[-1].tolist() == [0] * n
        return lambda: placement._resolved_in_own_frames(tree, layer, *raw)

    assert_scaling(prepare, 100)
