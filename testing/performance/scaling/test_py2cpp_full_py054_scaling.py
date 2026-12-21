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
"""The timing guards of ``testing/unit/test_py2cpp_full_py054.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
from davinci import _kernel
from davinci.placement import host_plan

from test_py2cpp_full_py052_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as g  # noqa: E402
from test_py2cpp_full_py052 import box, cpu, layout  # noqa: E402, F401
import test_py2cpp_full_py054 as unit  # noqa: E402

pytestmark = unit.pytestmark


def test_resolution_scaling(tmp_path):
    source = layout(tmp_path, box(1, 0, 0, 4, 3), g.sref("LEAF", 0, 0)).core.read_layer(1)
    plan = dict(host_plan(source._layout))
    plan["vq"] = plan["vm"] = np.zeros(plan["n_ct"], np.uint8)

    def make(n):
        coords = np.arange(n, dtype=np.int32)
        offsets = np.arange(n + 1, dtype=np.int64)
        sizes = np.ones(n, np.uint32)
        variants = np.full(n, plan["ident"][plan["top"]], np.uint32)
        layer = SimpleNamespace(polygon_array=SimpleNamespace(cell_trans_id=variants),
                                _host_row_vertices=lambda: (coords, coords, sizes, offsets))
        return lambda: _kernel.frame_resolve_rows(layer, plan, ([], [], []), 1, True)

    scaling(make)
