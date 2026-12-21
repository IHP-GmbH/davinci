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
"""The timing guards of ``testing/unit/test_py2cpp_full_py034.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppcmds as cmds, cpproute as route
from davinci.layer import Layer

from test_py2cpp_full_py030_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_cmd_edges import RegistryLayout  # noqa: E402
from test_py2cpp_full_py030 import box  # noqa: E402
from test_py2cpp_full_py033 import region  # noqa: E402
import test_py2cpp_full_py034 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def _flat_boxes(n):
    x = (np.arange(n, dtype=np.int32)[:, None] * 8 + np.array([0, 0, 5, 5], np.int32)).ravel()
    y = np.tile(np.array([0, 5, 5, 0], np.int32), n)
    source = Layer.from_vertices(1, 0, x, y, np.full(n, 4, dtype=np.int64), layout=RegistryLayout())
    source._register(source._layout.store, is_original=True)
    return route.CppLayer.adopt(source)


def test_reach_and_pending_admission_scaling():
    def reach(n):
        # No hits. The split checks all flat ring boxes and produces an empty region.
        layer = _flat_boxes(n)
        partner = region([box(-9)])
        return lambda: layer._cpp_reached_part(layer, partner)

    def pending(n):
        layer = _flat_boxes(n)
        return lambda: cmds._pending_rows(layer)
    scaling(reach, 32_000)
    scaling(pending, 32_000)
