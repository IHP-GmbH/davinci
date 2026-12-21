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
"""The timing guards of ``testing/unit/test_py2cpp_full_py011.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci.layer import Layer

from test_py2cpp_full_py010_scaling import column_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
import test_py2cpp_full_py011 as unit  # noqa: E402

pytestmark = unit.pytestmark


def test_ring_projection_scaling():
    def command(n):
        x = np.arange(n, dtype="i4")
        owner = Layer.from_vertices(1, 0, x, x, np.full(n//4, 4, "u4"), layout=Registry())
        ref = owner.select(np.arange(0, n//4, 2, dtype="i8"))
        return ref._host_row_vertices
    column_scaling(command, 65536)


def test_promotion_scaling():
    def command(n):
        x = np.arange(n, dtype="i4")
        layer = Layer.from_vertices(1, 0, x, x, [n], layout=Registry())
        layer.layout.coord_width = "int64"
        return layer._at_run_width

    column_scaling(command, 65536, fresh=True)
