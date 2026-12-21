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
"""The timing guards of ``testing/unit/test_py2cpp_full_py030.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppcmds as cmds, _kernel as kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py030 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


scaling = assert_scaling


def test_cover_scaling():
    def prepare(n):
        positions = np.arange(n, dtype=np.int64) * 3
        xs = (positions[:, None] + [0, 0, 1, 1]).ravel()
        ys = np.tile([0, 1, 1, 0], n).astype(np.int64)
        region = kernel.Region.from_rings(0, xs, ys, np.full(n, 4, np.int64), merge=False)
        return lambda: kernel._operand_near_cover(region, n, 4 * n)
    scaling(prepare, 4_000)


def test_checked_stream_scaling():
    from davinci.layer import Layer

    def prepare(n):
        coords = np.tile(np.array([0, 0, 1, 1], dtype=np.int32), n)
        layer = Layer.from_vertices(1, 0, coords, coords[::-1].copy(), np.full(n, 4, np.int64))
        return lambda: cmds._bridged_rows(layer, _native=True)
    scaling(prepare, 50_000)
