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
"""The timing guards of ``testing/unit/test_py2cpp_full_py007.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci._hostforms import host_check_rings
from davinci.arrays import EdgePairArray
from davinci.cpproute import CppLayer
from davinci.layer import Layer

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
import test_py2cpp_full_py007 as unit  # noqa: E402

pytestmark = unit.pytestmark


linear_guard = assert_scaling


def test_host_window_scales():
    def command(n):
        rows = np.arange(n, dtype="i4")
        return lambda: host_check_rings(rows, n, "select")

    assert_scaling(command, 65536)


def test_pair_join_scales():
    def command(n):
        words = np.arange(n, dtype="i4")
        table = EdgePairArray(*(words for _ in range(8)))
        layout = Registry()
        left, right = [CppLayer.adopt(Layer("edge_pair", i, 0, edge_pair_array=table, layout=layout))
                       for i in (1, 2)]
        return lambda: left.join(right)

    assert_scaling(command, 32768, fresh=True)
