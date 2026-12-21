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
"""The timing guards of ``testing/unit/test_py2cpp_full_py089.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py089 as unit  # noqa: E402

cpu = unit.cpu
packed_layer = unit.packed_layer
pytestmark = unit.pytestmark
tables = unit.tables


def test_appended_pairs_scaling():
    def prepare(n):
        first, second = tables(n, 21)
        layer = packed_layer(*tables(n, 22))
        array = layer.edge_pair_array
        return lambda: _kernel.distance_appended_pairs(first, second, array)

    assert_scaling(prepare, 64000)


def test_owned_pairs_scaling():
    def prepare(n):
        layer = packed_layer(*tables(n, 23, 0, 1000))
        array = layer.edge_pair_array
        return lambda: _kernel.distance_owned_pairs(array, (0, 0, 1000, 1000))

    assert_scaling(prepare, 64000)
