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
"""The timing guards of ``testing/unit/test_py2cpp_full_py010.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci.arrays import EdgeArray, EdgePairArray
from davinci.layer import Layer

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
from test_py2cpp_full_py007 import polygon_owner  # noqa: E402
import test_py2cpp_full_py010 as unit  # noqa: E402

pytestmark = unit.pytestmark


def column_scaling(command, n, *, fresh=False, constant=False):
    assert_scaling(command, n, fresh=fresh, constant=constant)


def test_fact_scaling():
    def command(n):
        x = np.arange(n, dtype="i4")
        s = np.full(n // 4, 4, "u4")
        layer = Layer.from_vertices(1, 0, x, x, s, layout=Registry())

        def derive():
            layer._build_polygon_facts()
            return layer.polygon_array.ortho
        return derive

    column_scaling(command, 32768)


@pytest.mark.parametrize("pairs", [False, True])
def test_held_tables_scale_by_field_count(pairs):
    def command(n):
        x = np.arange(n, dtype="i4")
        source = polygon_owner()
        if pairs:
            table = EdgePairArray(*([x] * 8))
            return lambda: Layer.from_edge_pairs(source, table)
        table = EdgeArray(np.arange(n, dtype="i8"), *([x] * 4))
        return lambda: Layer.from_edge_array(source, table)

    column_scaling(command, 16384, constant=True)
