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
"""The timing guards of ``testing/unit/test_py2cpp_full_py012.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.layer import Layer

from test_py2cpp_full_py010_scaling import column_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
import test_py2cpp_full_py012 as unit  # noqa: E402

_ref = unit._ref
pytestmark = unit.pytestmark


@pytest.mark.parametrize("pairs", [False, True])
def test_projection_scaling(pairs):
    def command(n):
        if pairs:
            x = np.arange(n, dtype="i4")
            payload = _kernel.PairRows.from_array(EdgePairArray(*([x] * 8)))
            base = Layer("edge_pair", 1, 0, edge_pair_array=payload, layout=Registry())
            ref = _ref(base, np.arange(0, n, 2))
            return lambda: ref.edge_pair_array
        counts = np.tile(np.array([0, 2], "i8"), n//2)
        x = np.arange(n, dtype="i4")
        layer = Layer.from_vertices(1, 0, x, x, counts)
        return lambda: layer.rows_with_vertices(at_least=1)

    column_scaling(command, 65536)
