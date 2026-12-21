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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy33.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from collections import deque

import numpy as np
import pytest
from davinci import _kernel
from davinci.arrays import EdgePairArray

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy33 as unit  # noqa: E402

_input = unit._input
cpu_route = unit.cpu_route


@pytest.mark.parametrize("operation", ["import", "snapshot", "coordinate", "symmetry", "join"])
def test_pair_primitive_scaling(operation):
    """Measure N and 10N rows separately for import, each export kind and typed join."""
    def prepare(count):
        col = np.arange(count, dtype=np.int32)
        data = _input(np.broadcast_to(col[:, None], (count, 8)), np.ones(count, np.uint8))
        if operation == "import":
            return lambda: _kernel.PairRows.from_array(data)
        owner = _kernel.PairRows.from_array(data)
        if operation == "snapshot":
            packed, _, _ = _kernel.port_p4_distance_filter(owner, 0, -1, False, owned=True)
            assert len(packed) == count
            facade = EdgePairArray._from_native(packed)
            return lambda: _kernel.PairRows.from_array(facade)
        if operation == "join":
            return lambda: owner.join(owner)
        # Retain the preceding export while its replacement is allocated.
        outputs = deque(maxlen=1)
        field = "b_y2" if operation == "coordinate" else "symmetric"
        return lambda: outputs.append(getattr(owner, field))

    assert_scaling(prepare, 8192)
