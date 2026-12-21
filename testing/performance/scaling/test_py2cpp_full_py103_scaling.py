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
"""The timing guards of ``testing/unit/test_py2cpp_full_py103.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py048 import cpu  # noqa: E402, F401
import test_py2cpp_full_py103 as unit  # noqa: E402

lent_regions_released = unit.lent_regions_released
pytestmark = unit.pytestmark


def ring_stream(n):
    x = np.arange(4 * n, dtype=np.int64) % 1000
    return x, x[::-1].copy(), np.full(n, 4, dtype=np.int64)


def test_ring_boundary_edges_scale_linearly():
    # the shared judge (one thread, CPU time, N vs 10N vs 100N below 2**17 rings) rather than
    # wall time past the cache, where a memory step cannot be told from growth in work
    def prepare(n):
        stream = ring_stream(n)
        return lambda: _kernel.selection_ring_boundary_edges(*stream, True)

    assert_scaling(prepare, 1 << 12)
