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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp02.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

import numpy as np
from davinci import _kernel
from davinci.arrays import PolygonArray

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_sp02 as unit  # noqa: E402

pytestmark = unit.pytestmark
rings = unit.rings


def test_scaling_with_rows():
    """Settling one deferred pass costs time linear in the rows, not quadratic.

    Each settle consumes its array, so every timed call gets a deferred array of its own.
    """
    def prepare(count):
        x, y, sizes, _, _ = rings([4], seed=1)
        x, y = np.tile(x, count), np.tile(y, count)
        sizes = np.full(count, 4, dtype=np.int64)
        ctid = np.zeros(count, dtype=np.uint32)
        counts = sizes.astype(np.uint32)
        box = PolygonArray(ctid, counts)
        box.defer_facts(partial(_kernel.facade_polygon_facts, x, y, sizes))

        def settle():
            ortho = box.ortho
            assert box.ring.shape[0] == count
            return ortho
        return settle

    assert_scaling(prepare, 100_000, fresh=True)
