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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy24.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy24 as unit  # noqa: E402

_bent_args = unit._bent_args
_plan = unit._plan
cpu = unit.cpu
pytestmark = unit.pytestmark


def _scale_call(kernel, n):
    if kernel == "resolve":
        plan = _plan()
        plan["vq"] = np.zeros(n, np.int16)
        plan["vm"] = np.zeros(n, np.bool_)
        rows = dict(x=np.arange(n, dtype=">i4"), y=np.zeros(n, np.float64), sizes=np.ones(n, np.bool_),
                    starts=np.arange(n, dtype=np.int64), cell=np.zeros(n, np.uint32))
        return lambda: _kernel.resolve_rows(plan, rows, [], [], [], 1)
    # Every edge is a valid placement of the same empty leaf. This isolates
    # placement-column casts, mirror normalization and dispatch from clipping.
    args = _bent_args()
    args[5:12] = [np.zeros(n, np.int16), np.ones(n, np.int32), np.full(n, 37, np.float32),
                  np.ones(n, np.float64), np.full(n, 256, ">u2"), np.arange(n, dtype=np.int32),
                  np.zeros(n, np.int32)]
    return lambda: _kernel.bent_merge(*args)


@pytest.mark.parametrize("kernel", ["resolve", "bent"])
def test_hierarchy_column_scaling(kernel):
    assert_scaling(lambda n: _scale_call(kernel, n), 10000)
