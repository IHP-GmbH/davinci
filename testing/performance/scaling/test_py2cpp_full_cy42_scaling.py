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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy42.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy42 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def _timed_call(operation, n):
    rows = np.arange(n, dtype=np.int64)
    groups = (rows % 31).astype(np.int32)
    if operation == "constant":
        return lambda: _kernel.port_p3_constant(n, 4, _owned=True)
    if operation == "occurrence_ids":
        return lambda: _kernel.port_p3_occurrence_ids(groups, 31, _owned=True)
    if operation == "indexed_owners":
        offsets = np.arange(n + 1, dtype=np.int64)
        return lambda: _kernel.port_p3_indexed_owners(offsets, groups, rows[::-1], _owned=True)
    if operation == "matching":
        words = ["port", "pin"] * (n // 2)
        return lambda: _kernel.port_p3_matching(words, "pin", False, _owned=True)
    if operation == "gather":
        return lambda: _kernel.port_p3_gather(groups, rows, _owned=True)
    if operation == "gather_export":
        return lambda: _kernel.port_p3_gather(groups, rows)
    if operation == "points":
        return lambda: _kernel.port_p3_points(rows, groups, groups, rows, _owned=True)
    if operation == "boxes":
        return lambda: _kernel.port_p3_boxes(rows, groups, 3, _owned=True)
    if operation == "boxes32":
        return lambda: _kernel.port_p3_boxes(groups, groups, 3, _owned=True)
    return lambda: _kernel.port_p3_weighted_count(groups, rows[:31], rows[:31])


@pytest.mark.parametrize("operation", ["constant", "occurrence_ids", "indexed_owners", "matching",
                                       "gather", "gather_export", "points", "boxes", "boxes32", "weighted_count"])
def test_column_scaling(operation):
    assert_scaling(lambda n: _timed_call(operation, n), 16384)
