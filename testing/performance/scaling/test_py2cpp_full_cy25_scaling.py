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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy25.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy25 as unit  # noqa: E402

_box = unit._box
_columns = unit._columns
_cpu = unit._cpu
_placements = unit._placements
_two = unit._two
pytestmark = unit.pytestmark


def _timed(operation, n):
    """Space, enclosure and subtraction each emit O(n) placed copies of one local result."""
    offsets = np.arange(n) * 100
    h = _placements(offsets)
    subj = _columns([_box(2, 7, 18, 15)], cell=1)
    far = _columns([])
    if operation == "tops":
        h = _placements()
        h["tops"] = np.zeros(n * 200, ">i4")[::2]
        return lambda: _kernel.PlacementTable(h)
    if operation == "table":
        return lambda: _kernel.PlacementTable(h)
    if operation == "image":
        many = _columns([_box(i, 7, i + 12, 15) for i in offsets])
        return lambda: _kernel.ImageRegion(many["x"], many["y"], many["sizes"], threads=1)
    if operation == "build":
        return lambda: _two(h, subj, far)
    if operation == "space":
        subj = _columns([_box(2, 7, 18, 15), _box(20, 7, 36, 15)], cell=1)
        hp = _two(h, subj, far, partners=True)
        return lambda: hp.space(3, metric="projection")
    if operation == "enclosed":
        hp = _two(h, subj, _columns([_box(0, -9, 40, 33)], cell=1))
        return lambda: hp.enclosed(3, metric="projection")
    hp = _two(h, subj, far)
    return hp.not_rows if operation == "count" else hp.not_


@pytest.mark.parametrize("operation", ["tops", "table", "image", "build", "space", "enclosed", "count", "not"])
def test_tenfold_column_work(operation):
    assert_scaling(lambda n: _timed(operation, n), 96)
