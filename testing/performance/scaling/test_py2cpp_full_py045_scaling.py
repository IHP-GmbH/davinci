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
"""The timing guards of ``testing/unit/test_py2cpp_full_py045.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cpphier as hier

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy25 import _columns, _placements  # noqa: E402
from test_py2cpp_full_py042 import rectangle  # noqa: E402
import test_py2cpp_full_py045 as unit  # noqa: E402

base = unit.base
cpu = unit.cpu
plan = unit.plan
pytestmark = unit.pytestmark


check_scaling = assert_scaling


def test_gather_scaling():
    source = base([rectangle()], np.int32)

    def prepare(n):
        rows = np.zeros(n, np.int64)
        return lambda: hier._gather_rows(source, rows, rows)
    check_scaling(prepare, 48_000)


def test_pass_scaling():
    rows = _columns([rectangle(), rectangle(12, 0, 22, 5)], cell=1)
    empty, args = _columns([]), plan(3)

    def prepare(n):
        h = _placements(np.arange(n) * 100)
        return lambda: hier._run_pass("space", h, rows, empty, args, _native=True)
    check_scaling(prepare, 256)
