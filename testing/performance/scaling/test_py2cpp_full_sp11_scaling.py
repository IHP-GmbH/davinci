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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp11.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

from davinci.writer import lyrdb_calibration as cal

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_sp11 as unit  # noqa: E402

isolated = unit.isolated
pytestmark = unit.pytestmark


def test_actual_formatter_item_scaling():
    assert_scaling(lambda n: partial(cal.measure_formatter, (1,), n), 8192)


def test_destination_write_scaling(tmp_path):
    assert_scaling(lambda n: partial(cal.measure_destination, tmp_path / "out", n, 0), 12 << 20)


def test_calibrate_miss_item_scaling(tmp_path):
    def fixture(n):
        cal.clear_cache()
        return partial(cal.calibrate, tmp_path / "out", 1, 1, n)

    assert_scaling(fixture, 8192, fresh=True)
