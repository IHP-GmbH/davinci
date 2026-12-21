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
"""The timing guards of ``testing/unit/test_py2cpp_full_sp10.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

import pytest
from davinci.writer import lyrdb_calibration as cal

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_sp10 as unit  # noqa: E402

isolated = unit.isolated
pytestmark = unit.pytestmark
write_ref = unit.write_ref


@pytest.mark.parametrize("op", ["key", "read", "write"])
def test_record_size_scaling(op):
    def fixture(n):
        key = ("x" * n,) if op == "key" else ("record",)
        record = {"threads": 1, "cap": 1, "payload": "y" * n}
        if op == "key":
            return partial(cal._cache_path, key)
        write_ref(key, record)
        return partial(cal._read_cache, key) if op == "read" else partial(cal._write_cache, key, record)

    assert_scaling(fixture, 1 << 20)


def test_process_lookup_scaling():
    def fixture(n):
        for i in range(n):
            write_ref((i,), {"threads": 1, "cap": 1})
            assert cal._cached((i,)) is not None
        return partial(cal._cached, (n - 1,))

    assert_access_scaling(fixture, 128, constant=True)


def test_clear_scaling():
    def fixture(n):
        for i in range(n):
            write_ref((i,), {"threads": 1, "cap": 1})
        return cal.clear_cache

    assert_scaling(fixture, 160, fresh=True)
