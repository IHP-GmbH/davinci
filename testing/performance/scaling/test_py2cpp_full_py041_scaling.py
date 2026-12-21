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
"""The timing guards of ``testing/unit/test_py2cpp_full_py041.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci import _kernel
from davinci import _port_p2_cmds as cuts

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py041 as unit  # noqa: E402

Cutters = unit.Cutters


def _release(count):
    """One keep that drops ``count`` records, as (the call, the book); the keep empties the book, so each call needs its own."""
    payload = Cutters("held", 1)
    book = _kernel._CutterBook()
    for key in range(count):
        book[key] = [None, payload, 1]
    entry = [None, None, 0]
    book[count] = entry
    counts = dict.fromkeys(cuts.CUTTER_COUNTS, 0)
    namespace = {"_cutter_budget": lambda: 1, "CUTTER_COUNTS": counts, "_CUTTERS": book}
    return lambda: _kernel._cache_keep_cutters(namespace, count, entry, Cutters("new", 1)), book


def test_release_scales_linearly_with_the_records_released():
    """N records released by one keep: the time per record stays flat."""
    keep, book = _release(1000)
    keep()
    assert sum(1 for record in book.values() if record[2]) == 1
    assert_scaling(lambda count: _release(count)[0], 100_000, fresh=True)
