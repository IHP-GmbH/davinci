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
"""The timing guards of ``testing/unit/test_py2cpp_full_py040.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file.
"""

import os
import sys
import weakref

from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py038 import Payload  # noqa: E402


class Setter:
    """An audit whose setter does nothing: eviction costs one call each."""
    part_region = None


def _evict(count):
    """One ``keep_region`` that releases ``count`` kept parts; it empties the book, so each call needs its own."""
    audit = Setter()
    ref = weakref.ref(audit)
    newest = Setter()
    book = _kernel._KeptParts()
    for key in range(count):
        book.put(key, ref, 1)

    def keep():
        book.keep_region(newest, Payload("new", 1, 0), lambda: 0)
        assert book.count() == 1
        return audit
    return keep


def test_eviction_scales_linearly_with_the_parts_released():
    """N parts released by one keep: the time per part stays flat."""
    assert_scaling(_evict, 100_000, fresh=True)
