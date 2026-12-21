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
"""The timing guards of ``testing/unit/test_py2cpp_full_py039.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file.
"""

import os
import sys
import weakref

from davinci import _cppheld as held
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py038 import Read  # noqa: E402


def _release(count):
    """One ``release_lent_regions`` over ``count`` lent records; it empties the cache, so each call needs its own."""
    read, lent = Read(0), object()
    ref = weakref.ref(read)
    cache = _kernel._ReadCache(held.__dict__)
    for key in range(count):
        cache.put(key, ref, 1, lent)

    def release():
        released = cache.release_lent_regions()
        assert released == count and cache.keys() == []
        return released
    return release


def test_release_lent_regions_scales_linearly():
    """N lent records released by one call: the time per record stays flat."""
    assert_scaling(_release, 100_000, fresh=True)
