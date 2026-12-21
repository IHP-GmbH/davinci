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
"""The timing guards of ``testing/unit/test_wave_c_cluster_team.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
import time

import numpy as np
import pytest
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_cluster_team as unit  # noqa: E402

KEY = unit.KEY
_rings = unit._rings
_stream = unit._stream


@pytest.mark.performance
def test_small_merges_do_not_pay_a_thread_team():
    """A 16-ring merge at twelve threads costs at most three times its one-thread time (it was over six)."""
    x, y, sizes = _stream(_rings(16), np.int64)

    def per_merge(threads):
        before = _kernel.max_threads()
        _kernel.set_threads(threads)
        try:
            best = float("inf")
            for _ in range(3):  # loop-ok: three timing rounds
                start = time.perf_counter()
                for _ in range(2000):  # loop-ok: the measured repeats
                    _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)
                best = min(best, (time.perf_counter() - start) / 2000)
            return best
        finally:
            _kernel.set_threads(before)

    assert per_merge(12) <= 3 * per_merge(1)
