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
"""The timing guards of ``testing/unit/test_py2cpp_full_py038.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
import weakref

from davinci import _cppheld as held

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py038 as unit  # noqa: E402

Read = unit.Read


def _walk(count):
    """One full release walk over ``count`` recorded reads that all fit."""
    reads = [Read(i) for i in range(count)]
    cache = held._kernel._ReadCache(held.__dict__)
    for read in reads:
        cache.put(id(read), weakref.ref(read), 1, None)
    cache.release_past_budget()
    assert len(cache.keys()) == count

    def walk():
        cache.release_past_budget()
        return reads
    return walk


def test_release_walk_scales_linearly_with_recorded_reads(monkeypatch):
    """One walk costs time proportional to the reads recorded."""
    monkeypatch.setattr(held, "READ_REGION_BUDGET", 1 << 40)
    monkeypatch.setattr(held, "_RELEASE_REGIONS", [True])
    assert_scaling(_walk, 20_000)
