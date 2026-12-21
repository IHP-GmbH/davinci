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
"""The timing guards of ``testing/unit/test_clipper_fast_sweep.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import pytest
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_clipper_fast_sweep as unit  # noqa: E402

_chain = unit._chain
_region = unit._region
_rows = unit._rows


def _steps(rings, fast, counter="insert_steps"):
    old = _kernel._clipper_fast_sweep(fast)
    counting = _kernel._clipper_sweep_counting(True)
    try:
        before = _kernel._clipper_sweep_counts()[counter]
        _region(rings, True)
        return _kernel._clipper_sweep_counts()[counter] - before
    finally:
        _kernel._clipper_sweep_counting(counting)
        _kernel._clipper_fast_sweep(old)


def _insert_steps(rings, fast):
    return _steps(rings, fast)


def test_the_maxima_pair_search_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the search for a maximum's pair steps over a few edges per box with
    the count of active edges at each vertex, where upstream's walks to the end of the list at every box top."""
    fast_small = _steps(_chain(1_000), True, "maxima_pair_steps")
    fast_large = _steps(_chain(10_000), True, "maxima_pair_steps")
    slow_small = _steps(_chain(1_000), False, "maxima_pair_steps")
    slow_large = _steps(_chain(10_000), False, "maxima_pair_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small


def test_the_owner_walks_are_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the output records' owner walks (SetOwner's cycle check, the
    horizontal-join pass resolving emptied records) step over a few links per box, where upstream's walk chains as
    long as the boxes made so far."""
    fast_small = _steps(_chain(1_000), True, "owner_steps")
    fast_large = _steps(_chain(10_000), True, "owner_steps")
    slow_small = _steps(_chain(1_000), False, "owner_steps")
    slow_large = _steps(_chain(10_000), False, "owner_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small


def test_the_previous_hot_edge_search_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the search for the hot edge left of a new or closing record steps
    over a few edges per box and numbers the list a few times, where upstream's walk crosses the row's cold interior
    edges at every box."""
    fast_small = _steps(_chain(1_000), True, "prev_hot_steps")
    fast_large = _steps(_chain(10_000), True, "prev_hot_steps")
    slow_small = _steps(_chain(1_000), False, "prev_hot_steps")
    slow_large = _steps(_chain(10_000), False, "prev_hot_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 100 * 10_000
    assert slow_large >= 50 * slow_small


@pytest.mark.parametrize("material, small", [(_chain, 1_000), (_rows, 300)], ids=["chain", "abutting rows"])
def test_the_horizontal_run_walks_are_linear(material, small):
    """W324: CHAIN (1,000 and 10,000 boxes) and abutting rows (300 and 3,000 per row) -- the horizontal-join pass
    walks each horizontal run of the outline once, where upstream's walks the whole run from every trial segment on
    it."""
    large = 10 * small
    fast_small = _steps(material(small), True, "run_steps")
    fast_large = _steps(material(large), True, "run_steps")
    slow_small = _steps(material(small), False, "run_steps")
    slow_large = _steps(material(large), False, "run_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 100 * large
    assert slow_large >= 50 * slow_small


def test_the_insertion_walk_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the fast insertion walk steps over a few edges per box at both, where
    upstream's grows with the boxes squared (its count is the reference the counter is read against)."""
    fast_small, fast_large = _insert_steps(_chain(1_000), True), _insert_steps(_chain(10_000), True)
    slow_small, slow_large = _insert_steps(_chain(1_000), False), _insert_steps(_chain(10_000), False)
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small
