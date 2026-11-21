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
"""``_kernel.unique_box_rows``: the distinct rows of an (n, 4) int64 table, sorted.

The hierarchical distance checks keep each gathered image box once
(``_cpphier.HierCppLayer._hier_tiles`` and its callers). The C++ form must be
``numpy.unique(rows, axis=0)`` value for value and in the same order --
signed columns compared left to right -- or the checks' answers would move.
"""

import numpy as np
import pytest

from davinci import _kernel


def _table(rng, n, span, repeats):
    """``n`` random boxes in ``[-span, span)``, with about ``repeats`` of them copies of others."""
    rows = rng.integers(-span, span, size=(n, 4), dtype=np.int64)
    if repeats and n:
        rows[rng.integers(0, n, size=repeats)] = rows[rng.integers(0, n, size=repeats)]
    return rows


@pytest.mark.parametrize("n, span, repeats", [
    (1, 10, 0), (2, 1, 0), (50, 3, 40), (1000, 2**62, 300), (5000, 7, 0), (20000, 10**6, 15000)])
def test_the_rows_are_numpys_unique(n, span, repeats):
    """Random tables -- tiny spans (many ties per column), negatives, the int64 range -- give numpy's answer."""
    rng = np.random.default_rng(n + span % 1000)
    rows = _table(rng, n, span, repeats)
    got = _kernel.unique_box_rows(rows)
    want = np.unique(rows, axis=0)
    assert got.dtype == np.int64
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def test_extreme_values_sort_signed():
    """The int64 bounds and zero order as signed numbers, column by column."""
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    rows = np.array([[hi, 0, 0, 0], [lo, 0, 0, 0], [0, hi, lo, 1], [0, hi, lo, 0], [lo, 0, 0, 0],
                     [0, lo, hi, 0]], dtype=np.int64)
    assert np.array_equal(_kernel.unique_box_rows(rows), np.unique(rows, axis=0))


def test_empty_and_non_contiguous_input():
    """No rows give an empty (0, 4) table; a strided or int32 view is read as its values."""
    empty = _kernel.unique_box_rows(np.zeros((0, 4), dtype=np.int64))
    assert empty.shape == (0, 4) and empty.dtype == np.int64
    rng = np.random.default_rng(3)
    wide = rng.integers(-5, 5, size=(400, 8), dtype=np.int64)
    view = wide[:, ::2]                   # four columns, not contiguous
    assert np.array_equal(_kernel.unique_box_rows(view), np.unique(view, axis=0))
    narrow = view.astype(np.int32)
    assert np.array_equal(_kernel.unique_box_rows(narrow), np.unique(view, axis=0))


@pytest.mark.parametrize("shape", [(5,), (3, 3), (2, 5), (2, 4, 1)])
def test_other_shapes_are_refused(shape):
    """Only (n, 4) tables are taken."""
    with pytest.raises(ValueError):
        _kernel.unique_box_rows(np.zeros(shape, dtype=np.int64))
