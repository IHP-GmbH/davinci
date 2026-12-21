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
"""Drawn edges of polygon rows against the 1.2.0 NumPy body, with its error classes and order."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel
from davinci import _native_builders as builders

pytestmark = pytest.mark.host


def _model(x, y, sizes, index_ref=None):
    """The base body: facade_offsets, facade_sequence, implicit_edges, then the owner gather."""
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    rows = np.arange(len(x), dtype=np.int64)
    poly = np.searchsorted(offsets[1:], rows, side="right")
    src = np.where(rows == offsets[poly], offsets[poly + 1] - 1, rows - 1)
    owner = poly if index_ref is None else np.asarray(index_ref, np.int64)[poly]
    return owner, x[src], y[src], x[rows], y[rows]


def _flat(x, y, sizes, ref=None):
    return SimpleNamespace(_host_row_vertices=lambda: (x, y, sizes, None), is_ref=ref is not None,
                           index_ref=ref)


def _equal(got, want):
    assert len(got) == len(want) == 5
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.tolist() == b.tolist()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("counts", [[], [0], [3], [0, 3, 0, 1, 0], [4, 1, 2]])
@pytest.mark.parametrize("with_ref", [False, True])
def test_drawn_edges_match_the_model(dtype, counts, with_ref):
    sizes = np.array(counts, np.int64)
    n = int(sizes.sum())
    x = (np.arange(n) * 7 - 3).astype(dtype)
    y = (np.arange(n) * 11 + 1).astype(dtype)
    ref = (np.arange(len(counts)) * 5 + 2).astype(np.int64) if with_ref else None
    got = builders.drawn_edges(None, _flat(x, y, sizes, ref))
    _equal(got, _model(x, y, sizes, ref))
    assert got[1].dtype == dtype


def test_int32_limits_keep_their_width():
    x = np.array([-2**31, 2**31 - 1, 0], np.int32)
    y = np.array([2**31 - 1, -2**31, 5], np.int32)
    got = builders.drawn_edges(None, _flat(x, y, np.array([3], np.int64)))
    _equal(got, _model(x, y, [3]))


def test_strided_and_other_size_dtypes():
    x = np.arange(12, dtype=np.int64)[::2]
    y = np.arange(12, dtype=np.int64)[1::2]
    sizes = np.array([2, 4], np.uint32)
    _equal(builders.drawn_edges(None, _flat(x, y, sizes)), _model(x, y, sizes.astype(np.int64)))


def _error(call):
    with pytest.raises(Exception) as caught:
        call()
    return type(caught.value), str(caught.value)


def test_refusals_keep_class_and_text():
    x, y = np.arange(4, dtype=np.int64), np.arange(4, dtype=np.int64)
    three = x[:3]
    cases = [
        (x, y, np.array([-1, 5], np.int64), None, ValueError, "negative polygon size"),
        (x, three, np.array([4], np.int64), None, ValueError, "column lengths differ"),
        (x.astype(np.int16), y.astype(np.int16), np.array([4], np.int64), None, ValueError,
         "coordinates must share int32 or int64"),
        (x, y, np.array([3], np.int64), None, ValueError, "invalid polygon offsets"),
        (x, y, np.array([2, 2], np.int64), np.array([9], np.int64), IndexError, "column row outside bounds"),
    ]
    for cx, cy, sizes, ref, kind, text in cases:
        assert _error(lambda: _kernel.generate_drawn_edges(cx, cy, sizes, ref)) == (kind, text)


def test_a_uint64_owner_above_int64_is_refused_not_fatal():
    x, y = np.arange(3, dtype=np.int64), np.arange(3, dtype=np.int64)
    with pytest.raises(OverflowError):
        _kernel.generate_drawn_edges(x, y, np.array([3], np.int64), np.array([2**63], np.uint64))
