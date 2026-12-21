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
"""Contract of the edge table, row selectors and positive distance markers."""

from math import isqrt

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

KEY = 0x120003
EDGE_LIMIT = "bridge: an edge coordinate is beyond int32, which the geometry core's edges cannot hold"
FIELDS = tuple(f"{side}_{axis}{end}" for side in "ab" for end in (1, 2) for axis in "xy")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def same(got, want):
    assert isinstance(got, np.ndarray) and got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def refused(kind, message, call, *args):
    with pytest.raises(kind) as exc:
        call(*args)
    assert type(exc.value) is kind
    assert str(exc.value) == message


def _table(arg):
    a = np.asarray(arg)
    if a.ndim != 2:
        raise ValueError(f"ring stream: edge rows must be 2-D, not {a.ndim}-D")
    if a.size and a.dtype.kind not in "iu":
        raise TypeError(f"ring stream: edge rows must hold integers, not {a.dtype}")
    if a.size and a.shape[1] != 4:
        raise ValueError(f"edge rows: 4 columns per edge, not {a.shape[1]}")
    words = np.ascontiguousarray(a.reshape(-1, 4), dtype=np.int64)
    if not words.flags.writeable:
        raise ValueError("buffer source array is read-only")
    if np.any(words < -(1 << 31)) or np.any(words >= 1 << 31):
        raise OverflowError(EDGE_LIMIT)
    return words.astype(np.int32)


def _positions(whole, subset):
    pos = 0
    found = []
    for item in subset:
        while pos < len(whole) and not np.array_equal(whole[pos], item):
            pos += 1
        found.append(pos if pos < len(whole) else -1)
        pos += pos < len(whole)
    return np.array(found, dtype=np.int64)


def _lengths(whole, lo, hi, inclusive, negate, points):
    positions = []
    for i, (x, y, u, v) in enumerate(whole.tolist()):
        square = (u - x) ** 2 + (v - y) ** 2
        root = isqrt(square)
        length = root + (square - root * root > root)
        keep = ((lo is None or lo <= length)
                and (hi is None or (length <= hi if inclusive else length < hi)))
        if (points or square) and keep != negate:
            positions.append(i)
    return np.array(positions, dtype=np.int64)


@pytest.mark.parametrize("arg", [
    np.empty((0, 9), "f4"), np.empty((3, 0), "i8"), [[-9, 2, 3, 4]],
    np.arange(40, dtype=">i2").reshape(5, 8)[::-1, ::-2],
    np.array([[2**64 - 1, 0, 1, 2]], dtype=np.uint64),
    np.array([[-2**31, -2**31, 2**31 - 1, 2**31 - 1]], dtype=np.int64),
    np.zeros((1, 2), "f4"), np.empty(0, "f4"), [[0, 2**31]], [[0, 1, 2, 2**31]],
])
def test_from_rows(arg):
    try:
        want = _table(arg)
    except (ValueError, TypeError, OverflowError) as exc:
        refused(type(exc), str(exc), kernel.Edges.from_rows, KEY, arg)
        return
    owner = kernel.Edges.from_rows(KEY, arg)
    assert owner.layer_key == KEY and owner.count() == len(want)
    same(owner.rows(), want)
    saved = owner.rows(_native=True)
    del owner
    same(kernel.Edges.from_rows(KEY, saved).rows(), want)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_readonly_input(dtype):
    table = np.array([[1, 2, 3, 4]], dtype=dtype)
    table.flags.writeable = False
    if dtype == np.int64:
        refused(ValueError, "buffer source array is read-only", kernel.Edges.from_rows, KEY, table)
    else:
        same(kernel.Edges.from_rows(KEY, table).rows(), _table(table))


@pytest.mark.parametrize("inclusive,negate,points", [
    (a, b, c) for a in [False, True] for b in [False, True] for c in [False, True]])
def test_length_and_selection(inclusive, negate, points):
    table = _table([[0, 0, 3, 4], [4, 2, 4, 2], [3, 4, 0, 0], [0, 0, 3, 4],
                    [-2**31, 2**31 - 1, 2**31 - 1, -2**31]])
    edges = kernel.Edges.from_rows(KEY, table)
    for lo, hi in [(None, None), (0, 5), (5, 5), (6, None)]:
        want = _lengths(table, lo, hi, inclusive, negate, points)
        rows = edges.length_rows(lo, hi, inclusive, negate, points)
        same(rows, want)
        held = edges.length_rows(lo, hi, inclusive, negate, points, _native=True)
        same(edges.select(held).rows(), table[want])
    ids = np.array([3, 1, 1], dtype=np.uint16)
    subset = edges.select(ids)
    selected = table[np.unique(ids)]
    same(subset.rows(), selected)
    same(edges.rows_of(subset), _positions(table, selected))
    other = _table([[0, 0, 3, 4], [9, 0, 3, 4], [3, 4, 0, 0]])
    same(edges.rows_of(kernel.Edges.from_rows(KEY, other), _native=True).export(), _positions(table, other))


@pytest.mark.parametrize("pos", [-1, 1, 2**63 - 1])
def test_checked_selection(pos):
    edges = kernel.Edges.from_rows(KEY, [[0, 0, 1, 1]])
    refused(IndexError, "edge row outside its owner", edges.select, [0, pos])
    invalid = np.array([pos], dtype=np.int64)
    invalid.flags.writeable = False
    refused(ValueError, "buffer source array is read-only", edges.select, invalid)
    same(edges.select([0]).rows(), _table([[0, 0, 1, 1]]))


@pytest.mark.parametrize("two", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_parallel_markers(two, wide):
    # The empty sides of these two equal horizontal spans face the gap.
    lower = (2, -4, 14, -4)
    upper = (14, 1, 2, 1)
    left = kernel.Edges.from_rows(KEY, [lower] if two else [lower, upper])
    right = kernel.Edges.from_rows(KEY, [upper])
    check = left.two_layer_pairs if two else left.self_pairs
    prefix = (right, "empty", "empty") if two else ("empty",)
    for distance, inclusive in [(0, False), (5, False), (5, True), (9, False)]:
        args = prefix + (distance, inclusive, "projection", 90., "never", 0, -1, True, wide)
        pairs = [lower + upper] if upper[1] - lower[1] < distance + inclusive else []
        want = np.array(pairs, dtype=np.int64 if wide else np.int32).reshape(-1, 8).T
        same(check(*args), want)
        owned = check(*args, _native=True)
        same(np.stack([getattr(owned, field) for field in FIELDS]), want)
        if pairs:
            same(owned.symmetric, np.zeros(len(pairs), dtype=bool))
    bad = prefix + (1, False, "bad_metric", -1, "bad_zero", 0, -1, True, wide)
    refused(KeyError, "'bad_metric'", check, *bad)
