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
"""Differential admission, compaction, narrowing and export of stored-row columns."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _column(value, mask=False):
    arr = np.ascontiguousarray(value, dtype=np.uint8 if mask else np.int64)
    if arr.ndim != 1:
        name = "mask" if mask else "column"
        raise ValueError(f"hier {name} must be one-dimensional")
    return arr


def _starts(sizes):
    total, starts = 0, []
    for size in _column(sizes).tolist():
        if size < 0 or total + size > 2**63 - 1:
            raise ValueError("ring sizes: negative or overflow")
        starts.append(total)
        total += size
    return np.array(starts, np.int64)


def _take(column, rows=None):
    col = _column(column)
    idx = np.arange(len(col)) if rows is None else _column(rows)
    if np.any((idx < 0) | (idx >= len(col))):
        raise IndexError("row outside column")
    return col[idx]


def _choose(rows, mask, negate=False):
    col, mask = _column(rows), _column(mask, True)
    if len(col) != len(mask):
        raise ValueError("hier selection: mask count differs from rows")
    return col[(mask != 0) != negate]


def _count(mult, cells):
    weights, rows = _column(mult), _column(cells)
    if np.any((rows < 0) | (rows >= len(weights))):
        raise IndexError("cell outside multiplicity")
    total = sum(int(weights[r]) for r in rows)
    return (total + 2**63) % 2**64 - 2**63


def _narrow(values):
    raw = np.ascontiguousarray(values, dtype=np.int64)
    return np.array([int(row) for row in raw], np.int64).astype(np.int32)


def _box_rings(boxes):
    arr = np.ascontiguousarray(boxes, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("hier boxes must have four columns")
    return arr[:, [0, 0, 2, 2]].ravel(), arr[:, [1, 3, 3, 1]].ravel(), np.full(len(arr), 4, np.int64)


def _same(native, reference, *args):
    try:
        expected = reference(*args)
    except (ValueError, TypeError, IndexError, OverflowError) as error:
        with pytest.raises(type(error)) as actual:
            native(*args)
        assert type(actual.value) is type(error) and str(actual.value) == str(error)
        return
    actual = native(*args)
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, strict=True)
    else:
        assert actual == expected and type(actual) is type(expected)


@pytest.mark.parametrize("raw", [[], 4, [2, 0, 2], [2**63 - 1, 0], [2**63 - 1, 1],
                                 [-1, 2**63 - 1], [[-1]], np.array([4.8, 0, 1.2])[::-1]])
def test_exclusive_offsets(raw):
    _same(kernel.p7_starts, _starts, raw)


@pytest.mark.parametrize("dtype", ["?", "u1", "i1", ">i2", ">u2", ">i4", "u4", "i8", "u8", "f8", object])
@pytest.mark.parametrize("idx", [None, [], [2, 0, 2]])
def test_gather_width_order_and_detached_results(dtype, idx):
    col = np.array([0, 1, 3, 5], dtype)[::-1]
    col.setflags(write=False)
    expected = _take(col, idx)
    got = kernel.p7_take(col, idx)
    np.testing.assert_array_equal(got, expected, strict=True)
    assert got.flags.writeable and not np.shares_memory(got, col)
    got[:] = 0
    np.testing.assert_array_equal(kernel.p7_take(col, idx), expected, strict=True)


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("mask", [[], [0], [0, 2, 128, 255], np.array([0.9, 2, 3, 255.2])[::-1],
                                  np.array([256, 257, 512, -1], dtype=">i2")])
def test_byte_compaction_and_polarity(mask, negate):
    rows = np.array([8, 5, 8, 0], dtype=np.int32)[:len(mask)]
    _same(kernel.p7_choose, _choose, rows, mask, negate)


@pytest.mark.parametrize("weights,cells", [([], []), ([7], [0]), ([1, 3, 9], [2, 0, 2]),
                                           ([2**63 - 1, -2**63], [0, 0]), ([-2**63], [0, 0, 0]),
                                           ([13], [-1]), ([13], [0, 1])])
def test_wrapped_multiplicity(weights, cells):
    _same(kernel.p7_row_count, _count, weights, cells)


@pytest.mark.parametrize("native,ref,args", [
    (kernel.p7_take, _take, ([[2]], [[-1]])), (kernel.p7_take, _take, (["bad"], [[-1]])),
    (kernel.p7_take, _take, ([7], [1, -1])), (kernel.p7_take, _take, ([7], [[2]])),
    (kernel.p7_choose, _choose, ([[3]], [["bad"]])), (kernel.p7_choose, _choose, ([1, 2], [[0]])),
    (kernel.p7_choose, _choose, ([0], [])), (kernel.p7_row_count, _count, ([[1]], [[5]])),
    (kernel.p7_row_count, _count, ([], [[-1]])), (kernel.p7_starts, _starts, ([[-1]],)),
    (kernel._p7_narrow, _narrow, ([[0, 2]],)), (kernel._p7_narrow, _narrow, (np.empty((0, 2)),)),
])
def test_first_refusal_matches_pinned_conversion(native, ref, args):
    _same(native, ref, *args)


@pytest.mark.parametrize("values", [[], 4, [-(1 << 31) - 1, -(1 << 31), (1 << 31) - 1, 1 << 31, 1 << 48],
                                    np.array([-0.5, 7.2, 4.1])[::-1]])
def test_coordinate_narrowing(values):
    _same(kernel._p7_narrow, _narrow, values)
    got = kernel._p7_narrow(values, _native=True)
    np.testing.assert_array_equal(got.export(), _narrow(values), strict=True)


@pytest.mark.parametrize("boxes", [np.empty((0, 4)), [[1, 2, 3, 4]], [[0] * 4, [0] * 4],
                                   np.array([[-(1 << 31), 0, (1 << 31) - 1, 8]], dtype=">i4")[:, ::-1]])
def test_box_input_and_packed_handle(boxes):
    want = _box_rings(boxes)
    handle = kernel.facade_column(np.asarray(boxes, np.int64).ravel(), _native=True)
    for arg in (boxes, handle):
        got = kernel.p7_box_rings(arg)
        for col, ref in zip(got, want):
            np.testing.assert_array_equal(col, ref, strict=True)


@pytest.mark.parametrize("boxes", [[], np.empty((0, 5)), [[1, 2], [3, 4]], [[1, "bad"]]])
def test_box_conversion_precedes_shape_validation(boxes):
    _same(kernel.p7_box_rings, _box_rings, boxes)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_gather_retains_width_and_hole_attribution(dtype):
    base = -(1 << 31)
    boxes = [(base, 0, base + 10, 12), (base + 2, 2, base + 5, 6), (20, 0, 24, 4)]
    x, y, sizes = _box_rings(boxes)
    x[4:8], y[4:8] = x[4:8][::-1].copy(), y[4:8][::-1].copy()
    table = dict(x=x.astype(dtype), y=y.astype(dtype), sizes=sizes, starts=_starts(sizes),
                 owner=np.array([-1, 0, -1]), cell=np.array([0, 0, 1]))
    rows = np.array([2, 0, 1, 1], np.int16)
    got = kernel.p7_gather(table, rows)
    for key in ("x", "y"):
        want = np.concatenate([table[key][table["starts"][i]:table["starts"][i] + sizes[i]] for i in rows])
        np.testing.assert_array_equal(got[key], want, strict=True)
    for key in ("sizes", "owner", "cell"):
        np.testing.assert_array_equal(got[key], table[key][rows].astype(np.int64), strict=True)
    np.testing.assert_array_equal(got["starts"], _starts(sizes[rows]), strict=True)


def test_audit_mask_and_sparse_selection_after_index_release():
    fields = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    h = dict.fromkeys(fields.split(), ()) | {"cell_count": 1, "tops": [0]}
    x, y, sizes = _box_rings([[0, 0, 2, 2], [9, 2, 12, 6], [20, 1, 23, 8]])
    audit = kernel.HierMergeAudit(h, dict(x=x, y=y, sizes=sizes, cell=[0] * 3), threads=1)
    consumer = kernel.P7Rows(audit, [0] * 3)
    assert audit.release_index()
    selected = kernel.p7_take([2, 0, 2], _native=True)
    mask = consumer.mask(selected)
    flags = np.zeros(3, bool)
    flags[[2, 0, 2]] = True
    np.testing.assert_array_equal(mask, flags, strict=True)
    keep = kernel.p7_choose([9, 4, 9], mask, _native=True)
    mult = audit.multiplicity(_native=True)
    assert not audit.index_held and kernel.p7_row_count(mult, [0, 0]) == 2
    del audit, consumer, selected, mask
    np.testing.assert_array_equal(keep.export(), _choose([9, 4, 9], flags), strict=True)


def test_normalized_sizes_and_selection_stay_on_native_handles(monkeypatch):
    lengths = kernel.facade_column(np.array([2, 0, 4], np.uint16), _native=True)
    mask = kernel.facade_column(np.array([1, 0, 7], np.int8), _native=True)
    ids = kernel.facade_column(np.array([1, 0, 1], np.int16), _native=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("an intermediate column was exported")

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", unexpected)
        patch.setattr(np, "ascontiguousarray", unexpected)
        offsets = kernel.p7_starts(lengths, _native=True)
        kept = kernel.p7_choose(offsets, mask, _native=True)
        gathered = kernel.p7_take(kept, ids, _native=True)
        assert kernel.p7_row_count(lengths, ids) == 2
    np.testing.assert_array_equal(gathered.export(), np.array([2, 0, 2], np.int64), strict=True)


def test_byte_views_keep_all_eight_relation_bits():
    sources = [[0, 2, 4, 1, 2], [0, 0, 2, 4, 4]]
    expected = []
    for col in zip(*sources):
        expected.append(1 if 1 in col else 4 if 4 in col else 2 if 2 in col else 0)
    got = kernel.p7_relation_union([kernel.facade_column(np.array(a, np.uint8), _native=True) for a in sources])
    np.testing.assert_array_equal(got, np.array(expected, np.uint8), strict=True)


def test_index_converter_writes_to_an_unaligned_earlier_column():
    data = np.ndarray((3,), np.int64, buffer=bytearray(25), offset=1)
    data[:] = [3, 5, 7]

    class Selection:
        def __array__(self, dtype=None, copy=None):
            data[:] += 11
            return np.array([2, 0, 2], dtype=dtype)

    got = kernel.p7_take(data, Selection())
    np.testing.assert_array_equal(got, _take(data, [2, 0, 2]), strict=True)


@pytest.mark.parametrize("operation", ["words", "bytes"])
def test_native_float_cast_respects_the_callers_error_setting(operation):
    data = np.array([1.5, np.nan, np.inf])
    pin = kernel.facade_column(data, _native=True)
    rows = np.arange(len(data))
    with np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError) as reference:
            _take(data) if operation == "words" else _choose(rows, data)
        with pytest.raises(FloatingPointError) as actual:
            kernel.p7_take(pin) if operation == "words" else kernel.p7_choose(rows, pin)
    assert type(actual.value) is type(reference.value) and str(actual.value) == str(reference.value)
    with np.errstate(invalid="ignore"):
        got = kernel.p7_take(pin) if operation == "words" else kernel.p7_choose(rows, pin)
        want = _take(data) if operation == "words" else _choose(rows, data)
    np.testing.assert_array_equal(got, want, strict=True)
