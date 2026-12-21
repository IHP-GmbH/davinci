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
"""Differential tests for the public pair-row import, export, and join."""

import operator
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.settings import settings


NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


@pytest.fixture(autouse=True)
def cpu_route(monkeypatch):
    """Run pair admission, selection and joins on the CPU."""
    monkeypatch.setattr(settings, "device", "cpu")


def _input(rows, flags=None):
    """Expose strided columns with independently declared width and length."""
    return SimpleNamespace(**dict(zip(NAMES, rows.T)), size=len(rows), dtype=rows.dtype, symmetric=flags)


def _vector(values, dtype):
    """Reproduce the rank check of a one-dimensional contiguous memoryview."""
    result = np.ascontiguousarray(values, dtype=dtype)
    if result.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {result.ndim})")
    return result


def _reference(source):
    """Snapshot the original fixed-order columns with the approved width checks."""
    size = int(source.size)
    width = source.dtype
    if str(width) not in ("int32", "int64"):
        raise TypeError(f"native edge pairs is {width!r}, which is not the run's int32 or int64 coordinate width")
    columns = []
    for name in NAMES:
        a = np.asarray(getattr(source, name))
        if a.size and a.dtype.kind == "O":
            a = np.asarray(np.frompyfunc(operator.index, 1, 1)(a), dtype=np.int64)
        if a.size and a.dtype.kind not in "iu":
            raise TypeError("coordinates must hold integers")
        if a.size and a.dtype.kind == "u" and a.max().item() > 2**63 - 1:
            raise OverflowError("coordinate exceeds int64")
        col = _vector(a, np.int64)
        if len(col) != size:
            raise ValueError("edge-pair column length mismatch")
        if width == np.int32 and np.any((col < -(2**31)) | (col >= 2**31)):
            raise OverflowError("edge-pair coordinate exceeds int32")
        columns.append(col.copy())
    flags = None
    if source.symmetric is not None:
        flags = _vector(source.symmetric, np.uint8).copy()
        if len(flags) != size:
            raise ValueError("edge-pair symmetry length mismatch")
    return size, width, columns, flags


def _export(model, name):
    """Reproduce independent typed exports, including the unmodified bool bytes."""
    _, width, columns, flags = model
    if name == "symmetric":
        return None if flags is None else flags.copy().view(np.bool_)
    if name not in NAMES:
        raise AttributeError(name)
    return columns[NAMES.index(name)].astype(width, copy=True)


def _join(left, right):
    """Concatenate in input order, filling an absent side of a present flag column."""
    n, width, a, flags = left
    m, other_width, b, other_flags = right
    result_flags = None
    if flags is not None or other_flags is not None:
        result_flags = np.concatenate((np.zeros(n, np.uint8) if flags is None else flags,
                                       np.zeros(m, np.uint8) if other_flags is None else other_flags))
    return n + m, np.result_type(width, other_width), [np.concatenate(ab) for ab in zip(a, b)], result_flags


def _check(owner, model):
    """Read, modify, and re-read each public column independently."""
    assert len(owner) == owner.size == model[0]
    assert owner.dtype == model[1]
    for name in (*NAMES, "symmetric"):
        expected = _export(model, name)
        got = getattr(owner, name)
        if expected is None:
            assert got is None
            continue
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got.view(np.uint8), expected.view(np.uint8))
        got[:] = 0
        np.testing.assert_array_equal(getattr(owner, name).view(np.uint8), expected.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 4])
def test_public_pair_owner(dtype, count):
    """Snapshot hole-wall markers with duplicate rows, reversed strides and width limits."""
    edge = [0, 0, 0, 9, 2, 7, 2, 2]
    rows = np.array([[-2**31, 0, 2**31 - 1, 0, *edge[4:]], edge, edge, edge], dtype)[:count][::-1]
    flags = np.array([255, 0, 2, 1], np.uint8)[:count][::-1]
    source = EdgePairArray(*rows.T, symmetric=flags)
    model = _reference(source)
    owner = _kernel.PairRows.from_array(source)
    assert _kernel.PairRows.from_array(owner) is owner
    source.a_x1[:] = -1
    source.symmetric[:] = 0
    _check(owner, model)
    with pytest.raises(AttributeError) as ref_error:
        _export(model, "absent_column")
    with pytest.raises(type(ref_error.value)) as error:
        getattr(owner, "absent_column")
    assert error.value.args == ref_error.value.args


@pytest.mark.parametrize("sizes", [(0, 0), (0, 3), (2, 0), (2, 3)])
@pytest.mark.parametrize("mask", [(False, False), (True, False), (False, True), (True, True)])
def test_join_mixed_widths_and_absent_symmetry(sizes, mask):
    """Join owners and legacy inputs in either direction, including self-join and empty masks."""
    n, m = sizes
    a = _input(np.arange(n * 8, dtype=np.int32).reshape(n, 8), [255] * n if mask[0] else None)
    b = _input((np.arange(m * 8, dtype=np.int64) + 2**48).reshape(m, 8), [7] * m if mask[1] else None)
    x, y = _reference(a), _reference(b)
    left, right = _kernel.PairRows.from_array(a), _kernel.PairRows.from_array(b)
    exports = _kernel.port_p4_pair_exports()
    ab, ba, aa = left.join(right), right.join(a), left.join(left)
    assert _kernel.port_p4_pair_exports() == exports
    _check(ab, _join(x, y))
    _check(ba, _join(y, x))
    _check(aa, _join(x, x))


@pytest.mark.parametrize("changes", [
    {"dtype": np.dtype("uint32"), "a_x1": [0.5]},
    {"a_x1": [0.5], "b_x1": []},
    {"a_x1": np.array([1.5], object), "a_y1": []},
    {"a_x1": np.array([2**63], np.uint64), "b_x1": []},
    {"a_x1": [2**31], "a_y1": []},
    {"a_x1": [-(2**31) - 1], "a_y1": []},
    {"a_x1": [2**31, 1], "a_y1": [0.5]},
    {"a_x1": [[1]], "symmetric": []},
    {"b_y2": [], "symmetric": [[1]]},
    {"symmetric": [[1]]},
    {"symmetric": []},
])
def test_admission_error_order(changes):
    """The first malformed coordinate, length, or flag wins in both entry points."""
    good = _input(np.zeros((1, 8), np.int32))
    owner = _kernel.PairRows.from_array(good)
    source = SimpleNamespace(**(vars(good) | changes))
    with pytest.raises(Exception) as expected:
        _reference(source)
    for call in (_kernel.PairRows.from_array, owner.join):
        with pytest.raises(type(expected.value)) as error:
            call(source)
        assert type(error.value) is type(expected.value)
        assert str(error.value) == str(expected.value)


def test_mixed_input_column_buffers():
    """Readonly, unaligned, object integers and byte-swapped columns use the declared width."""
    data = _input(np.arange(24, dtype=np.int64).reshape(3, 8))
    data.a_x1 = np.ndarray(3, dtype=np.int32, buffer=bytearray(13), offset=1)
    data.a_x1[:] = [1, -2, 3]
    data.a_x1.flags.writeable = False
    data.a_y2 = np.array([-(2**45), 4, 2**45], dtype=">i8")
    data.b_x2 = np.array([0, 2**31, -7], object)
    data.b_y2 = np.array([0, 2**63 - 1, 4], np.uint64)
    data.symmetric = np.array([0., 1., 5.], np.float64)
    _check(_kernel.PairRows.from_array(data), _reference(data))


@pytest.mark.parametrize("gap", [2, 4])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_adopted_distance_pairs_share_the_owner_contract(dtype, gap):
    """Keep a distance answer across input destruction and consume its native columns."""
    row = [0, 0, 5, 0, 5, 2, 0, 2]
    rows = np.array([row, row], dtype)
    source = _kernel.PairRows.from_array(_input(rows))
    exports = _kernel.port_p4_pair_exports()
    picked, nets, props = _kernel.port_p4_distance_filter(source, gap, gap + 1, False, owned=True)
    assert isinstance(picked, _kernel.PairRows)
    assert nets is None and props == {}
    del source
    selected = rows if gap == 2 else rows[:0]
    reference = _reference(_input(selected, np.zeros(len(selected), np.uint8)))
    wide = _input(np.array([[2**40] * 8], np.int64))
    combined = picked.join(wide)
    assert _kernel.port_p4_pair_exports() == exports
    np.testing.assert_array_equal(_kernel.port_p3_pair_edges(picked, 1).rows(), selected.reshape(-1, 4))
    public = EdgePairArray._from_native(picked)
    detached = _kernel.PairRows.from_array(public)
    assert public._native_pairs is picked
    _check(picked, reference)
    public.a_x1[:] = 19
    _check(detached, reference)
    del picked
    _check(combined, _join(reference, _reference(wide)))


def test_unexported_pair_mask_imports_as_public_bool():
    """Reading a packed facade as a new owner normalizes its public bool bytes."""
    rows = np.array([[0, 0, 5, 0, 5, 2, 0, 2]] * 3, np.int32)
    raw = np.array([255, 0, 7], np.uint8)
    picked, _, _ = _kernel.port_p4_distance_filter(_input(rows, raw), 2, 3, False, owned=True)
    public = EdgePairArray._from_native(picked)
    detached = _kernel.PairRows.from_array(public)
    assert public._native_pairs is picked
    _check(detached, _reference(public))
