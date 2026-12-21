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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Differential checks of owned property copies, row selection, concatenation and group maxima."""

import numpy as np
import pytest

from davinci._kernel import NumericProps
from davinci.props import Props
from davinci.settings import settings


@pytest.fixture(autouse=True)
def cpu_route(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _indices(rows):
    """Admit the same contiguous one-dimensional row or group input."""
    idx = np.ascontiguousarray(rows, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {idx.ndim})")
    return idx


def _missing(size, dtype):
    return np.full(size, None if dtype == object else np.nan, dtype=dtype)


class _Reference:
    """A row count and the present, typed property columns."""

    def __init__(self, size, cols=None):
        self.size = size
        self.cols = {} if cols is None else cols

    def put(self, name, values, present=None):
        # The inputs to these models are typed array columns.
        if len(values) != self.size:
            raise ValueError("a property column has one value per row")
        dtype = object if values.dtype == object else np.float64
        col = values.astype(dtype)
        if present is not None:
            col[~np.asarray(present, dtype=bool)] = None if dtype is object else np.nan
        self.cols[name] = col

    def copy(self):
        return _Reference(self.size, {name: col.copy() for name, col in self.cols.items()})

    def select(self, rows):
        idx = _indices(rows)
        if any(i < 0 or i >= self.size for i in idx):
            raise IndexError("property row out of range")
        return _Reference(len(idx), {name: values[idx] for name, values in self.cols.items()})

    def concat(self, other):
        right = other
        if other is None:
            right = _Reference(0)
        elif not isinstance(other, _Reference):
            right = _Reference(other.size)
            for name in other.names():
                right.put(name, other.column(name))
        out = _Reference(self.size + right.size)
        for name in sorted(self.cols.keys() | right.cols.keys()):
            left_col = self.cols.get(name)
            right_col = right.cols.get(name)
            if left_col is None:
                left_col = _missing(self.size, right_col.dtype)
            elif right_col is None:
                right_col = _missing(right.size, left_col.dtype)
            elif left_col.dtype != right_col.dtype:
                raise TypeError(f"property {name!r} has different kinds on the two sides")
            out.cols[name] = np.concatenate((left_col, right_col))
        return out

    def join_max(self, group, n_group):
        gid = _indices(group)
        if len(gid) != self.size or n_group < 0:
            raise ValueError("invalid property groups")
        if any(g < 0 or g >= n_group for g in gid):
            raise ValueError("property group out of range")
        out = _Reference(n_group)
        for name in sorted(self.cols):
            col = self.cols[name]
            result = _missing(n_group, col.dtype)
            for g, value in zip(gid, col):
                if col.dtype == object:
                    if value is not None and (result[g] is None or value > result[g]):
                        result[g] = value
                elif not np.isnan(value) and (np.isnan(result[g]) or value > result[g]):
                    result[g] = value
            if col.dtype != object:
                result[np.isinf(result)] = np.nan
            out.cols[name] = result
        return out


@pytest.fixture(params=(NumericProps, Props))
def constructor(request):
    return request.param


def _stores(constructor, size, columns):
    actual = constructor(size)
    ref = _Reference(size)
    for name, values, present in columns:
        ref.put(name, values, present)
        actual.put(name, values, present)
    return actual, ref


def _assert_result(got, ref, constructor):
    assert type(got) is constructor
    assert got.size == ref.size
    assert got.names() == sorted(ref.cols)
    for name, expected in ref.cols.items():
        col = got.column(name)
        assert col.dtype == expected.dtype
        assert got.kind(name) == ("string" if expected.dtype == object else "number")
        np.testing.assert_array_equal(col, expected)
        if col.dtype != object:
            zeros = expected == 0
            np.testing.assert_array_equal(np.signbit(col[zeros]), np.signbit(expected[zeros]))


def _same_error(actual_call, reference_call):
    with pytest.raises(Exception) as oracle:
        reference_call()
    with pytest.raises(type(oracle.value)) as got:
        actual_call()
    assert type(got.value) is type(oracle.value)
    assert str(got.value) == str(oracle.value)


def _columns(size):
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    return [
        ("wide", np.resize(np.array([lo, hi, 2 ** 40 + 1], dtype=">i8"), size), None),
        ("x", np.resize(np.array([-0.0, 0.0, -np.inf, np.inf, 5, np.nan], np.float64), size), None),
        ("text", np.resize(np.array(["", None, "雪", "α\0", "𐀀", "hidden"], object), size),
         np.resize([1, 1, 1, 7, 1, 0], size)),
        ("small", np.resize(np.array([hi, lo], dtype=np.int32), size), np.resize([0, 1], size)),
    ]


@pytest.mark.parametrize("size", [0, 1, 8])
def test_copy_is_independent_with_inactive_slots(constructor, size):
    actual, ref = _stores(constructor, size, _columns(size))
    actual.drop("x")
    del ref.cols["x"]
    actual.put("back", "new")
    ref.put("back", np.full(size, "new", object))
    duplicate, expected = actual.copy(), ref.copy()
    actual.put("text", 99)
    actual.drop("small")
    _assert_result(duplicate, expected, constructor)
    duplicate.put("back", 0)
    assert actual.kind("back") == "string"
    assert actual.column("back").tolist() == ["new"] * size


@pytest.mark.parametrize("size,rows", [
    (0, []), (1, 0), (6, []), (6, np.array([1, 0, 3, 1, 4, 0], np.int16)[::2]),
    (6, np.array([2, 0, 2, 4, 5, 3], dtype=">i4")), (6, [3.9, 1.2, 3.0]),
])
def test_select_gathers_in_input_order(constructor, size, rows):
    actual, ref = _stores(constructor, size, _columns(size))
    actual.drop("small")
    del ref.cols["small"]
    result = actual.select(rows)
    actual.put("text", "replacement")
    _assert_result(result, ref.select(rows), constructor)


@pytest.mark.parametrize("left_n,right_n", [(0, 0), (0, 1), (1, 0), (1, 1), (6, 3)])
def test_concat_fills_the_missing_side_and_owns_rows(constructor, left_n, right_n):
    left, ref_left = _stores(constructor, left_n, _columns(left_n)[:3])
    columns = _columns(right_n)[1:] + [("right only", np.full(right_n, "", object), None)]
    right, ref_right = _stores(constructor, right_n, columns)
    got = left.concat(right)
    left.drop("wide")
    right.put("right only", 1)
    _assert_result(got, ref_left.concat(ref_right), constructor)


def test_concat_accepts_none_foreign_and_self(constructor):
    actual, ref = _stores(constructor, 6, _columns(6))
    _assert_result(actual.concat(None), ref.concat(None), constructor)
    _assert_result(actual.concat(actual), ref.concat(ref), constructor)

    class Foreign:
        size = 2

        def names(self):
            return ["only", "wide"]

        def column(self, name):
            return np.array(["", None], object) if name == "only" else np.array([5, 1], np.int8)

    _assert_result(actual.concat(Foreign()), ref.concat(Foreign()), constructor)


@pytest.mark.parametrize("groups,count", [
    ([], 0), ([], 3), (0, 2), (np.array([3, 3, 1, 2, 2, 5], dtype=">i4"), 7),
    (np.array([0, 1, 2, 1, 2, 1, 3, 2, 4, 3, 5, 5], np.int16)[1::2], 6),
])
def test_group_max_keeps_first_ties_nulls_and_empty_groups(constructor, groups, count):
    size = np.asarray(groups).size
    actual, ref = _stores(constructor, size, _columns(size))
    result = actual.join_max(groups, count)
    actual.drop("text")
    _assert_result(result, ref.join_max(groups, count), constructor)


def test_group_max_with_comparable_non_string_names(constructor):
    fields = [((2, 1), np.array([1., -0., 8.]), None),
              ((1, 1), np.array(["a", "a\0", None], object), None)]
    actual, ref = _stores(constructor, 3, fields)
    _assert_result(actual.join_max([1, 1, 1], 3), ref.join_max([1, 1, 1], 3), constructor)


def test_group_max_observes_foreign_key_failures(constructor):
    class Key:
        remaining = None

        def __hash__(self):
            if self.remaining is not None:
                self.remaining -= 1
                if self.remaining == 0:
                    raise LookupError("key refused during grouping")
            return 1

    def run(native):
        key = Key()
        values = np.array([3., 1., 9.])
        cols = {key: values}
        store = constructor(3)
        store.put(key, values)
        key.remaining = 4
        if native:
            return store.join_max([0, 0, 0], 1)
        result = {key: np.full(1, np.nan)}
        textual = key in set()
        assert not textual
        target = next(iter(result.values()))
        for row, group in enumerate([0, 0, 0]):
            value = cols[key][row]
            if np.isnan(target[group]) or value > target[group]:
                target[group] = value
        return result

    _same_error(lambda: run(True), lambda: run(False))


def test_group_max_preserves_the_first_zero_of_each_sign(constructor):
    fields = [("x", np.array([0., -0., -0., 0.]), None)]
    actual, ref = _stores(constructor, 4, fields)
    groups = [1, 0, 1, 0]
    _assert_result(actual.join_max(groups, 2), ref.join_max(groups, 2), constructor)


def test_text_bytes_survive_until_explicit_column_export(constructor):
    class Encoded(str):
        def encode(self, encoding):
            return b"x\xed\xa0\x80"

    text = [Encoded("a"), "w", ""]
    store = constructor(3)
    store.put("s", np.array(text, object))
    ref = _Reference(3, {"s": np.array([v.encode("utf8") for v in text], object)})
    for operation in (lambda p: p.copy(), lambda p: p.select([0, 0]),
                      lambda p: p.concat(None), lambda p: p.join_max([0, 0, 0], 1)):
        actual = operation(store)
        raw = operation(ref).cols["s"]
        _same_error(lambda: actual.column("s"), lambda: [v.decode("utf8") for v in raw])
    _assert_result(store.select([1, 2]), _Reference(2, {"s": np.array(["w", ""], object)}),
                   constructor)


@pytest.mark.parametrize("rows", [[-1], [0, 2], [[-1]], [8, "bad"], [2 ** 100]])
def test_select_conversion_and_bounds_without_columns(constructor, rows):
    actual, ref = _stores(constructor, 2, [])
    _same_error(lambda: actual.select(rows), lambda: ref.select(rows))


@pytest.mark.parametrize("group,count", [
    ([-1], 2), ([0, 3], -1), ([-1, 0], 2), ([0, 2 ** 31], 2),
    ([["1", "-1"]], -1), (["bad", "1"], -1), ([0, 0], 2),
])
def test_join_validation_precedes_property_name_ordering(constructor, group, count):
    fields = [("x", np.array([1, 2]), None), (3, np.array([3, 4]), None)]
    actual, ref = _stores(constructor, 2, fields)
    _same_error(lambda: actual.join_max(group, count), lambda: ref.join_max(group, count))


def test_concat_import_precedes_sorted_kind_conflicts(constructor):
    left, ref_left = _stores(constructor, 1, [(k, np.array([0.]), None) for k in ("z", "a")])
    right, ref_right = _stores(constructor, 1, [(k, np.array([""], object), None) for k in ("z", "a")])
    _same_error(lambda: left.concat(right), lambda: ref_left.concat(ref_right))

    class WrongLength:
        size = 1

        def names(self):
            return ["a", "z"]

        def column(self, name):
            return np.array(["bad kind"], object) if name == "a" else np.array([], float)

    _same_error(lambda: left.concat(WrongLength()), lambda: ref_left.concat(WrongLength()))
    _assert_result(left, ref_left, constructor)
    _assert_result(right, ref_right, constructor)
