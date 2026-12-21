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
"""Differential tests for numeric property ownership, admission and public exports."""

import numpy as np
import pytest

from davinci._kernel import NumericProps
from davinci.settings import settings


@pytest.fixture(autouse=True)
def cpu_route(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def as_column(values, size):
    if isinstance(values, np.ndarray) and values.ndim == 1:
        if len(values) != size:
            raise ValueError("a property column has one value per row")
        if values.dtype == object:
            return values.astype(object), "string"
        return values.astype(np.float64), "number"
    if isinstance(values, str):
        out = np.empty(size, dtype=object)
        out.fill(values)
        return out, "string"
    if not isinstance(values, (bool, int, float, np.number)):
        raise TypeError("properties must be numbers or strings")
    return np.full(size, float(values), dtype=np.float64), "number"


class Reference:
    """Model the property store with Python mappings and independent columns."""

    def __init__(self, size):
        if size < 0:
            raise ValueError("negative property row count")
        self.size = size
        self.columns = {}

    def __bool__(self):
        return bool(self.columns)

    def put(self, name, values, present=None):
        col, kind = as_column(values, self.size)
        mask = np.ones(self.size, np.uint8) if present is None else np.ascontiguousarray(present, dtype=np.uint8)
        if mask.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {mask.ndim})")
        if len(mask) != self.size:
            raise ValueError("property presence length mismatch")
        # The name is admitted after the mask and before the first text encoder.
        self.columns.get(name)
        if kind == "string":
            data = [v.encode("utf8") if m and v is not None else None for v, m in zip(col, mask)]
        else:
            data = np.where(mask, col, np.nan)
        self.columns[name] = kind, data

    def drop(self, name):
        if name in self.columns:
            del self.columns[name]

    def names(self):
        return sorted(self.columns)

    def kind(self, name):
        return self.columns[name][0] if name in self.columns else None

    def column(self, name):
        if name not in self.columns:
            return None
        kind, data = self.columns[name]
        if kind == "string":
            return np.array([v.decode("utf8") if v is not None else None for v in data], dtype=object)
        return data.copy()

    def missing(self, name):
        return np.full(self.size, np.nan, dtype=np.float64)

    @property
    def _cols(self):
        return {name: self.column(name) for name in self.names()}

    @property
    def _kinds(self):
        return {name: self.kind(name) for name in self.names()}

    def as_dict(self):
        result = {}
        for name in self.names():
            col = self.column(name)
            result[name] = [None if col.dtype != object and np.isnan(v) else v for v in col.tolist()]
        return result

    @classmethod
    def from_props(cls, props, size=0, numeric_only=True):
        if isinstance(props, cls):
            if numeric_only and any(kind == "string" for kind, _ in props.columns.values()):
                raise NotImplementedError("native row admission requires numbers")
            return props
        if props is None:
            return cls(size)
        if numeric_only and any(props.kind(name) != "number" for name in props.names()):
            raise NotImplementedError("native row properties require numbers")
        out = cls(props.size)
        for name in props.names():
            out.put(name, props.column(name))
        return out


def assert_column(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def assert_store(actual, expected):
    assert actual.size == expected.size
    assert bool(actual) == bool(expected)
    assert actual.names() == expected.names()
    assert list(actual._kinds.items()) == list(expected._kinds.items())
    assert list(actual.as_dict().items()) == list(expected.as_dict().items())
    exported = actual._cols
    assert list(exported) == expected.names()
    for name, col in expected._cols.items():
        assert actual.kind(name) == expected.kind(name)
        assert_column(actual.column(name), col)
        assert_column(exported[name], col)
        exported[name][:] = 0
        assert_column(actual.column(name), col)
    assert actual.kind("absent") is actual.column("absent") is None
    assert_column(actual.missing([]), expected.missing([]))


def refusal(function, *args):
    with pytest.raises(Exception) as error:
        function(*args)
    return type(error.value), str(error.value)


@pytest.mark.parametrize("size", [0, 1, 6])
def test_put_replace_drop_and_detached_exports(size):
    numbers = np.resize(np.array([-0., 2**31 - 1, -2**31, np.nan, np.inf, -np.inf]), size)
    words = np.resize(np.array(["", "s\0a", None, "雪", "é", "é"], dtype=object), size)
    mask = np.resize(np.array([1, 2, 1, 0, 0, 5], dtype=np.uint8), size)
    actual, expected = NumericProps(size), Reference(size)
    assert_store(actual, expected)
    for name, values, present in [("z", numbers, None), ("b", words, None), ("z", words, mask),
                                  ("a", np.int32(-2**31), None), ("b", numbers, mask), ("", "雪", None)]:
        assert actual.put(name, values, present) is expected.put(name, values, present) is None
        assert_store(actual, expected)
    snapshots = actual._cols
    reference = expected._cols
    words[:] = "changed"
    numbers[:] = 91
    mask[:] = 0
    for name in ("b", "z", "b", "", "a"):
        assert actual.drop(name) is expected.drop(name) is None
        assert_store(actual, expected)
    for key in snapshots:
        assert_column(snapshots[key], reference[key])
    actual.put("z", True)
    expected.put("z", True)
    assert_store(actual, expected)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, ">f8", np.float32])
def test_strided_values_and_nonboolean_masks(dtype):
    raw = np.array([-2**31, 7, 2**31 - 1, 5, 0, 3], dtype=dtype)
    mask = np.array([2, 55, 0, 55, 255, 11], np.uint8)
    actual, expected = NumericProps(3), Reference(3)
    for store in (actual, expected):
        store.put("p", raw[-2::-2], mask[::2])
    raw[:] = 32
    mask[:] = 255
    assert_store(actual, expected)


def test_unicode_name_order_and_detached_dictionaries():
    actual, expected = NumericProps(1), Reference(1)
    for key in ("\udfff", "\x00", "雪", "\U00010000", "\ud800", "\ue000", ""):
        actual.put(key, 1)
        expected.put(key, 1)
    assert_store(actual, expected)


def test_hash_equality_and_sorting_of_property_names():
    actual, expected = NumericProps(1), Reference(1)
    for store in (actual, expected):
        store.put(3, "three")
        store.put(1, "one")
        store.put(True, 1.0)
    assert_store(actual, expected)
    for store in (actual, expected):
        store.put("x", False)
    for method in ("names", "as_dict"):
        assert refusal(getattr(actual, method)) == refusal(getattr(expected, method))
    for name in ("x", 3, True):
        actual.drop(name)
        expected.drop(name)
    assert_store(actual, expected)


@pytest.mark.parametrize("value,mask", [
    (np.arange(2), [[2]]), (np.array(["bad"]), [1]), ({"bad"}, []), (np.array([2, 3, 4]), [[1, 2, 3]]),
    (np.array(["\ud800", "a", "b"], object), [1]), (np.array([None, 12, "\ud800"], object), [1, 1, 1]),
    (np.array(["\ud800", 12, None], object), [1, 1, 1]), (np.zeros((3, 1)), [1, 0, 0])])
def test_put_refusals_and_first_error(value, mask):
    assert refusal(NumericProps(3).put, "x", value, mask) == refusal(Reference(3).put, "x", value, mask)


@pytest.mark.parametrize("method", ["kind", "column", "drop"])
def test_unhashable_name_refusal(method):
    assert refusal(getattr(NumericProps(1), method), []) == refusal(getattr(Reference(1), method), [])


def test_invalid_name_precedes_encoding_and_follows_mask_admission():
    values = np.array(["\ud800"], object)
    for present in ([1], [], [[1]]):
        assert refusal(NumericProps(1).put, [], values, present) == refusal(Reference(1).put, [], values, present)


def test_constructor_and_native_import():
    for size in (0, 3):
        assert_store(NumericProps.from_props(None, size), Reference.from_props(None, size))
    assert refusal(NumericProps, -1) == refusal(Reference, -1)
    assert refusal(NumericProps.from_props, None, -1) == refusal(Reference.from_props, None, -1)
    for cls in (NumericProps, Reference):
        base = cls(2)
        base.put("n", 11)
        assert cls.from_props(base, -1) is base
        base.put("s", "x")
        assert cls.from_props(base, -1, False) is base
        assert refusal(cls.from_props, base, -1) == (NotImplementedError, "native row admission requires numbers")


def test_reinitialize_releases_old_schema_and_retains_export():
    actual, expected = NumericProps(3), Reference(3)
    for store in (actual, expected):
        store.put("old", 17)
    saved = actual.column("old")
    assert refusal(actual.__init__, -1) == refusal(expected.__init__, -1)
    assert_store(actual, expected)
    for store in (actual, expected):
        store.__init__(1)
        store.put("new", "")
    assert_store(actual, expected)
    assert_column(saved, np.full(3, 17.))


def test_strict_decode_refuses_first_sorted_invalid_column():
    class Encoded(str):
        def encode(self, encoding):
            return b"bad\xff" if self == "last" else b"\xfe"

    actual, expected = NumericProps(2), Reference(2)
    for store in (actual, expected):
        store.put("z", np.array(["last", Encoded("last")], object))
        store.put("a", np.array([Encoded("first"), None], object))
    assert refusal(actual.column, "z") == refusal(expected.column, "z")
    assert refusal(lambda: actual._cols) == refusal(lambda: expected._cols)
    assert refusal(actual.as_dict) == refusal(expected.as_dict)


def test_store_subclass_exports_dispatch_public_accessors():
    def exports(cls):
        class Store(cls):
            def names(self):
                return ["second", "first"]

            def kind(self, name):
                return "kind-" + name

            def column(self, name):
                if name == "second":
                    return np.array([np.nan])
                return np.array(["one"], dtype=object)

        store = Store(1)
        return store._cols, store._kinds, store.as_dict()

    actual, expected = exports(NumericProps), exports(Reference)
    assert list(actual[0]) == list(expected[0])
    for name in expected[0]:
        assert_column(actual[0][name], expected[0][name])
    for got, want in zip(actual[1:], expected[1:]):
        assert list(got.items()) == list(want.items())


class Foreign:
    """Record validation and export order at the foreign-store boundary."""

    def __init__(self, columns, kinds, size=3):
        self.columns, self.kinds = columns, kinds
        self._size = size
        self.events = []

    def names(self):
        self.events.append("names")
        return iter(self.columns)

    @property
    def size(self):
        self.events.append("size")
        return self._size

    def kind(self, name):
        self.events.append(("kind", name))
        return self.kinds[name]

    def column(self, name):
        self.events.append(("column", name))
        return self.columns[name]


@pytest.mark.parametrize("strict,bad,kind", [(True, True, "string"), (False, True, "other"),
                                             (True, False, "number"), (False, False, "string")])
def test_foreign_import_preflight_and_read_order(strict, bad, kind):
    columns = {"z": np.array([1]) if bad else np.array([1, 0, 1], np.int32),
               "a": np.array(["雪", None, ""], dtype=object) if kind == "string" else np.int64(2)}
    kinds = {"z": "number", "a": kind}
    left, right = Foreign(columns, kinds), Foreign(columns, kinds)
    if bad:
        assert refusal(NumericProps.from_props, left, -1, strict) == refusal(Reference.from_props, right, -1, strict)
    else:
        assert_store(NumericProps.from_props(left, -1, strict), Reference.from_props(right, -1, strict))
    assert left.events == right.events


def test_foreign_duplicate_names_import_each_occurrence():
    class Repeated(Foreign):
        def names(self):
            self.events.append("names")
            return iter(("z", "a", "z"))

        def column(self, name):
            count = len(self.events)
            self.events.append(("column", name))
            return count

    left, right = (Repeated({}, {"z": "number", "a": "number"}) for _ in range(2))
    assert_store(NumericProps.from_props(left), Reference.from_props(right))
    assert left.events == right.events
