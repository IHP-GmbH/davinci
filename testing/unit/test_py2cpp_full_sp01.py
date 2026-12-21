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
"""Differential tests for native array tables and their mutable public columns."""

import gc
from copy import copy

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout
from davinci.arrays import (BBoxArray, EdgeArray, EdgePairArray, InteractionArray,
                            LatticeInteractionArray)
from davinci.arrays.edge import native_column
from _deliberate import set_header

pytestmark = pytest.mark.host

FIELDS = {
    BBoxArray: ("x_ll", "y_ll", "x_ur", "y_ur", "has"),
    EdgeArray: ("poly_id", "x1", "y1", "x2", "y2"),
    EdgePairArray: ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2", "symmetric"),
    InteractionArray: ("pid_1", "pid_2"),
    LatticeInteractionArray: ("pid_1", "pid_2", "aref", "dcol", "drow", "cell"),
}
KINDS = {"bool", "uint8", "int32", "uint32", "int64", "uint64", "float64", "int8", "int16", "uint16"}


def ref_column(value):
    if value is None:
        return None
    base = value
    while isinstance(base, memoryview) or type(base).__module__ == "numpy" and getattr(base, "base", None) is not None:
        base = base.obj if isinstance(base, memoryview) else base.base
    # Engine memory: a type of davinci._core or of davinci._kernel, whose types now live in
    # its parts (davinci._kernel_<part>, all in the one shared object).
    module = type(base).__module__
    if module in ("davinci._core", "davinci._kernel") or module.startswith("davinci._kernel_"):
        return value
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    col = np.asarray(value)
    if col.ndim != 1 or col.dtype.name not in KINDS:
        raise TypeError("expected a one-dimensional numeric column")
    return col.view(col.dtype.newbyteorder("=")).copy()


def ref_edges(values):
    facts = []
    for name, col in zip(FIELDS[EdgeArray], values):
        shape, dtype = getattr(col, "shape", None), getattr(col, "dtype", None)
        if shape is None or dtype is None:
            raise TypeError(f"EdgeArray {name} must be an array column")
        if len(shape) != 1:
            raise ValueError(f"EdgeArray {name} must be one-dimensional, got {tuple(shape)}")
        facts.append((int(shape[0]), str(dtype)))
    lengths, dtypes = zip(*facts)
    if len(set(lengths)) != 1:
        raise ValueError("EdgeArray columns must have equal lengths")
    if dtypes[0] != "int64":
        raise TypeError("EdgeArray poly_id must be int64")
    if len(set(dtypes[1:])) != 1 or dtypes[1] not in ("int32", "int64"):
        raise TypeError("EdgeArray coordinates must share int32 or int64")


def ref_table(cls, values):
    if cls is EdgeArray:
        ref_edges(values)
    if cls is EdgePairArray and len(values) == 8:
        values = (*values, None)
    return {name: ref_column(col) for name, col in zip(FIELDS[cls], values)}


def ref_box(cols, row):
    if not bool(cols["has"][row]):
        return None
    return tuple(int(cols[name][row]) for name in FIELDS[BBoxArray][:4])


def ref_reduce(values, unique=False):
    col = np.asarray(values)
    if col.ndim != 1 or col.dtype.name not in KINDS:
        raise TypeError("expected a one-dimensional numeric column")
    col = col.view(col.dtype.newbyteorder("="))
    if col.dtype.kind == "b":
        col = col.view("u1")
    if col.size and col.dtype.kind == "f":
        raise ValueError("expected an integer column")
    if col.dtype.kind == "u" and col.size and int(col.max()) > (1 << 63) - 1:
        raise OverflowError("integer exceeds int64")
    if unique:
        return len(set(map(int, col)))
    total = sum(map(int, col))
    if not -(1 << 63) <= total < (1 << 63):
        raise OverflowError("sum overflow")
    return total


def outcome(call):
    try:
        return ("ok", call())
    except Exception as exc:
        return type(exc), str(exc)


def inputs(cls, n, dtype=np.int32):
    limits = np.iinfo(dtype)
    coords = np.array([limits.min, 0, 0, limits.max], dtype=dtype)[:n]
    ids = np.array([4, 4, 0, 9], dtype=np.int64)[:n]
    flags = np.array([True, False, True, True])[:n]
    return {
        BBoxArray: (coords, coords[::-1], coords, coords, flags),
        EdgeArray: (ids, coords, coords[::-1], coords, coords),
        EdgePairArray: (coords, coords, ids, coords, ids, coords, coords, coords, flags),
        InteractionArray: (ids, ids[::-1]),
        LatticeInteractionArray: (ids, coords, ids, coords[::-1], coords, ids),
    }[cls]


@pytest.mark.parametrize("cls", FIELDS)
@pytest.mark.parametrize("n", [0, 1, 4])
@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_table_columns_and_inspection(cls, n, width):
    values = inputs(cls, n, width)
    expected = ref_table(cls, values)
    actual = cls(*values)
    assert actual.size == len(actual) == n
    if cls is BBoxArray:
        assert actual._occupied() == ref_reduce(expected["has"])
        for row in range(-n - 1, n + 1):
            assert outcome(lambda: actual.of(row)) == outcome(lambda: ref_box(expected, row))
        assert repr(actual) == f"<BBoxArray variants={n} occupied={ref_reduce(expected['has'])}>"
    elif cls is LatticeInteractionArray:
        arrays = ref_reduce(expected["aref"], True)
        assert actual._array_count() == arrays
        assert repr(actual) == f"<LatticeInteractionArray rows={n} arrays={arrays}>"
    elif cls is InteractionArray:
        assert repr(actual) == f"<InteractionArray pairs={n}>"
    else:
        name, unit = ("x1", "edges") if cls is EdgeArray else ("a_x1", "pairs")
        assert actual.dtype == expected[name].dtype
        assert repr(actual) == f"<{cls.__name__} {unit}={n} coord={actual.dtype}>"
    for name, col in expected.items():
        exported = getattr(actual, name)
        assert exported is getattr(actual, name)
        assert exported.dtype == col.dtype
        np.testing.assert_array_equal(exported, col)
    if n:
        values[0][0] = 7
        np.testing.assert_array_equal(getattr(actual, FIELDS[cls][0]), expected[FIELDS[cls][0]])


@pytest.mark.parametrize("values", [
    ([], np.ones((1, 2)), None, None, None),
    (np.ones((1, 1)), None, None, None, None),
    (np.ones(3), np.ones((2, 0)), None, None, None),
    (np.ones(3), np.ones(2), np.ones(2), np.ones(2), []),
    (np.ones(3), np.ones(2), np.ones(2), np.ones(2), np.ones(2)),
    (np.ones(2), np.ones(2), np.ones(2), np.ones(2), np.ones(2)),
    (np.zeros(1, "i8"), np.ones(1, "i4"), np.ones(1, "i4"), np.ones(1, "i8"), np.ones(1, "i4")),
])
def test_edge_refusal_order(values):
    expected = outcome(lambda: ref_table(EdgeArray, values))
    assert expected[0] in (ValueError, TypeError)
    assert outcome(lambda: EdgeArray(*values)) == expected


@pytest.mark.parametrize("cls", FIELDS)
def test_first_bad_conversion_and_partial_reinitialization(cls):
    field_names = FIELDS[cls]
    groups = {
        BBoxArray: (2, 2, 1), EdgeArray: (1, 2, 2), EdgePairArray: (4, 4, 1),
        InteractionArray: (1, 1), LatticeInteractionArray: (1, 1, 1, 1, 1, 1),
    }[cls]
    original = tuple(np.array([i], dtype="i8") for i in range(len(field_names)))
    for refused in range(len(original)):
        events = []

        class Bad:
            dtype = np.dtype("int64")
            shape = (1,)

            def __init__(self, field):
                self.field = field

            def __array__(self, *args, **kwargs):
                events.append(self.field)
                raise ValueError(f"column {self.field} refused")

        values = tuple(col + 50 if i < refused else Bad(i) for i, col in enumerate(original))
        expected = outcome(lambda: ref_table(cls, values))
        assert events == [refused]
        events.clear()
        table = cls(*original)
        assert outcome(lambda: table.__init__(*values)) == expected
        assert events == [refused]
        committed = max(end for end in (0, *np.cumsum(groups)) if end <= refused)
        for i, name in enumerate(field_names):
            np.testing.assert_array_equal(getattr(table, name), values[i] if i < committed else original[i])


@pytest.mark.parametrize("value", [None, [1], [], np.arange(9, dtype=">i4")[::-2],
                                   np.array([2**64 - 1], dtype="u8"), np.array([np.nan]),
                                   np.arange(8, dtype="i2")[::3], np.ones((0, 3)), np.ones(2, dtype="f4")])
def test_public_native_column(value):
    expected = outcome(lambda: ref_column(value))
    actual = outcome(lambda: native_column(value))
    if expected[0] != "ok" or expected[1] is None:
        assert actual == expected
        return
    result = actual[1]
    np.testing.assert_array_equal(result, expected[1])
    assert result.dtype == expected[1].dtype and result.flags.writeable
    assert native_column(result) is result
    assert not np.shares_memory(result, np.asarray(value))


def test_nullable_columns_and_independent_lengths():
    pair = EdgePairArray(*([[1]] * 8))
    assert pair.symmetric is ref_table(EdgePairArray, ([1],) * 8)["symmetric"] is None
    for flags in (None, np.array([False, True, False])):
        values = (None, [], [5], [6, 7], flags)
        table, ref = BBoxArray(*values), ref_table(BBoxArray, values)
        assert outcome(lambda: table.size) == outcome(lambda: int(ref["has"].shape[0]))
        assert outcome(table._occupied) == outcome(lambda: ref_reduce(ref["has"]))
        for index in [0, 1, -1, 100, 2**80]:
            assert outcome(lambda: table.of(index)) == outcome(lambda: ref_box(ref, index))


@pytest.mark.parametrize("row", [0, -1, 2, 3, -4, np.int64(-1), True, None, 1.5,
                                 slice(1, 2), np.array([0, 2]), (0,), np.timedelta64(1, "D"), np.uint64(2**63), 2**80])
def test_box_indexing_and_scalar_conversion(row):
    values = ([2**64 - 1, 3, 8], [-2.75, np.nan, np.inf], [1], [-9, 5, 4], [1, 0, 1])
    values = (np.array(values[0], dtype="u8"), *values[1:])
    table, ref = BBoxArray(*values), ref_table(BBoxArray, values)
    assert outcome(lambda: table.of(row)) == outcome(lambda: ref_box(ref, row))


@pytest.mark.parametrize("value", [[], None, [0.5], [[1]], np.array([2**63], dtype="u8"),
                                   np.array([2**63 - 1, 1], dtype="i8"), [-1, 0, -1, 9],
                                   np.array([0, 2, 255], dtype="u1").view(bool)])
def test_reductions_after_slot_replacement(value):
    box = BBoxArray(None, None, None, None, None)
    lattice = LatticeInteractionArray([], [], None, [], [], [])
    box.has = lattice.aref = value
    assert outcome(box._occupied) == outcome(lambda: ref_reduce(value))
    assert outcome(lattice._array_count) == outcome(lambda: ref_reduce(value, unique=True))


def test_subclass_read_protocol():
    replacement = np.array([False, True])

    class MaskedBox(BBoxArray):
        __slots__ = ()

        def __getattribute__(self, name):
            if name == "has":
                return replacement
            return super().__getattribute__(name)

    table = MaskedBox([1, 2], [3, 4], [5, 6], [7, 8], None)
    assert table.size == replacement.size and table._occupied() == ref_reduce(replacement)
    assert table.of(0) is None and table.of(1) == (2, 4, 6, 8)


def test_shared_strided_views_survive_both_release_orders():
    root = native_column(np.arange(12, dtype=np.int32))
    source = root[::-3]
    source.setflags(write=False)
    a = InteractionArray(source, source)
    b = BBoxArray(source, source, source, source, [1] * source.size)
    expected = ref_table(BBoxArray, (source, source, source, source, [1] * source.size))
    assert a.pid_1 is a.pid_2 is b.x_ll is source
    assert b.of(-1) == ref_box(expected, -1)
    del source, expected, b
    root[-1] = -27
    view = a.pid_1
    assert np.shares_memory(root, view)
    del root, a
    gc.collect()
    assert view.strides == (-12,) and not view.flags.writeable
    np.testing.assert_array_equal(view, [-27, 8, 5, 2])


def test_mutable_headers_and_slot_rebinding():
    table = BBoxArray(*inputs(BBoxArray, 4))
    expected = ref_table(BBoxArray, inputs(BBoxArray, 4))
    held = table.has
    set_header(held, shape=(2, 2))
    set_header(expected["has"], shape=(2, 2))
    assert table.size == int(expected["has"].shape[0])
    assert outcome(lambda: table.of(0)) == outcome(lambda: ref_box(expected, 0))
    assert outcome(table._occupied) == outcome(lambda: ref_reduce(expected["has"]))
    set_header(held, shape=(4,))
    set_header(expected["has"], shape=(4,))
    twin = copy(table)
    assert twin.has is held
    twin.has = [False]
    assert twin.of(0) is None and table.of(0) == ref_box(expected, 0)
    del table.x_ll
    assert table.of(1) is None
    with pytest.raises(AttributeError, match="x_ll"):
        table.of(0)


@pytest.mark.parametrize("transform", [
    lambda a: a.reshape(3, 2)[:, ::-1], lambda a: a[1:2].reshape(()),
    lambda a: a.view("M8[s]")[::-1], lambda a: a.view([("left", "i4"), ("right", "i4")]),
])
def test_engine_view_shape_dtype_and_strides_survive_release(transform):
    root = native_column(np.arange(6, dtype="i8"))
    view = transform(root)
    model = ref_table(InteractionArray, (view, view))
    expected = model["pid_1"].copy()
    count = outcome(lambda view=view: int(view.shape[0]))
    dtype, strides = view.dtype, view.strides
    table = InteractionArray(view, view)
    del model, view
    gc.collect()
    assert outcome(lambda table=table: table.size) == count
    assert table.pid_1 is table.pid_2
    got = table.pid_1
    assert got.dtype == dtype and got.strides == strides
    assert np.shares_memory(got, root)
    del table, root
    np.testing.assert_array_equal(got, expected)


def test_scalar_inspection_does_not_export_columns(monkeypatch):
    box = BBoxArray(*inputs(BBoxArray, 4))
    edge = EdgeArray(*inputs(EdgeArray, 4))
    pair = EdgePairArray(*inputs(EdgePairArray, 4))
    lattice = LatticeInteractionArray(*inputs(LatticeInteractionArray, 4))
    expected = ref_box(ref_table(BBoxArray, inputs(BBoxArray, 4)), -1)

    def unexpected(*args, **kwargs):
        raise AssertionError("scalar inspection exported a column")

    monkeypatch.setattr(np, "asarray", unexpected)
    assert box.of(-1) == expected and box._occupied() == 3
    assert lattice._array_count() == 3 and edge.size == pair.size == 4
    assert edge.dtype == pair.dtype == np.dtype("int32")


def test_core_pin_and_issued_columns_survive_forget(tmp_path):
    path = tmp_path / "pinned-boxes.gds"
    outline = [(0, 0), (0, 20), (10, 20), (10, 0), (0, 0),
               (2, 3), (7, 3), (7, 9), (2, 9), (2, 3)]
    shape = gds.boundary(1, 0, outline)
    path.write_bytes(gds.library(gds.structure("TOP", shape)))
    layout = Layout(path)
    layer = layout.read_layer(1)
    pin = layout._column_token(1, 0, "x")
    coords = layer.x.copy()
    variant = int(layer.polygon_array.cell_trans_id[0])
    extent = (int(coords.min()), int(layer.y.min()), int(coords.max()), int(layer.y.max()))
    assert layer.local_bbox_array.of(variant) == layer.deep_bbox_array.of(variant) == extent
    flags = np.ones(coords.size, dtype=bool)
    table = BBoxArray(pin, pin, pin, pin, flags)
    ref = ref_table(BBoxArray, (coords, coords, coords, coords, flags))
    assert table.of(-1) == ref_box(ref, -1)
    assert np.shares_memory(table.x_ll, layer.x)
    assert layout._forget(1, 0, "polygon")
    view = table.y_ll
    assert table.of(0) == ref_box(ref, 0)
    with pytest.raises(RuntimeError) as stale:
        InteractionArray(pin, pin)
    assert str(stale.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                "that is now released. Read it again to get a live layer.")
    del layer, layout, table, pin
    gc.collect()
    np.testing.assert_array_equal(view, coords)
