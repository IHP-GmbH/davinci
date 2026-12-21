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
"""Selected pairs, labels, ring windows and coordinate metadata."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel
from davinci.arrays import EdgePairArray, TextArray
from davinci.layer import Layer
from test_layer import Registry

pytestmark = pytest.mark.host


def _ref(owner, rows):
    layout = owner.layout
    owner._register(layout.store, False)
    ref = Layer(owner.lay_type + "_ref", owner.layer, owner.datatype, layout=layout)
    ref._ref_base_id, ref._index_ref = owner.lay_id, np.array(rows, "i8")
    return ref


@pytest.mark.parametrize("dtype", ["i4", "i8"])
@pytest.mark.parametrize("ids", [[], [2], [2, 0, 2]])
@pytest.mark.parametrize("native,flags", [(False, None), (True, None), (False, [1, 1, 0]), (True, [1, 0, 1])])
def test_pair_columns_keep_order_and_optional_symmetry(dtype, ids, native, flags):
    values = np.array([-2**31, 0, 2**31-1], dtype)
    columns = (values, values[::-1]) * 4
    sym = None if flags is None else np.array(flags, bool)
    table = EdgePairArray(*columns, symmetric=sym)
    stored = _kernel.PairRows.from_array(table) if native else table
    owner = Layer("edge_pair", 2, 6, edge_pair_array=stored, layout=Registry())
    ref = _ref(owner, ids)
    out = ref.edge_pair_array
    assert ref.coord_dtype == values.dtype
    for name, array in zip(EdgePairArray.__slots__, columns):
        actual = getattr(out, name)
        assert actual.dtype == array.dtype
        np.testing.assert_array_equal(actual, array[ids])
    if sym is None:
        assert out.symmetric is None
    else:
        assert out.symmetric.dtype == sym.dtype
        np.testing.assert_array_equal(out.symmetric, sym[ids])


def test_deferred_text_uses_captured_rows_and_live_strings():
    labels = ["é", "same", "same"]
    calls = []

    def load():
        calls.append(1)
        return labels

    x = np.array([-2**31, 0, 2**31-1], "i4")
    ct = np.array([3, 2, 1], "u4")
    base = Layer("text", 3, 1, text_array=TextArray(ct, x, x[::-1], load), layout=Registry())
    ref = _ref(base, [2, 0, 2])
    old = ref.index_ref
    out = ref.text_array
    for got, want in zip((out.cell_trans_id, out.x, out.y), (ct[old], x[old], x[::-1][old])):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    assert calls == [] and base.coord_dtype == x.dtype
    old[0] = 1
    labels[1] = "edited"
    ref._index_ref = np.array([0], "i8")
    assert out.text == [labels[i] for i in old]
    assert out.text is out.text and calls == [1]


@pytest.mark.parametrize("rows", [None, [], [1], [2, 0, 2]])
def test_ring_windows_and_vertex_selection(rows):
    x = np.array([0, 2**31-1, -2**31, 7, 7], "i4")
    y = x[::-1].copy()
    counts = np.array([0, 3, 2], "u4")

    class Polygon(Layer):
        pass

    owner = Polygon.from_vertices(1, 0, x, y, counts, layout=Registry())
    if rows is None:
        layer = owner
    else:
        layer = Polygon("polygon_ref", 1, 0, layout=owner.layout)
        layer._ref_base_id, layer._index_ref = owner.lay_id, np.array(rows, "i8")
    selected = np.arange(3) if rows is None else np.array(rows, "i8")
    starts = np.r_[0, counts.cumsum(dtype="i8")][:-1][selected]
    assert layer.sizes.dtype == counts.dtype and layer.starts.dtype == starts.dtype
    np.testing.assert_equal(layer.starts, starts)
    np.testing.assert_equal(layer.sizes, counts[selected])
    for i, (first, n) in enumerate(zip(starts, counts[selected])):
        points = np.column_stack((x[first:first+n], y[first:first+n]))
        answer = layer.vertices_of(i)
        assert answer.dtype == points.dtype
        np.testing.assert_equal(answer, points)
    for bound in (0, 2, 3):
        np.testing.assert_equal(layer.rows_with_vertices(at_least=bound), np.flatnonzero(counts[selected] >= bound))
        np.testing.assert_equal(layer.rows_with_vertices(-1, exactly=bound), np.flatnonzero(counts[selected] == bound))
    with pytest.raises(IndexError) as got:
        layer.vertices_of(len(selected))
    assert str(got.value) == f"polygon {len(selected)} out of range (layer holds {len(selected)})"


def test_variant_count_and_validation_order():
    cells = [3, 3, 9]
    parent = SimpleNamespace(cell_trans_columns=lambda: {"cell": cells})
    layer = Layer("polygon", 1, 0, layout=parent)
    assert layer._nct() == len(cells)
    cells.clear()
    assert layer._nct() == 0
    with pytest.raises(ValueError) as count:
        layer.rows_with_vertices(exactly=-1)
    assert str(count.value) == "give a nonnegative vertex count"
    with pytest.raises(AttributeError) as missing:
        _ = layer.coord_dtype
    assert str(missing.value) == "'NoneType' object has no attribute 'dtype'"
    layer._invalidate()
    with pytest.raises(RuntimeError) as stale:
        layer.rows_with_vertices(exactly=-1)
    assert str(stale.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                "that is now released. Read it again to get a live layer.")


def test_core_variant_count_and_projected_label_export(tmp_path):
    from test_py2cpp_full_cy04 import _layout, _text

    words = [b"dup", b"\xe2\x82", b"dup"]
    payload = b"".join(_text(i, w) for i, w in enumerate(words))
    layout = _layout(tmp_path, [("TOP", payload)])
    owner = layout.read_labels(7, 1)
    assert owner._nct() == len(layout.cell_trans_columns()["cell"])
    ref = owner.select([1, 2])
    texts = ref.text_array
    assert texts.text == [words[i].decode("utf-8", "replace") for i in (1, 2)]
    owner.text_array.text[2] = "updated"
    assert ref.text_array.text == [words[1].decode("utf-8", "replace"), "updated"]


def test_projection_refuses_bad_rows_before_later_missing_columns():
    x = np.array([0], "i4")
    table = EdgePairArray(*([x] * 8))
    table.a_y1 = None
    ref = _ref(Layer("edge_pair", 1, 0, edge_pair_array=table, layout=Registry()), [1])
    with pytest.raises(IndexError) as err:
        _ = ref.edge_pair_array
    assert str(err.value) == "column row outside bounds"


def test_lazy_text_refuses_invalid_selected_string_row():
    table = TextArray(np.zeros(2, "u4"), np.zeros(2, "i4"), np.zeros(2, "i4"), lambda: ["only"])
    ref = _ref(Layer("text", 1, 0, text_array=table, layout=Registry()), [1])
    projected = ref.text_array
    with pytest.raises(IndexError) as err:
        _ = projected.text
    assert str(err.value) == "text row outside bounds"


def test_packed_pair_projection_keeps_source_private_and_result_writable():
    coords = np.array([[0, 2, 5, 2, 5, 0, 0, 0], [0, 0, 5, 0, 5, 2, 0, 2]], "i4")
    flags = np.array([True, False])
    packed, _, _ = _kernel.port_p4_distance_filter(EdgePairArray(*coords.T, symmetric=flags), 2, 3, False, owned=True)
    source = EdgePairArray._from_native(packed)
    ref = _ref(Layer("edge_pair", 1, 0, edge_pair_array=source, layout=Registry()), [1, 0, 1])
    got = ref.edge_pair_array
    assert source._native_pairs is packed
    wanted = coords[[1, 0, 1]]
    for name, col in zip(EdgePairArray.__slots__, wanted.T):
        np.testing.assert_equal(getattr(got, name), col)
    np.testing.assert_equal(got.symmetric, flags[[1, 0, 1]])
    got.a_x1[0] = 75
    assert ref.edge_pair_array.a_x1[0] == wanted[0, 0]
    assert source._native_pairs is packed


def test_vertex_window_interprets_boolean_count_as_a_scalar():
    class Polygon(Layer):
        pass

    x = np.arange(7, dtype="i4")
    layer = Polygon.from_vertices(1, 0, x, x, [7])
    counts = np.array([7], "u1").view(bool)
    layer._sizes = _kernel.facade_column(counts, _native=True)
    length = int(counts[0])
    np.testing.assert_equal(layer.vertices_of(0), np.column_stack((x[:length], x[:length])))
