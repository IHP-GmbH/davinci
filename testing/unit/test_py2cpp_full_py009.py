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
"""Layer identity, vertex admission, shared storage and run-width promotion."""

import copy
import gc
import pickle

import numpy as np
import pytest

from davinci import _kernel
from davinci.cpproute import CppLayer
from davinci.layer import LAYER_TYPES, Layer, _is_narrow, _record_at_run_width, _widened
from test_layer import Registry
from test_py2cpp_full_f0 import _open
from test_py2cpp_full_py007 import polygon_owner

pytestmark = pytest.mark.host


def _copied(x, y, sizes):
    if str(x.dtype).rsplit(".", 1)[-1] not in ("int32", "int64"):
        raise TypeError("coordinates must hold int32 or int64 values")
    arrays = []
    for value in (x, y, sizes):
        a = np.zeros(len(x), dtype="i8") if value is None else np.asarray(value)
        if a.ndim != 1:
            raise ValueError("native columns must be one-dimensional")
        if a.size and (a.dtype.kind not in "biu" or not a.dtype.isnative):
            raise TypeError("native columns must hold integers")
        arrays.append(a.astype("i8"))
    xx, yy, ss = arrays
    if len(xx) != len(yy):
        raise ValueError("ring columns must have equal lengths")
    total = 0
    for n in map(int, ss):
        total += n
        if n < 0 or total > len(xx):
            raise ValueError("invalid ring size")
    if total != len(xx):
        raise ValueError("ring sizes do not match vertices")
    if x.dtype == np.int32 and np.any((yy < -2**31) | (yy >= 2**31)):
        raise OverflowError("generated coordinate leaves the run's 32-bit width")
    return xx.astype(x.dtype), yy.astype(x.dtype), ss


@pytest.mark.parametrize("x,y,sizes", [
    (np.array([], "i4"), [], []), (np.array([2**31-1], "i4"), [-2**31], [1]),
    (np.arange(6, dtype="i8")[::-2], np.array([9, 8, 7], "u2"), [1, 2]),
    (np.array([0], "i4"), np.array([2**31], "i8"), np.array([1])),
    (np.array([0], "i4"), np.array([2**31], "i8"), np.array([-1])),
    (np.array([0], "i4"), np.array([], "i8"), np.array([-1])),
    (np.array([0], "i4"), [[0.]], [-1]), (np.array([0], "i4"), [0], [1.5]),
    (np.array([0.], "f8"), [[1]], [-1]), (np.array([0], "i4"), [0], [0]),
    (np.array([4], "i4"), None, [1]),
])
def test_owned_vertex_stream(x, y, sizes):
    try:
        expected = _copied(x, y, sizes)
    except Exception as want:
        with pytest.raises(type(want)) as got:
            Layer.from_vertices(1, 0, x, y, sizes, copy=True)
        assert type(got.value) is type(want) and str(got.value) == str(want)
    else:
        out = Layer.from_vertices(1, 0, x, y, sizes, copy=True)
        for got, want in zip((out.x, out.y, out.sizes), expected):
            assert got.dtype == want.dtype
            np.testing.assert_equal(got, want)
        assert not np.shares_memory(out.x, x)


def _metadata(sizes):
    total, offsets = 0, [0]
    for value in map(int, sizes):
        if value < 0:
            raise ValueError("negative ring size")
        total += value
        if total > 2**63 - 1:
            raise OverflowError("generated coordinate leaves int64")
        offsets.append(total)
    if any(int(n) > 2**32-1 for n in sizes):
        raise OverflowError("row metadata exceeds uint32")
    return np.array(offsets, "i8"), np.zeros(len(sizes), "u4"), np.array(sizes, "u4")


@pytest.mark.parametrize("sizes", [[], [1], [0, 0], [2**32], [2**32, -1], [2**63-1, 1]])
def test_generated_metadata_and_registration(sizes):
    registry = Registry()
    try:
        expected = _metadata(sizes)
    except (ValueError, OverflowError) as want:
        with pytest.raises(type(want)) as got:
            Layer.from_vertices(7, 2, np.array([0], "i4"), np.array([0], "i4"), sizes, layout=registry)
        assert type(got.value) is type(want) and str(got.value) == str(want)
        assert len(registry.store) == 0
    else:
        out = Layer.from_vertices(7, 2, np.array([0], "i4"), np.array([0], "i4"), sizes, layout=registry)
        assert registry.store.base(out.lay_id).polygon_array is out.polygon_array
        for got, want in zip((out.offsets, out.polygon_array.cell_trans_id, out.polygon_array.vertex_count), expected):
            assert got.dtype == want.dtype
            np.testing.assert_equal(got, want)


def test_identity_errors_and_unset_slots():
    class Bad:
        def __init__(self, which):
            self.which = which

        def __int__(self):
            raise ArithmeticError(self.which)

    with pytest.raises(ValueError) as got:
        Layer("bad", Bad("layer"), Bad("datatype"))
    assert str(got.value) == f"lay_type must be one of {LAYER_TYPES}, got 'bad'"
    hollow = Layer.__new__(Layer)
    with pytest.raises(ArithmeticError, match="^layer$"):
        hollow.__init__("polygon", Bad("layer"), Bad("datatype"))
    assert not hollow._clean and not hasattr(hollow, "_valid")
    with pytest.raises(ArithmeticError, match="^datatype$"):
        hollow.__init__("text", 2**95, Bad("datatype"))
    assert hollow._layer == 2**95
    layer = Layer("polygon_ref", 2**95, -5)
    assert (layer._layer, layer._datatype, layer._valid, layer._raw) == (2**95, -5, True, False)
    assert layer._clean is False and layer._valid is True


def test_copy_claims_flags_and_hollow_identity():
    layer = polygon_owner()
    store = layer.layout.store
    ref = layer.select([1])
    ref._edge_owner_id = layer.lay_id
    before = store.claims(layer.lay_id)
    clone = copy.copy(ref)
    assert store.claims(layer.lay_id) == before + 2
    assert clone.x is ref.x and clone.index_ref is ref.index_ref
    clone._raw, clone._clean = True, True
    assert ref._raw is False and ref._clean is False
    del clone
    gc.collect()
    assert store.claims(layer.lay_id) == before
    region = _kernel.Region.from_rings(0, layer.x, layer.y, layer.sizes, merge=False)
    hollow = CppLayer.born("polygon", layer, region)
    second = copy.copy(hollow)
    for value in (hollow, second):
        with pytest.raises(AttributeError):
            object.__getattribute__(value, "_buffer_x")
        assert value._handle is region


def test_standalone_state_roundtrip():
    owner = Layer.from_vertices(2**95, -5, np.array([2, 9], "i4"), np.array([3, 1], "i4"), [2])
    owner._raw = True
    restored = pickle.loads(pickle.dumps(owner))
    assert (restored.layer, restored.datatype, restored._raw) == (2**95, -5, True)
    for column, expected in zip((restored.x, restored.y, restored.sizes), ([2, 9], [3, 1], [2])):
        np.testing.assert_array_equal(column, expected)


def test_generated_subclass_builds_facts_before_registration():
    calls = []

    class Projected(Layer):
        def _build_polygon_facts(self):
            calls.append(("facts", self._polygon_array.vertex_count.tolist(), self.lay_id))
            super()._build_polygon_facts()

    out = Projected.from_vertices(4, 0, np.array([2], "i4"), np.array([8], "i4"), [1], layout=Registry())
    assert calls == [("facts", [1], None)]
    assert out.layout.store.base(out.lay_id).x is out.x


@pytest.mark.parametrize("step", [1, 2, -1])
def test_borrowed_native_header_and_independent_copy(step):
    full = _kernel.facade_column(np.arange(8, dtype="i4"))
    x = full[::step]
    y = _kernel.facade_column(x, "int32")
    sizes = np.array([x.size])
    borrowed = Layer.from_vertices(1, 0, x, y, sizes)
    owned = Layer.from_vertices(1, 0, x, y, sizes, copy=True)
    assert borrowed.x is x and np.shares_memory(borrowed.x, full)
    x[0] = -2**31
    assert borrowed.x[0] == -2**31 and owned.x[0] != -2**31
    exported = borrowed.x
    del borrowed, x, full
    assert exported[0] == -2**31


def test_record_promotes_only_narrow_streams():
    layer = polygon_owner()
    ref = layer.select([0, 2])
    record = layer.layout.store.base(layer.lay_id)
    old = layer.x
    record.y = _kernel.facade_column(record.y, "int64")
    y = record.y
    layer.layout.coord_width = "int64"
    x = ref.x
    assert x is record.x and x is layer.x and record.y is y
    assert old.dtype == np.int32 and x.dtype == np.int64 and not np.shares_memory(x, old)
    np.testing.assert_equal(x, old.astype("i8"))
    assert _is_narrow(old) and not _is_narrow(None)
    np.testing.assert_equal(_widened(old), x)
    _record_at_run_width(record)
    assert record.x is x


def test_read_reference_export_survives_promotion_and_release(tmp_path):
    layout = _open(tmp_path)
    original = layout.read_layer(1)
    ref = Layer.select(original, [0, 2])
    narrow = ref.x
    expected = narrow.copy()
    assert np.shares_memory(narrow, original.x)
    layout.read_layer(2)
    wide = ref.x
    assert wide.dtype == np.int64 and narrow.dtype == np.int32
    layout.core._forget(1, 0, "polygon")
    np.testing.assert_equal(wide, expected)
    np.testing.assert_equal(narrow, expected)
    with pytest.raises(KeyError) as error:
        _ = ref.x
    assert error.value.args == (f"lay_id {ref._ref_base_id} is not live in this layout -- either it "
                                "was never registered here, or the layer it named has been "
                                "released and every reference into it died with it",)
