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
"""Differential contracts for stored and reserved geometry owners."""

from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, settings
from davinci.arrays import EdgeArray, EdgePairArray, TextArray
from davinci.store import LayerStore, StoredLayer, ReservedLayer
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu():
    previous = settings.device
    settings.device = "cpu"
    try:
        yield
    finally:
        settings.device = previous


class ReferenceRecord:
    """The column bindings and ordered size dispatch at the original revision."""

    def __init__(self, ident, layer, datatype, kind, x, y, sizes, offsets,
                 polygon, edge, original, pair=None, text=None, deep=False,
                 variants=None, resolved=False, in_cells=False):
        self.lay_id = int(ident)
        self.layer, self.datatype = int(layer), int(datatype)
        self.lay_type = kind
        self.x, self.y, self.sizes, self.offsets = x, y, sizes, offsets
        self.polygon_array, self.edge_array = polygon, edge
        self.edge_pair_array, self.text_array = pair, text
        self.is_original, self.deep_rows = bool(original), bool(deep)
        self.edge_variants = variants
        self.edge_resolved, self.in_cells = bool(resolved), bool(in_cells)

    @property
    def size(self):
        if self.lay_type == "polygon":
            return int(self.sizes.shape[0])
        if self.lay_type == "edge":
            return self.edge_array.size
        if self.lay_type == "edge_pair":
            return self.edge_pair_array.size
        if self.lay_type == "text":
            return self.text_array.size
        raise NotImplementedError(f"stored size for {self.lay_type!r} is not implemented")


class ReferenceStore:
    def __init__(self):
        self.records = {}
        self.keys = {}
        self.next = 0

    def register(self, layer, datatype, kind, *columns, lay_id=None):
        if lay_id is None:
            lay_id = self.next
            self.next += 1
        elif lay_id in self.records or not 0 <= lay_id < self.next:
            raise ValueError(f"lay_id {lay_id} was not reserved here")
        record = ReferenceRecord(lay_id, layer, datatype, kind, *columns)
        self.records[lay_id] = record
        if columns[6]:
            self.keys[(int(layer), int(datatype), kind)] = lay_id
        return lay_id


def _answer(call):
    try:
        return call()
    except Exception as error:
        return type(error), str(error)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_size_and_column_aliases(dtype, count):
    coords = np.array([-(1 << 31), 0, (1 << 31) - 1], dtype)[:count]
    ids = np.arange(count, dtype=np.int64)
    sizes = np.arange(count, dtype=np.uint32)
    edge = EdgeArray(ids, coords, coords, coords, coords)
    pairs = EdgePairArray(*([coords] * 8))
    labels = TextArray(sizes, coords, coords, lambda: ["A"] * count)
    columns = (coords, coords[::-1], sizes, ids, None, edge, False, pairs, labels,
               True, sizes, True, True)
    real, model = LayerStore(), ReferenceStore()
    for kind in ("polygon", "edge", "edge_pair", "text", "unknown"):
        for original in (True, False, True):
            args = ("19", np.int32(7), kind, *columns[:6], original, *columns[7:])
            ident = real.register(*args)
            assert ident == model.register(*args)
            record, ref = real.base(ident), model.records[ident]
            assert isinstance(record, StoredLayer)
            assert real.id_of(19, 7, kind) == model.keys[(19, 7, kind)]
            for name in ("lay_id", "layer", "datatype", "lay_type", "is_original",
                         "deep_rows", "edge_resolved", "in_cells"):
                assert getattr(record, name) == getattr(ref, name)
            for name in ("x", "y", "sizes", "offsets", "polygon_array", "edge_array",
                         "edge_pair_array", "text_array", "edge_variants"):
                assert getattr(record, name) is getattr(ref, name)
            assert _answer(lambda: record.size) == _answer(lambda: ref.size)
    edge.poly_id = ids[:0]
    assert real.base(3).size == model.records[3].size == 0


def test_rowless_and_refused_inputs_preserve_first_error():
    actual, model = LayerStore(), ReferenceStore()
    for layer, dt, kind, ident in [
            ("not an integer", "also invalid", "polygon", 5),
            ("not an integer", "also invalid", "polygon", None),
            ("1", "also invalid", "polygon", None),
            (2, 1, "text", None),
            ("bad", "bad", "edge", 2),
            (2, 1, "edge_pair", 0),
            (2, 1, "polygon", 1)]:
        args = (layer, dt, kind, None, None, None, None, None, None, False)
        result = _answer(lambda: actual.register(*args, lay_id=ident))
        assert result == _answer(lambda: model.register(*args, lay_id=ident))
        if isinstance(result, int):
            assert _answer(lambda: actual.base(result).size) == _answer(lambda: model.records[result].size)

    class Name:
        def __eq__(self, value):
            if value == "edge":
                raise LookupError("second comparison")
            return False

    args = (0, 7, 0, Name(), None, None, None, None, None, None, True)
    assert _answer(lambda: StoredLayer(*args).size) == _answer(lambda: ReferenceRecord(*args).size)


class ReferenceReservation:
    def __init__(self, store, ident, layer, datatype, kind, size=None):
        self.store = store
        self.lay_id, self.layer, self.datatype = int(ident), int(layer), int(datatype)
        self.lay_type, self._size = kind, size

    @property
    def size(self):
        return self.store.base(self.lay_id, build=True).size if self._size is None else self._size

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.store.base(self.lay_id, build=True), name)


@pytest.mark.parametrize("described_size", [None, 0, 7])
def test_lazy_reservation_access(described_size):
    def trace(factory):
        requests = []

        def lookup(ident, build):
            requests.append((ident, build))
            return SimpleNamespace(size=17, edge_array="edge columns")

        owner = factory(SimpleNamespace(base=lookup), "1", -7, "2", "edge", described_size)
        results = [owner.lay_id, owner.layer, owner.datatype, owner.lay_type]
        for name in ("__unbuilt__", "size", "edge_array", "missing"):
            results.append((_answer(lambda: getattr(owner, name)), requests.copy()))
        return results

    assert trace(ReservedLayer) == trace(ReferenceReservation)
    store = LayerStore()
    reserved = store.reserve(lambda s, i: None, (3, 4, "edge", 7))
    placeholder = store.base(reserved)
    assert (placeholder.is_original, placeholder.deep_rows, placeholder.edge_resolved,
            placeholder.in_cells, placeholder.edge_variants) == (False, False, False, False, None)
    assert placeholder.size == 7 and store.is_reserved(reserved)


def test_read_rebind_and_retained_exports(tmp_path):
    hi = (1 << 31) - 1
    hole = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
            (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]
    triangle = [(-3, -7), (-3, 19), (11, 13)]
    records = (gds.boundary(1, 0, triangle) + gds.boundary(1, 0, hole)
               + gds.boundary(1, 0, triangle) + gds.text(1, 0, 7, 9, "A")
               + gds.boundary(2, 0, [(hi - 10, -5), (hi - 5, 10), (hi, -5)]))
    path = tmp_path / "reads.gds"
    path.write_bytes(gds.library(gds.structure("TOP", records)))
    layout = Layout(str(path))
    read = layout.read_layer(1)
    stored = layout.core.store.base(read.lay_id)
    before = stored.x
    widths = np.array([len(triangle), len(hole), len(triangle)], np.uint32)
    np.testing.assert_array_equal(stored.sizes, widths)
    assert before is read.x and before.dtype == np.int32
    np.testing.assert_array_equal(before, [x for x, _ in triangle + hole + triangle])
    labels = layout.read_labels(1)
    label_record = layout.core.store.base(labels.lay_id)
    assert label_record.size == 1 and label_record.text_array is labels.text_array
    assert label_record.text_array.text == ["A"]
    assert layout.read_layer(2).x.dtype == np.int64
    np.testing.assert_array_equal(before, stored.x)
    assert before.dtype == np.int32 and stored.x is read.x and read.x.dtype == np.int64
    assert layout.core._forget(1, 0, "polygon")
    np.testing.assert_array_equal(stored.x, before)
    assert stored.size == len(widths)
    assert label_record.text_array.x.tolist() == [7]


def test_flags_remain_assignable_after_registration():
    store = LayerStore()
    ident = store.register(1, 0, "edge", None, None, None, None, None,
                           is_original=False)
    record = store.base(ident)
    value = [0]
    for name in ("deep_rows", "edge_resolved", "in_cells", "is_original"):
        setattr(record, name, value)
        assert getattr(record, name) is value
    assert store.is_read(ident) is value
    store.claim(ident)
    store.release(ident)
    assert store.is_live(ident)
    store.drop_generated(ident)
    assert store.is_live(ident)
    value.clear()
    assert store.is_read(ident) is value
    store.drop_generated(ident)
    assert not store.is_live(ident)


def test_native_column_rebinding_and_strided_views():
    from davinci._kernel import facade_column

    coords = facade_column(np.array([-(1 << 31), 5, 5, (1 << 31) - 1], np.int32))
    reverse = coords[::-2]
    counts = facade_column(np.array([2, 2], np.uint32))
    store = LayerStore()
    ident = store.register(1, 0, "polygon", reverse, reverse, counts,
                           None, None, is_original=False)
    polygon = store.base(ident)
    expected = reverse.copy()
    assert polygon.x is reverse
    del reverse
    np.testing.assert_array_equal(polygon.x, expected)
    assert polygon.x.strides == (-8,) and polygon.x.dtype == np.int32
    view = polygon.x
    coords[-1] = 19
    assert view[0] == polygon.x[0] == 19
    polygon.sizes = facade_column(np.array([1], np.uint32))
    assert polygon.size == 1
    table = EdgePairArray(*([coords] * 8))
    pair = store.register(1, 0, "edge_pair", None, None, None, None,
                          None, edge_pair_array=table, is_original=False)
    assert store.base(pair).size == 4
    table.a_x1 = coords[::2]
    assert store.base(pair).size == 2
    np.testing.assert_array_equal(table.a_x1, coords[::2])
    table.a_x1 = counts[:0]
    assert store.base(pair).size == 0


def test_live_headers_and_aliases_across_slots():
    from davinci._kernel import facade_column

    data = facade_column(np.arange(4, dtype=np.uint32))
    polygon = StoredLayer(0, 1, 0, "polygon", data, data, data, None, None, None, True)
    set_header(data, shape=(2, 2))
    assert polygon.size == 2
    set_header(data, shape=(4,))
    assert polygon.size == 4
    del data
    assert polygon.x is polygon.y is polygon.sizes
    single = facade_column(np.array([3], np.int64))
    edge = EdgeArray(single, single, single, single, single)
    record = StoredLayer(1, 2, 0, "edge", None, None, None, None, None, edge, True)
    set_header(single, shape=())
    assert _answer(lambda: record.size) == _answer(lambda column=single: int(column.shape[0]))
    set_header(single, shape=(1,))
    assert edge.size == record.size == 1
    del single
    assert edge.poly_id is edge.x1 is edge.y2


def test_copy_and_pickle_public_slot_state():
    import copy
    import pickle

    values = np.arange(3, dtype=np.int64)
    table = EdgeArray(values, values, values, values, values)
    args = (7, 11, 13, "edge", values, values, None, None, None, table, False)
    record, oracle = StoredLayer(*args), ReferenceRecord(*args)
    for original in (record, oracle):
        twin = copy.copy(original)
        assert twin is not original and twin.edge_array is original.edge_array
        assert twin.x is original.x and twin.size == original.size == 3
        twin.is_original = ["copied"]
        assert not original.is_original and twin.is_original == ["copied"]
        clone = pickle.loads(pickle.dumps(original))
        assert type(clone) is type(original) and clone.edge_array is not original.edge_array
        assert clone.x is clone.y and not np.shares_memory(clone.x, original.x)
        np.testing.assert_array_equal(clone.edge_array.x1, original.edge_array.x1)
        clone.edge_array.poly_id = clone.x[:1]
        assert clone.size == 1 and original.size == 3
    copied_table = copy.copy(table)
    assert copied_table is not table and copied_table.x1 is table.x1
    copied_table.x1 = values[:1]
    assert table.x1.shape == (3,)
    reservation = ReservedLayer(SimpleNamespace(), 0, 3, 4, "edge", 7)
    duplicate = copy.copy(reservation)
    assert duplicate._store is reservation._store and duplicate.size == reservation.size == 7
