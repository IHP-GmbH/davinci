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
"""Coordinate admission and the lifecycle of native-backed route facades."""
import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import cpproute as route, flatness
from davinci.layer import Layer, _kept_view
from davinci.settings import settings
from test_cmd_edges import _source
from test_py2cpp_full_py030 import box, columns
from test_py2cpp_full_py033 import region
from _deliberate import set_header

pytestmark = pytest.mark.host
WIDTH_ERROR = "the route's answer has a coordinate that does not fit the run's int32 width"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def width_model(width, *values):
    if width is np.int64:
        return width
    for value in values:
        parts = value.T if value.ndim == 2 else (value,)
        for col in parts:
            if col.ndim != 1 or col.dtype.kind not in "biuf" or col.dtype == np.float32:
                raise TypeError("expected a one-dimensional numeric column")
            for item in col:
                if col.dtype.kind == "f":
                    raise ValueError("expected an integer column")
                if int(item) > 2**63 - 1:
                    raise OverflowError("integer exceeds int64")
                if not -2**31 <= int(item) < 2**31:
                    raise OverflowError(WIDTH_ERROR)
    return width


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("values", [
    (np.empty((3, 0), np.int16),), (np.empty((0, 2), np.float64),), (np.array([0], np.uint8),),
    (np.array([2**31 - 1, -(2**31), 4, 4], np.int64)[::-1], np.array([1], np.int32)),
    (np.array([[0, -2**31], [2**31 - 1, 7]], dtype=">i8")[:, ::-1],),
    (np.asfortranarray([[0, 2**63], [2**31, 0]], dtype=np.uint64),),
    (np.array([[2**63, 0], [0, 2**31]], dtype=np.uint64), np.array([1j])),
    (np.array([1.0]), np.array([2**31])), (np.array([1j]), np.array([2**31])),
    (np.array([2**31], dtype=np.int64), np.array([1.0])),
])
def test_checked_width_matches_column_major_refusals(width, values):
    try:
        expected = width_model(width, *values)
    except (ValueError, TypeError, OverflowError) as want:
        with pytest.raises(type(want)) as got:
            route._checked_width(width, *values)
        assert type(got.value) is type(want) and str(got.value) == str(want)
    else:
        assert route._checked_width(width, *values) is expected


@pytest.mark.parametrize("shapes", [[], [box(-2**31)], [box(-5), box(7), box(7)]])
def test_born_adopt_materialise_identity_and_invalidate(shapes):
    materialised = []

    class CountingLayer(route.CppLayer):
        __slots__ = ()

        def _cpp_materialise(self):
            materialised.append(True)
            return super()._cpp_materialise()

    source = _source(shapes)
    receiver = route.CppLayer.adopt(source)
    assert route.CppLayer.adopt(receiver) is receiver
    assert receiver._source is source and receiver._handle is None and receiver.x is source.x
    rows = region(shapes)
    layer = CountingLayer.born("polygon", receiver, rows, merged=False)
    assert route.CppLayer.__mro__.index(Layer) > route.CppLayer.__mro__.index(route.CppCommandsMixin)
    fields = (layer._lay_type, layer._layer, layer._datatype, layer._layout, layer._valid,
              layer._raw, layer._net, layer._net_frame, layer._props, layer._edges_merged,
              layer._handle, layer._rings, layer._mhandle, layer._source, layer._split)
    assert fields == ("polygon", source._layer, source._datatype, source._layout, True, False,
                      None, None, None, False, rows, None, False, None, False)
    with pytest.raises(AttributeError) as got:
        _ = layer.unknown_state
    assert str(got.value) == "'CountingLayer' object has no attribute 'unknown_state'"
    assert not materialised
    props = object()
    layer._props = props
    x, y, sizes = columns(shapes, np.int32)
    np.testing.assert_array_equal(layer.x, x)
    np.testing.assert_array_equal(layer.y, y)
    np.testing.assert_array_equal(layer.sizes, sizes)
    assert layer.x.dtype == x.dtype and materialised == [True]
    assert layer._props is props and layer._mhandle is False and not layer._clean
    layer._invalidate()
    assert layer._handle is layer._mhandle is layer._rings is layer._source is None
    assert not layer._valid
    with pytest.raises(RuntimeError) as got:
        _ = layer.size
    assert str(got.value) == ("layer 55/0 has been forgotten -- its arrays viewed engine memory that is now released. "
                              "Read it again to get a live layer.")


def test_cached_sizes_and_rings_share_live_mutable_headers():
    layer = route.CppLayer.born("polygon", _source([]), region([box(1), box(8)]))
    sizes = layer.sizes
    set_header(sizes, shape=(2, 1))
    first = layer._cpp_rings()
    assert first[2] is sizes and first[2].shape == (2, 1)
    assert layer.sizes is sizes
    xref = weakref.ref(first[0])
    first[0][0] = -42
    del first
    gc.collect()
    assert xref() is None and layer._cpp_rings()[0][0] == -42


def test_flat_and_deep_merged_view_keep_their_own_relations(monkeypatch):
    from davinci import _port_p2_cmds

    receiver = route.CppLayer.adopt(_source([box(10)]))
    merged = region([box(20)])
    deep_rows = _source([box(30), box(42)])
    calls = []

    def merge(layer, *, counted, projected):
        calls.append((layer, counted, projected))
        return deep_rows

    monkeypatch.setattr(_port_p2_cmds, "_native_merge_in_cells", merge)
    for deep, expected in ((False, [box(20)]), (True, [box(30), box(42)])):
        monkeypatch.setattr(flatness, "prefers_deep", lambda layer: deep)
        view = route.MergedView.over(receiver, merged)
        relation, props = object(), object()
        view._mview, view._props = relation, props
        assert view._source is receiver and view._handle is merged and _kept_view(view)
        view._cpp_materialise()
        np.testing.assert_array_equal(view.x, columns(expected, np.int32)[0])
        assert view._mview is relation and view._props is props and _kept_view(view)
        assert view.forget() is None and view._valid
    assert calls == [(receiver, False, True)]


def test_missing_handle_and_receiver_errors_before_layout():
    like = SimpleNamespace(_layer=1, _datatype=2, _layout=object())
    orphan = route.CppLayer.born("polygon", like, None)
    with pytest.raises(RuntimeError) as got:
        orphan._cpp_materialise()
    assert str(got.value) == "a hollow C++ layer lost its handle"
    view = route.MergedView.over(orphan, region([]))
    view._source = None
    with pytest.raises(RuntimeError) as got:
        view._cpp_materialise()
    assert str(got.value) == "a merged view lost its receiver"


def test_deferred_join_owns_ordered_repeated_leaves_until_release():
    a = route.CppLayer.adopt(_source([box(0)]))
    b = route.CppLayer.adopt(_source([box(30)]))
    join = route.JoinedRows.over(a, (a, b, a), False)
    assert not join.rows_built() and join.pending_operands() == (a, b, a)
    assert _kept_view(a) and _kept_view(b)
    assert a.forget() is None
    got = join._cpp_rings()
    for col, expected in zip(got, columns([box(0), box(30), box(0)], np.int64)):
        np.testing.assert_array_equal(col, expected)
    assert join.rows_built() and join.pending_operands() is None
    assert join.forget() and not _kept_view(b)


def test_materialising_a_reserved_polygon_keeps_the_live_registry_columns():
    shapes = [box(-4), box(30)]
    owner = route.CppLayer.born("polygon", _source([]), region(shapes))
    index = np.array([1], dtype=np.int64)
    ref = owner._cpp_reference("select", owner._handle, index, owner._handle.select(index))
    number = ref._ref_base_id
    store = owner._layout.store
    assert store.is_reserved(number)
    x, y, counts = columns(shapes, np.int32)
    np.testing.assert_array_equal(owner.x, x)
    np.testing.assert_array_equal(owner.y, y)
    np.testing.assert_array_equal(owner.sizes, counts)
    assert owner._lay_id == number and not store.is_reserved(number)
    assert np.shares_memory(store.base(number).x, owner.x)
    assert owner.forget() is True
    np.testing.assert_array_equal(ref.x, x)
    np.testing.assert_array_equal(ref.index_ref, index)


def test_copy_stops_after_the_first_descriptor_error():
    def fail(name):
        def get(self):
            raise ValueError(name)
        return property(get)

    class Source:
        _layout = None
        _layer = fail("layer")
        _datatype = fail("datatype")

    class Target:
        pass

    def model(source, target):
        for name in route._SLOT_ORDER:
            try:
                value = object.__getattribute__(source, name)
            except AttributeError:
                continue
            object.__setattr__(target, name, value)

    source, expected, actual = Source(), Target(), Target()
    with pytest.raises(ValueError) as want:
        model(source, expected)
    with pytest.raises(type(want.value)) as got:
        route._copy_slots(source, actual)
    assert type(got.value) is type(want.value) and str(got.value) == str(want.value) == "layer"
    assert vars(actual) == vars(expected) == {"_layout": None}
