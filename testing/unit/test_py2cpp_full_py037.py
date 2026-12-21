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
"""Generated owner layers, pair layers and net-row selection against the reference bodies."""

import numpy as np
import pytest

from davinci import _kernel, cpproute as route
from davinci.arrays import EdgePairArray
from davinci.layer import Layer
from davinci.settings import settings
from test_cmd_edges import _source
from test_py2cpp_full_py030 import box, columns
from test_py2cpp_full_py033 import region
from test_py2cpp_full_py036 import rings_of, same_rows

pytestmark = pytest.mark.host
SHAPES = [box(0), box(30), box(60, 5)]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def flags(layer):
    return tuple(object.__getattribute__(layer, name)
                 for name in ("_lay_type", "_layer", "_datatype", "_raw", "_clean", "_valid"))


def same_polygons(got, want):
    assert flags(got) == flags(want)
    for name in ("x", "y", "sizes"):
        a, b = getattr(got, name), getattr(want, name)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert got._layout is want._layout


def ref_polygon_layer(like, x, y, sizes, clean=True):
    out = route._owner_over("polygon", like._layer, like._datatype, route._width(like._layout),
                            like._layout, (x, y, sizes))
    out._register(like._layout.store, is_original=False)
    out._clean = clean
    return out


def ref_edge_layer(like, rows):
    out = route._owner_over("edge", like._layer, like._datatype, route._width(like._layout),
                            like._layout, rows)
    out._register(like._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    return out


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("rings", [[], [box(0)], SHAPES, [box(-(1 << 31)), box((1 << 31) - 6)]])
def test_polygon_layer_matches_the_reference(width, clean, rings):
    like = _source([], width)
    x, y, sizes = columns(rings, np.int64)
    got = route._polygon_layer(like, x, y, sizes, clean)
    want = ref_polygon_layer(like, x, y, sizes, clean)
    same_polygons(got, want)
    assert got.lay_id != want.lay_id and not got.is_ref


def test_polygon_layer_refuses_a_wide_coordinate_like_the_reference():
    like = _source([], np.int32)
    x, y, sizes = columns([box((1 << 31) - 2)], np.int64)
    with pytest.raises(OverflowError) as want:
        ref_polygon_layer(like, x, y, sizes)
    with pytest.raises(OverflowError) as got:
        route._polygon_layer(like, x, y, sizes)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 5])
def test_edge_layer_matches_the_reference(width, count):
    like = _source([], width)
    rows = np.arange(count * 8, dtype=np.int64).reshape(count, 8)[:, ::2]
    got, want = route._edge_layer(like, rows), ref_edge_layer(like, rows)
    assert flags(got) == flags(want)
    assert got._edge_owner_id == got.lay_id
    for name in ("x1", "y1", "x2", "y2"):
        a, b = getattr(got.edge_array, name), getattr(want.edge_array, name)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    if width is np.int32:
        wide = np.array([[0, 0, 2**31, 0]], dtype=np.int64)
        with pytest.raises(OverflowError) as err:
            route._edge_layer(like, wide)
        assert "does not fit" in str(err.value)


PAIR_NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


def ref_pair_layer(like, first, second):
    width = route._answer_width(like._layout, first, second)
    cols = [_kernel.facade_column(side[:, i], width) for side in (first, second) for i in range(4)]
    sym = _kernel.facade_sequence(int(first.shape[0]), "bool")
    out = Layer("edge_pair", like._layer, like._datatype,
                edge_pair_array=EdgePairArray(*cols, symmetric=sym), layout=like._layout)
    out._register(like._layout.store, is_original=False)
    return out


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_pair_layer_matches_the_reference(width, count):
    like = _source([], width)
    first = np.arange(count * 8, dtype=np.int64).reshape(count, 8)[:, ::2]
    second = first + 1
    got, want = route.pair_layer(like, first, second), ref_pair_layer(like, first, second)
    assert flags(got) == flags(want) and got._layout is want._layout
    assert got.lay_id != want.lay_id
    ga, wa = got.edge_pair_array, want.edge_pair_array
    assert isinstance(ga, EdgePairArray)
    for name in PAIR_NAMES + ("symmetric",):
        a, b = getattr(ga, name), getattr(wa, name)
        assert a.dtype == b.dtype and len(a) == count
        np.testing.assert_array_equal(a, b)
    expected = [col for side in (first, second) for col in side.T]
    for name, col in zip(PAIR_NAMES, expected, strict=True):
        np.testing.assert_array_equal(getattr(ga, name), col)
        assert getattr(ga, name).dtype == np.dtype(route._width(like._layout))
    assert not np.any(ga.symmetric)


def test_pair_layer_refuses_a_wide_coordinate_like_the_reference():
    like = _source([], np.int32)
    wide = np.array([[0, 0, 2**31, 0]], dtype=np.int64)
    other = np.array([[1, 1, 2, 2]], dtype=np.int64)
    with pytest.raises(OverflowError) as want:
        ref_pair_layer(like, wide, other)
    with pytest.raises(OverflowError) as got:
        route.pair_layer(like, wide, other)
    assert str(got.value) == str(want.value)


def test_rows_for_nets_selects_the_layer_a_net_reads():
    plain = _source(SHAPES)
    assert route.rows_for_nets(plain) is plain
    adopted = route.CppLayer.adopt(_source(SHAPES))
    assert route.rows_for_nets(adopted) is adopted
    owner = route.CppLayer.born("polygon", _source([]), region(SHAPES), region(SHAPES))
    assert route.rows_for_nets(owner) is owner
    owner._split = True
    parts = route.rows_for_nets(owner)
    assert parts is not owner and type(parts) is route.CppLayer
    assert parts._handle is owner._handle and parts._mhandle is False
    assert (parts._layer, parts._datatype, parts._layout) == (owner._layer, owner._datatype, owner._layout)
    assert parts._lay_type == "polygon" and not parts._split and parts._cpp_hollow()
    same_rows(parts._handle, owner._handle)


def test_region_of_is_the_merged_region_of_any_polygon_layer():
    plain = _source(SHAPES)
    want = route.CppLayer.adopt(plain)._cpp_region()
    got = route.region_of(plain)
    same_rows(got, want)
    owner = route.CppLayer.born("polygon", _source([]), region(SHAPES), region(SHAPES))
    same_rows(route.region_of(owner), owner._cpp_region())
    empty = route.region_of(_source([]))
    assert rings_of(empty)[2].size == 0


def ref_generated(receiver, stream):
    if int(stream[2].shape[0]) == 0:
        return None
    x, y, sizes = (_kernel.facade_column(c, "int64") for c in stream)
    try:
        rows = _kernel.Region.from_rings(route._key(receiver), x, y, sizes, merge=True)
    except (ValueError, TypeError, OverflowError, ArithmeticError, RuntimeError, MemoryError):
        return None
    out = route.CppLayer.born("polygon", receiver, rows)
    object.__setattr__(out, "_raw_rows", stream)
    object.__setattr__(out, "_clean", True)
    return out


@pytest.mark.parametrize("rings", [[], [box(0)], [box(0), box(3)], SHAPES + [box(1)]])
def test_generated_layer_matches_the_reference(rings):
    receiver = route.CppLayer.adopt(_source([box(2)]))
    stream = columns(rings, np.int64)
    got, want = route.generated_layer(receiver, stream), ref_generated(receiver, stream)
    if want is None:
        assert got is None
        return
    assert type(got) is type(want) and flags(got) == flags(want)
    assert got._raw_rows is stream and got._mhandle is want._mhandle
    assert got._handle.layer_key == want._handle.layer_key
    same_rows(got._handle, want._handle)


def test_generated_layer_declines_a_refused_stream():
    receiver = route.CppLayer.adopt(_source([box(2)]))
    x, y, sizes = columns([box(0)], np.int64)
    bad = (x, y, np.array([7], dtype=np.int64))
    got, want = route.generated_layer(receiver, bad), ref_generated(receiver, bad)
    assert (got is None) == (want is None)
