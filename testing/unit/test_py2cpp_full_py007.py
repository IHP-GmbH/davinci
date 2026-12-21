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
"""Differential tests for stored-row selection and ordered payload joins."""

import numpy as np
import pytest

from davinci import _cpppayload, _kernel
from davinci._hostforms import host_check_rings
from davinci.arrays import EdgePairArray
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from test_layer import Registry
from test_py2cpp_full_f0 import _open

pytestmark = pytest.mark.host


def _host(rows, count, where):
    r = np.asarray(rows)
    if r.ndim != 1:
        raise ValueError(f"{where}: a reference array is one-dimensional, got shape {tuple(r.shape)}")
    species = {np.dtype(t) for t in ("u1", "i1", "i2", "i4", "i8", "u2", "u4")}
    if len(r) and r.dtype not in species:
        raise TypeError(f"{where}: reference indices must use an integer dtype")
    r = r.astype(np.int64, copy=False)
    if len(r) > 1 and not np.all(r[1:] > r[:-1]):
        raise ValueError(f"{where}: a reference array must be sorted ascending with no "
                         "repeats -- it is a SET of the referenced layer's rows")
    if len(r) and (int(r[0]) < 0 or int(r[-1]) >= int(count)):
        raise ValueError(f"{where}: reference names rows {int(r[0])}..{int(r[-1])} of a "
                         f"layer with {int(count)} rows")
    return r


def equal_call(reference, candidate):
    try:
        want = reference()
    except Exception as expected:
        with pytest.raises(type(expected)) as got:
            candidate()
        assert type(got.value) is type(expected)
        assert str(got.value) == str(expected)
    else:
        answer = candidate()
        assert answer.dtype == want.dtype
        np.testing.assert_array_equal(answer, want)


@pytest.mark.parametrize("rows,size", [
    ([], None), (np.empty(0, object), 0), ([0], 1), (np.array([3], "u4"), 1 << 100),
    (np.arange(7, dtype="i8")[::2], 7), (np.arange(4, dtype="i8")[::-1], None),
    ([2, 2], 1), ([-1, 4], 3), ([4, 3], 2), (np.array([0], "u8"), 0),
    (np.array([0], ">i2"), 3), ([[True]], 0), ([False], 0), ([2**31-1], 2**31),
])
def test_host_row_window(rows, size):
    equal_call(lambda: _host(rows, size, "pick"), lambda: host_check_rings(rows, size, "pick"))
    if isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype == np.int64 and size == 7:
        assert host_check_rings(rows, size, "pick") is rows


def polygon_owner(width="i4", layout=None):
    if layout is None:
        layout = Registry()
    x = np.array([0, 0, 4, 4, 20, 20, 24, 24, 0, 0, 4, 4], dtype=width)
    y = np.tile(np.array([0, 4, 4, 0], dtype=width), 3)
    return Layer.from_vertices(7, 2, x, y, [4, 4, 4], layout=layout)


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("keep", [[], [1], [0, 2]])
def test_compose_stored_payload(stored, keep):
    base = polygon_owner()
    layer = CppLayer.adopt(base) if stored else base
    values = np.array([2.5, -1.0, 0.0])
    props = _kernel.NumericProps(3)
    props.put("a", values)
    layer._props, layer._clean, layer._raw = props, True, True
    within = _host(keep, 3, "select")
    ref = _cpppayload.select_rows(layer, keep) if stored else layer.select(keep)
    take = [len(keep) - 1] if keep else []
    nested = (_cpppayload.select_rows(CppLayer.adopt(ref), take) if stored else ref.select(take))
    expected = within[_host(take, len(keep), "select")]
    assert nested._ref_base_id == base.lay_id
    assert nested._clean and not nested._raw
    assert nested.x is base.x
    np.testing.assert_array_equal(nested.index_ref, expected)
    np.testing.assert_array_equal(nested._props.column("a"), values[expected])


def test_selection_keeps_net_frame_and_edge_owner():
    layer = polygon_owner()
    layer._net = np.array([8, 4, 8], "i8")
    layer._net_frame = object()
    layer._edge_owner_id = layer.lay_id
    ref = layer.select([1, 2])
    assert ref._net_frame is layer._net_frame and ref._edge_owner_id == layer.lay_id
    np.testing.assert_array_equal(ref.net_ids, layer._net[[1, 2]])


def test_hollow_payload_selection(tmp_path):
    owner = polygon_owner(layout=_open(tmp_path).core)
    region = _kernel.Region.from_rings(0, owner.x, owner.y, owner.sizes, merge=False)
    hollow = CppLayer.born("polygon", owner, region)
    hollow._clean = True
    keep = np.array([0, 2], "i4")
    answer = _cpppayload.select_rows(hollow, keep)
    np.testing.assert_equal(answer.index_ref, _host(keep, owner.size, "select"))
    assert answer.size == 2 and answer._clean and answer._handle.count() == 2


def test_stored_admission_order():
    layer = CppLayer.adopt(polygon_owner())
    props = _kernel.NumericProps(3)
    props.put("text", np.array(["a", "b", "c"], object))
    layer._props = props
    layer._net = np.zeros(3, "i8")
    with pytest.raises(NotImplementedError) as got:
        _cpppayload.select_rows(layer, [[False]])
    assert str(got.value) == "stored selection requires polygons without nets"
    layer._net = None
    with pytest.raises(NotImplementedError) as got:
        _cpppayload.select_rows(layer, [[False]])
    assert str(got.value) == "native row admission requires numbers"
    # An unregistered receiver rejects before validating a private reference,
    # while select_rows validates the requested rows before resolving its base.
    loose = CppLayer.adopt(Layer.from_vertices(2, 1, [], [], []))
    with pytest.raises(NotImplementedError) as got:
        _cpppayload._stored_reference(loose, [-1])
    assert str(got.value) == ("layer 2/1 is not in a layout's registry, so nothing can reference it -- "
                              "a layer that owns generated geometry registers at birth, and none does yet")
    equal_call(lambda: _host([-1], 0, "select"), lambda: _cpppayload.select_rows(loose, [-1]))


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("public", [True, False])
def test_polygon_join(count, public, tmp_path):
    left = CppLayer.adopt(polygon_owner(layout=_open(tmp_path).core))
    right_owner = polygon_owner("i8", left.layout)
    right = CppLayer.adopt(right_owner.select(np.arange(count)))
    left._raw = True
    prop = _kernel.NumericProps(left.size)
    values = np.array([1.5, -3., 7.])
    prop.put("v", values)
    left._props = prop
    joined = left.join(right) if public else _cpppayload.join_rows(left, right)
    assert joined.size == 3 + count and joined._raw
    np.testing.assert_equal(joined._props.column("v"), np.r_[values, np.full(count, np.nan)])
    # Compare ring row order independently of the first vertex of a closed ring.
    x, y, sizes, off = joined.row_vertices()
    expected = list(zip(left.x[::4], left.y[::4])) + list(zip(right_owner.x[::4], right_owner.y[::4]))[:count]
    assert [(int(x[a:b].min()), int(y[a:b].min())) for a, b in zip(off, off[1:])] == expected
    np.testing.assert_array_equal(sizes, np.full(3 + count, 4))


@pytest.mark.parametrize("public", [True, False])
def test_pair_join_and_refusal_order(public):
    layout = Registry()
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    rows = [np.arange(16, dtype="i4").reshape(8, 2), np.arange(8, dtype="i8").reshape(8, 1)]
    symmetry = [np.array([0, 5], "u1").view(bool), np.array([True])]
    left, right = [CppLayer.adopt(Layer("edge_pair", 1, 0, edge_pair_array=EdgePairArray(*matrix, symmetric=flags),
                                        layout=layout)) for matrix, flags in zip(rows, symmetry)]
    joined = left.join(right) if public else _cpppayload.join_rows(left, right)
    np.testing.assert_equal(joined.edge_pair_array.symmetric.view("u1"),
                            np.concatenate([flags.astype("u1") for flags in symmetry]))
    for i, name in enumerate(names):
        got = getattr(joined.edge_pair_array, name)
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, np.r_[rows[0][i], rows[1][i]])
    left._props = object()
    right._net = np.array([1])
    with pytest.raises(NotImplementedError) as error:
        _cpppayload.join_rows(left, right)
    assert str(error.value) == "joining net-bearing rows requires net-frame composition"
    right._net = None
    with pytest.raises(NotImplementedError) as error:
        _cpppayload.join_rows(left, right)
    assert str(error.value) == "edge-pair property semantics remain with the body"
