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
"""Construction, deferred polygon facts and public identity columns."""

import numpy as np
import pytest

from davinci.arrays import EdgeArray, EdgePairArray, PolygonArray
from davinci.layer import Layer
from test_layer import Registry
from test_py2cpp_full_py007 import polygon_owner

pytestmark = pytest.mark.host


def _facts(x, y, sizes):
    offsets = np.r_[0, np.cumsum(sizes, dtype=np.int64)].astype(np.int64)
    ortho, repeated = [], []
    for lo, hi in zip(offsets, offsets[1:]):
        points = list(zip(x[lo:hi], y[lo:hi]))
        ortho.append(all(a == c or b == d for (a, b), (c, d) in zip(points, points[1:] + points[:1])))
        repeated.append(len(set(points)) < len(points))
    return offsets, np.array(ortho, bool), np.array(repeated, bool)


@pytest.mark.parametrize("sizes", [[], [1], [0, 4, 0, 3]])
@pytest.mark.parametrize("dtype", ["i4", "i8"])
def test_offsets_and_deferred_flags(sizes, dtype):
    x = np.array([-2**31, 8, 8, -2**31, 4, 5, 4][:sum(sizes)], dtype)
    y = np.array([6, 6, 2**31-1, 2**31-1, 5, 6, 5][:sum(sizes)], dtype)
    table = PolygonArray(np.zeros(len(sizes), "u4"), np.array(sizes, "u4"))
    layer = Layer.from_vertices(2, 1, x, y, np.array(sizes, "i8"), polygon_array=table)
    off, ortho, ring = _facts(x, y, sizes)
    assert layer._host_offsets() is True
    for got, want in zip((layer.offsets, layer.polygon_array.ortho, layer.polygon_array.ring), (off, ortho, ring)):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("pairs", [False, True])
def test_generated_owner_and_ordered_gates(pairs):
    make = Layer.from_edge_pairs if pairs else Layer.from_edge_array
    inputs = np.array([2**31-1, -2**31, -2**31], "i4")
    source = polygon_owner()

    def carrier(values):
        if pairs:
            return EdgePairArray(*([values] * 8))
        return EdgeArray(np.arange(len(values), dtype="i8"), *([values] * 4))

    name = "edge_pair" if pairs else "edge"
    table = carrier(inputs)
    for base in (source, source.select([1])):
        out = make(base, table)
        assert (out.lay_type, out.layer, out.datatype) == (name, source.layer, source.datatype)
        assert out.layout.store.base(out.lay_id).is_original is False
        if not pairs:
            assert out.edge_owner_id == source.lay_id
            assert make(out, table).edge_owner_id == source.lay_id
        np.testing.assert_array_equal(getattr(out, name + "_array").a_x1 if pairs else out.edge_array.x1, inputs)
    standalone = Layer.from_vertices(1, 0, inputs, inputs, [3])
    with pytest.raises(TypeError) as wrong_type:
        make(None, None)
    assert str(wrong_type.value) == ("from_edge_pairs needs a Layer and an EdgePairArray" if pairs else
                                     "from_edge_array needs a Layer and an EdgeArray")
    with pytest.raises(TypeError) as width:
        make(standalone, carrier(inputs.astype("i8")))
    assert str(width.value) == f"generated {'edge pairs' if pairs else 'edges'} must retain the source coordinate width"
    with pytest.raises(NotImplementedError) as missing:
        make(standalone, table)
    assert str(missing.value) == "generated layers register at birth, but the source has no layout registry"


def test_public_columns_and_record_after_owner_release():
    owner = polygon_owner(layout=Registry())
    net = np.array([4, 7, 4], "i4")
    owner._net = net
    np.testing.assert_array_equal(owner.net_ids, net)
    assert owner.net_ids is owner.net_ids and owner.net_ids.dtype == net.dtype
    rows = np.array([0, 2])
    sub = np.array([1])
    nested = owner.select(rows).select(sub)
    record = owner.layout.store.base(owner.lay_id)
    assert owner._refbase() is None
    owner.forget()
    assert nested._refbase() is record
    np.testing.assert_array_equal(nested.index_ref, rows[sub])
    assert nested.index_ref is nested.index_ref


def test_lazy_registration_checks_liveness_before_reading_flags():
    owner = polygon_owner()
    columns = owner.polygon_array
    owner.forget()
    with pytest.raises(RuntimeError) as got:
        _ = columns.ring
    assert str(got.value) == ("polygon facts asked of a layer that is gone or was forgotten "
                              "-- read them from a live layer")


def test_index_requires_a_live_reference_before_column_conversion():
    layer = polygon_owner()
    with pytest.raises(TypeError) as owning:
        _ = layer.index_ref
    assert str(owning.value) == ("layer 7/2 is a 'polygon' layer and owns its rows -- "
                                 "only a reference has an index_ref")
    layer.forget()
    with pytest.raises(RuntimeError) as forgotten:
        _ = layer.index_ref
    assert str(forgotten.value) == ("layer 7/2 has been forgotten -- its arrays viewed engine memory "
                                    "that is now released. Read it again to get a live layer.")


def test_read_keyhole_facts_and_retained_reference(tmp_path):
    from test_py2cpp_full_f0 import _open

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    expected = _facts(layer.x, layer.y, layer.sizes)
    assert expected[2].any()
    layer._build_polygon_facts()
    for actual, want in zip((layer.offsets, layer.polygon_array.ortho, layer.polygon_array.ring), expected):
        np.testing.assert_equal(actual, want)
    ref = layer.select([0, 2]).select([1])
    np.testing.assert_equal(ref.index_ref, np.array([0, 2], "i8")[[1]])
    old = ref.x
    layout.read_layer(2)
    assert old.dtype == np.int32 and ref.x.dtype == np.int64
    np.testing.assert_equal(ref.x, old.astype("i8"))
