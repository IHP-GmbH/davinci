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
"""Width promotion and row projections from a registered owner."""

import numpy as np
import pytest

from davinci.arrays import EdgeArray
from davinci.layer import Layer
from test_layer import Registry

pytestmark = pytest.mark.host


def _owner(dtype):
    x = np.array([-2**31, 3, 3, -2**31, 2**31-1, 2**31-1], dtype)
    y = np.array([0, 0, 5, 5, 8, 8], dtype)
    sizes = np.array([0, 4, 2], "u4")
    return Layer.from_vertices(6, 1, x, y, sizes, layout=Registry()), x, y, sizes


def _ragged(x, y, sizes, rows):
    offsets = np.r_[np.int64(0), sizes.cumsum(dtype="i8")]
    take = [j for i in rows for j in range(offsets[i], offsets[i+1])]
    lengths = sizes[rows].astype("i8")
    return x[take], y[take], lengths, np.r_[np.int64(0), lengths.cumsum()]


@pytest.mark.parametrize("dtype", ["i4", "i8"])
@pytest.mark.parametrize("ids", [[], [0], [1], [0, 2], [0, 1, 2]])
def test_reference_row_spaces(dtype, ids):
    owner, x, y, sizes = _owner(dtype)
    rows = np.array(ids, "i8")
    layer = owner.select(rows)
    key, indices = layer._row_identity()
    assert key == ("store", owner.lay_id) and owner._row_identity() == (key, None)
    np.testing.assert_array_equal(indices, rows)
    assert layer.size == len(rows) and owner.size == len(sizes)
    assert layer.polygon_array is layer.polygon_array
    np.testing.assert_array_equal(layer.polygon_array.vertex_count, sizes[rows])
    for got, want in zip(layer._host_row_vertices(), _ragged(x, y, sizes, rows)):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


def test_promotion_reuses_registry_columns_and_retains_export():
    layer, x, y, sizes = _owner("i4")
    before = layer.x
    record = layer.layout.store.base(layer.lay_id)
    layer._raw_rows = (layer.x, layer.y, layer.sizes)
    layer._local_bbox = layer._plan = object()
    layer.layout.coord_width = "int64"
    layer._at_run_width()
    assert layer.x is record.x and layer.y is record.y
    assert layer._local_bbox is layer._plan is None
    assert before.dtype == np.int32 and not np.shares_memory(layer.x, before)
    for actual, expected in zip(layer._raw_rows, (x.astype("i8"), y.astype("i8"), sizes)):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    second = layer.x
    layer._at_run_width()
    assert layer.x is second


def test_edge_carriers_follow_ultimate_polygon_or_explicit_rows():
    layer, x, y, sizes = _owner("i4")
    rows = np.array([0, 2, 4], "i8")
    starts = np.r_[0, sizes.cumsum(dtype="i8")]
    poly = np.searchsorted(starts[1:], rows, side="right")
    prev = np.where(rows == starts[poly], starts[poly+1]-1, rows-1)
    result = layer.select_edges(rows).edge_array
    for field, want in zip(EdgeArray.__slots__, (poly, x[prev], y[prev], x[rows], y[rows])):
        assert getattr(result, field).dtype == want.dtype
        np.testing.assert_array_equal(getattr(result, field), want)
    explicit = Layer.from_edge_array(layer, result)
    got = explicit.select([0, 2]).edge_array
    for name in EdgeArray.__slots__:
        np.testing.assert_array_equal(getattr(got, name), getattr(result, name)[[0, 2]])


def test_missing_payload_and_unregistered_identity():
    layer = Layer("edge", 7, 3)
    assert layer._row_identity() == (("object", id(layer)), None)
    with pytest.raises(RuntimeError) as err:
        _ = layer.edge_array
    assert str(err.value) == "edge layer owns no EdgeArray payload"
    layer._invalidate()
    with pytest.raises(RuntimeError) as stale:
        _ = layer.edge_array
    assert str(stale.value) == ("layer 7/3 has been forgotten -- its arrays viewed engine memory "
                                "that is now released. Read it again to get a live layer.")


def test_later_wide_column_is_reused_only_for_matching_length():
    layer, x, y, _ = _owner("i4")
    rec = layer.layout.store.base(layer.lay_id)
    rec.x = np.array([901] * len(x), "i8")
    rec.y = np.array([43], "i8")
    layer.layout.coord_width = "int64"
    layer._at_run_width()
    assert layer.x is rec.x
    np.testing.assert_equal(layer.x, np.full(len(x), 901, "i8"))
    np.testing.assert_equal(layer.y, y.astype("i8"))
    assert layer.y.dtype == np.int64 and rec.y.tolist() == [43]
