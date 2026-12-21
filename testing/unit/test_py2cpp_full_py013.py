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
"""Layer release order, cache lifetimes and rectangle registration."""

import numpy as np
import pytest

from davinci.layer import Layer
from davinci.results import Box, _rectangle_layer
from test_layer import Registry

pytestmark = pytest.mark.host


def _release(kept, reference, original):
    if kept:
        return None
    if reference:
        return False
    if original:
        return None
    return True


@pytest.mark.parametrize("kept", [False, True])
@pytest.mark.parametrize("kind", ["original", "generated", "reference", "unregistered"])
def test_forget_claims_and_liveness(kept, kind):
    layout = Registry()
    x = np.array([-2**31, 2**31-1, 0], "i4")
    owner = Layer.from_vertices(3, 1, x, x, [3])
    if kind != "unregistered":
        owner._layout = layout
        owner._register(layout.store, kind == "original")
    layer = owner.select([0]) if kind == "reference" else owner
    layer._kept_as_view = kept
    assert layer._is_read() is (kind == "original")
    view = layer.x
    want = _release(kept, kind == "reference", kind == "original")
    assert layer.forget() is want and layer.valid is (want is None)
    np.testing.assert_equal(view, x)
    if want is not None:
        with pytest.raises(RuntimeError) as again:
            layer.forget()
        assert str(again.value) == ("layer 3/1 has been forgotten -- its arrays viewed engine memory "
                                    "that is now released. Read it again to get a live layer.")
    if kind == "reference":
        assert owner.valid and owner.size == 1


def test_property_handles_and_invalidation_order():
    writes = []

    class Observed(Layer):
        def __setattr__(self, name, value):
            if name in watched:
                writes.append((name, value))
            super().__setattr__(name, value)

    expected = ("_x _y _sizes _offsets _multiplicity _plan _flat_ratio _flat_view _cell_frames "
                "_local_bbox _deep_bbox _interactions _lattice _pair_frame_map _halo_map _groups "
                "_merged _mview _lay_id _ref_base_id _index_ref _edge_owner_id _net _net_frame "
                "_props _valid _polygon_array _edge_array _edge_pair_array _text_array _layout").split()
    watched = set(expected)
    layer = Observed("polygon", 1, 0)
    marker = object()
    layer._flat_view = layer._mview = layer._plan = marker
    writes.clear()
    layer._props_rewritten()
    assert writes == [("_flat_view", None), ("_mview", None)] and layer._plan is marker
    writes.clear()
    layer._invalidate()
    assert writes == [(name, False if name == "_valid" else None) for name in expected]


def test_reference_and_kept_view_do_not_query_read_status():
    class Original(Layer):
        def _is_read(self):
            raise LookupError("read classification")

    layer = Original("polygon_ref", 6, 0)
    layer._kept_as_view = True
    assert layer.forget() is None
    layer._kept_as_view = False
    with pytest.raises(LookupError) as err:
        layer.forget()
    assert err.value.args == ("read classification",) and layer.valid
    layer._index_ref = np.array([], "i8")
    assert layer.forget() is False


def _rectangle(coords, width):
    dtype = np.int32 if width == 32 else np.int64
    if coords is None:
        return np.empty(0, dtype), np.empty(0, dtype), np.empty(0, "i8")
    a, b, c, d = coords
    points = [(a, b), (c, b), (c, d), (a, d)]
    if c > a and d > b:
        points.reverse()
    x, y = zip(*points)
    return np.array(x, dtype), np.array(y, dtype), np.array([4], "i8")


@pytest.mark.parametrize("width,coords", [
    (32, None), (32, (-2**31, -1, 2**31-1, 8)), (32, (2, 4, 2, 4)),
    (64, (2**33, -2**34, 2**34, 2**33)), (64, (0, 1, 0, 3))])
def test_rectangle_through_box(width, coords):
    layout = Registry()
    layer = Box(coords, 1000, width, (layout, 2, 6)).to_polygon_set()
    want = _rectangle(coords, width)
    for got, expected in zip((layer.x, layer.y, layer.sizes), want):
        assert got.dtype == expected.dtype
        np.testing.assert_equal(got, expected)
    assert (layer.layer, layer.datatype, layer._is_read()) == (2, 6, False)
    assert layout.store.base(layer.lay_id).polygon_array is layer.polygon_array
    np.testing.assert_equal(layer.polygon_array.vertex_count, want[2].astype("u4"))


def test_rectangle_error_order():
    source = (None, "bad layer", 0)
    with pytest.raises(ValueError) as count:
        _rectangle_layer(source, (2**32, 0, 1), 32)
    assert str(count.value) == "box takes four corners"
    with pytest.raises(OverflowError) as width:
        _rectangle_layer(source, (2**32, 0, 2**33, 4), 32)
    assert str(width.value) == "coordinate does not fit int32"
