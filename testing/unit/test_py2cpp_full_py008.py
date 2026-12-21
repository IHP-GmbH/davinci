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
"""Layer views, ordered row admission and deferred polygon flags."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel
from davinci._port_p8_cmds import checked_rows, flat_owner, raw_layer, retain_read_lifetime
from davinci.arrays import PolygonArray
from davinci.layer import Layer, _gather_polygons, _host_array, _take_rows
from test_layer import Registry
from test_py2cpp_full_f0 import _open
from test_py2cpp_full_py007 import equal_call

pytestmark = pytest.mark.host


def _checked(rows, size, where):
    if isinstance(rows, (tuple, list)) and not rows:
        return np.empty(0, "i8")
    raw = np.asarray(rows)
    if raw.ndim != 1:
        species = "a 1-D index array" if where == "output" else "a one-dimensional index array"
        raise ValueError(f"{where}: rows must be {species}")
    if not raw.size and where == "select":
        return np.empty(0, "i8")
    if raw.dtype.kind not in "iu" or where == "select" and raw.dtype.name == "uint64":
        raise TypeError(f"{where}: rows must use an integer dtype (integer index positions)")
    raw = raw.view(raw.dtype.newbyteorder("="))
    if any(int(i) > 2**63 - 1 for i in raw):
        raise ValueError("rows must lie inside the layer")
    index = raw.astype("i8")
    for i, row in enumerate(index):
        if not 0 <= row < size:
            raise ValueError("rows must lie inside the layer")
        if i and row <= index[i - 1]:
            raise ValueError("rows must be strictly ascending and unique")
    return index


@pytest.mark.parametrize("where", ["select", "output"])
@pytest.mark.parametrize("rows", [
    [], [3], [1, 1, 9], [7, 2, 2], [-1, -1], [0, 3], np.array([], bool),
    [[.5]], [True], np.array([1, 2], ">i2"), np.array([1, 1, 2**63], "u8"),
])
def test_checked_rows(where, rows):
    equal_call(lambda: _checked(rows, 4, where), lambda: checked_rows(rows, 4, where))


def test_flat_owner_observes_layer_identity_before_the_second_size_read():
    calls = []

    class Sizes:
        def __array__(self, *args, **kwargs):
            calls.append("sizes")
            return np.array([1])

    class BadLayer:
        @property
        def layer(self):
            calls.append("layer")
            raise LookupError("missing layer identity")

    with pytest.raises(LookupError) as error:
        flat_owner(BadLayer(), None, None, Sizes())
    assert error.value.args == ("missing layer identity",)
    assert calls == ["sizes", "layer"]


def _facts(x, y, sizes):
    off = np.r_[0, np.cumsum(sizes, dtype="i8")]
    ortho, ring = [], []
    for lo, hi in zip(off, off[1:]):
        vertices = list(zip(x[lo:hi].tolist(), y[lo:hi].tolist()))
        edges = zip(vertices, vertices[1:] + vertices[:1])
        ortho.append(all(a == c or b == d for (a, b), (c, d) in edges))
        ring.append(len(vertices) != len(set(vertices)))
    return np.array(ortho, bool), np.array(ring, bool)


def _rings(dtype):
    hole = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0), (10, 10),
            (20, 10), (20, 20), (10, 20), (10, 10)]
    limits = [(-2**31, 0), (2**31 - 1, 2), (4, 3)]
    return (*np.array(hole + limits + hole, dtype=dtype).T, np.array([10, 3, 10], "u4"))


@pytest.mark.parametrize("dtype", ["i4", "i8"])
@pytest.mark.parametrize("selection", [[], [1], [0, 1, 2]])
def test_flat_views_and_deferred_facts(dtype, selection):
    x, y, sizes = _rings(dtype)
    owner = flat_owner(Layer("polygon", 2, 1, layout=Registry()), x, y, sizes)
    expected = _facts(x, y, sizes)
    rows = np.asarray(selection, dtype="i8")
    assert owner._layout.store.base(owner.lay_id).x is owner.x
    assert owner._polygon_array._facts is not None
    ref = owner.select(rows)
    polygons = ref.polygon_array
    assert polygons._facts is not None
    np.testing.assert_equal(polygons.vertex_count, sizes[rows])
    np.testing.assert_equal(polygons.cell_trans_id, np.zeros(rows.size, "u4"))
    assert polygons.cell_trans_id.dtype == polygons.vertex_count.dtype == np.uint32
    del owner
    np.testing.assert_array_equal(polygons.ortho, expected[0][rows])
    np.testing.assert_array_equal(polygons.ring, expected[1][rows])
    assert polygons.ortho.dtype == polygons.ring.dtype == np.bool_
    assert ref.x.dtype == np.dtype(dtype)
    np.testing.assert_equal(ref.x, x)


def test_foreign_index_is_admitted_before_deferral():
    cols = PolygonArray(np.array([3, 6], "u4"), np.array([4, 4], "u4"))
    cols.defer_facts(lambda: (np.array([True, False]), np.array([False, True])))
    rows = [1]
    got = _gather_polygons(cols, rows)
    rows[0] = 0
    np.testing.assert_equal(got.ortho, [False])
    np.testing.assert_equal(got.ring, [True])
    assert _take_rows(None, None, rows) is None
    source = np.array([1, 3], dtype="i4")
    assert _host_array(source) is source
    equal_call(lambda: source[[1]], lambda: _take_rows(source, None, [1]))


@pytest.mark.parametrize("release", ["drop", "clear"])
def test_deferred_facts_require_live_vertices(release):
    x, y, sizes = _rings("i4")
    owner = Layer.from_vertices(4, 3, x, y, sizes, layout=Registry())
    polygons = owner.polygon_array
    if release == "drop":
        del owner
    else:
        owner._x = None
    with pytest.raises(RuntimeError) as error:
        _ = polygons.ring
    assert str(error.value) == ("polygon facts asked of a layer that is gone or was forgotten "
                                "-- read them from a live layer")


def test_raw_and_read_lifetime(tmp_path):
    layout = _open(tmp_path)
    read = layout.read_layer(1)
    flat = flat_owner(read, read.x, read.y, read.sizes)
    retain_read_lifetime(flat)
    raw = raw_layer(flat)
    assert raw._raw and raw._ref_base_id == flat.lay_id
    np.testing.assert_array_equal(raw.index_ref, np.arange(flat.size, dtype="i8"))
    old = flat.x
    expected = old.copy()
    layout.read_layer(2)
    assert read.x.dtype == np.int64 and old.dtype == np.int32
    assert read.forget() is None
    layout.core._forget(1, 0, "polygon")
    assert not flat._valid
    np.testing.assert_array_equal(old, expected)
    with pytest.raises(RuntimeError) as error:
        _ = flat.x
    assert str(error.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                "that is now released. Read it again to get a live layer.")


@pytest.mark.parametrize("native", [True, False])
def test_raw_generated_ring_and_kind_refusal(native):
    source = Layer("polygon", 2, 3, layout=Registry())
    x = np.array([0, 0, 0, 6, 6], "i4")
    y = np.array([0, 3, 6, 6, 0], "i4")
    columns = (x, y, np.array([5]))
    source._raw_rows = tuple(_kernel.facade_column(col, _native=True) for col in columns) if native else columns
    result = raw_layer(source)
    assert result._raw and result.x.dtype == np.int32 and result.size == 1
    # Clockwise input only loses its straight joint.
    np.testing.assert_equal(np.stack([result.x, result.y], axis=1), np.c_[x, y][[0, 2, 3, 4]])
    bad = Layer("edge_pair", 1, 2)
    bad._raw_rows = object()
    with pytest.raises(TypeError) as e:
        raw_layer(bad)
    assert str(e.value) == "raw needs a polygon or edge layer"


def test_foreign_read_owner_uses_first_match():
    x = np.array([4], "i4")
    records = [SimpleNamespace(x=value, layer=i, datatype=3) for i, value in enumerate([x.copy(), x, x])]
    calls = []
    layout = SimpleNamespace(store=SimpleNamespace(originals=lambda kind: records),
                             _invalidate_with=lambda *args: calls.append(args))
    layer = Layer.from_vertices(5, 2, x, x, [1])
    layer._layout = layout
    for record in records[1:]:
        record.x = layer.x
    retain_read_lifetime(layer)
    assert calls == [(1, 3, "polygon", layer, None)]
