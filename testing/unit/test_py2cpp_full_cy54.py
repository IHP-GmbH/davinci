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
"""Native column lifetimes, compact constants and operand-retained placements."""

import gc
import weakref

import numpy as np
import pytest

from davinci import _kernel as core
from davinci.settings import settings
from test_py2cpp_full_cy50 import array_equal, refusal
from test_py2cpp_full_cy51 import rectangles
from test_py2cpp_full_cy53 import check_local_map
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def column_model(values):
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("native column must be one-dimensional")
    if len(arr) and arr.strides[0] == 0:
        return np.broadcast_to(np.asarray(int(arr[0]), np.int64), arr.shape)
    if arr.dtype not in (np.int64, np.int32, np.uint32, np.bool_):
        if len(arr) and arr.dtype.kind not in "iu":
            raise TypeError(f"ring stream: graph column must hold integers, not {arr.dtype}")
        return np.ascontiguousarray(arr, np.int64)
    return np.ascontiguousarray(arr)


@pytest.mark.parametrize("source", [
    np.array([], np.float64), np.empty(0, object), np.array([2**31-1], np.int32),
    np.array([0, 2**32-1], np.uint32), np.array([True, False, True])[::-1],
    np.arange(13, dtype=np.int32)[::3], np.arange(7, dtype=">i4")[::-1],
    np.array([2**64-1, 0], np.uint64), np.broadcast_to(np.array(3.8), (23,)),
    np.array([-2**31, 17, -2**31], np.int32), np.ndarray((2,), dtype=np.int64, buffer=bytes(17), offset=1),
    [[3]], ["abc"], np.broadcast_to(np.array("abc"), (3,)),
])
def test_column_oracle(source):
    try:
        want = column_model(source)
    except (TypeError, ValueError, OverflowError) as exc:
        refusal(type(exc), str(exc), core.PortP5Column, source)
        return
    held = core.PortP5Column(source)
    view = np.asarray(held)
    array_equal(view, want)
    assert held.dtype == want.dtype and held.shape == want.shape and held.size == len(want)
    assert held.tolist() == list(held) == want.tolist()
    assert view.flags.writeable == want.flags.writeable and view.strides == want.strides
    assert np.shares_memory(view, source) == np.shares_memory(want, source)
    assert np.asarray(held) is view
    array_equal(held[::-1], want[::-1])
    array_equal(held.astype(float), want.astype(float))


def test_export_identity_and_collection_iteration_snapshots():
    a = np.array([3, 3, -7], np.int32)
    ref = weakref.ref(a)
    keep = core.PortP5Column(a)
    cols = core.PortP5Columns((x for x in (None, keep, [5])))
    assert len(cols) == 3 and cols.column(-2) is keep and cols[0] is None
    iterator = iter(cols)
    old = cols[1]
    assert cols[::-1][1] is old
    old[0] = 127
    assert a[0] == 127
    del a
    gc.collect()
    assert ref() is old
    keep.__init__(np.array([2**40], np.int64))
    assert next(iterator) is None and next(iterator) is old
    array_equal(next(iterator), np.array([5], np.int64))
    assert list(iterator) == []
    array_equal(cols[1], np.array([2**40], np.int64))
    refusal(IndexError, "list index out of range", cols.__getitem__, 8)
    refusal(ValueError, "slice step cannot be zero", cols.__getitem__, slice(None, None, 0))
    refusal(TypeError, "ring stream: graph column must hold integers, not float64",
            cols.__init__, [[0.5], [[7]]])
    assert cols.column(1) is keep


def test_native_handle_and_broadcast_lifetime():
    seed = core.port_p5_gather([7, 4], [1, 0, 1], _retain=True)
    cols = core.PortP5Columns([seed, np.broadcast_to(np.uint32(9), (1000,))])
    del seed
    gc.collect()
    array_equal(core.port_p5_gather(cols.column(0), [2, 0, 1]), np.array([4, 4, 7], np.int64))
    assert cols[1].strides == (0,) and not cols[1].flags.writeable
    view = cols[1][::99]
    del cols
    gc.collect()
    array_equal(view, np.full(11, 9, np.int64))


def test_nested_handle_tracks_the_original_public_header():
    source = np.arange(4, dtype=np.int32)
    first = core.PortP5Column(source)
    second = core.PortP5Column(first)
    set_header(source, shape=(2, 2))
    assert second.shape == source.shape
    first.__init__([9])
    assert np.asarray(second) is source
    refusal(ValueError, "ring stream: graph column must be 1-D, not 2-D", core.port_p5_gather, second, [[0]])


def test_regenerated_export_tracks_public_header_edits():
    held = core.PortP5Column(core.port_p5_gather([3, 0], [0, 1, 1, 0]))
    gc.collect()
    exported = np.asarray(held)
    set_header(exported, shape=(2, 2))
    assert held.shape == exported.shape and np.asarray(held) is exported
    refusal(ValueError, "ring stream: graph column must be 1-D, not 2-D", core.port_p5_gather, held, [0])


def test_uninitialized_public_handles():
    column = core.PortP5Column.__new__(core.PortP5Column)
    assert column.__array__() is None
    refusal(AttributeError, "'NoneType' object has no attribute 'shape'", len, column)
    table = core.PortP5Columns.__new__(core.PortP5Columns)
    refusal(TypeError, "object of type 'NoneType' has no len()", len, table)
    refusal(TypeError, "'NoneType' object is not subscriptable", table.column, 0)


@pytest.mark.parametrize("values", [[], [1], np.array([1.0, np.nan]), np.array([1, 3, 1, 4], ">f8")[::2],
                                    np.broadcast_to(True, (33,)), np.array(1.0), [[1.0]]])
def test_unit_magnification(values):
    admitted = np.ascontiguousarray(values, np.float64)
    if admitted.ndim != 1:
        refusal(ValueError, f"Buffer has wrong number of dimensions (expected 1, got {admitted.ndim})",
                core.port_p5_unit_magnification, values)
    else:
        assert core.port_p5_unit_magnification(values) == bool(np.all(admitted == 1))
    assert core.port_p5_unit_magnification(core.facade_sequence(27, "float64", 1, _native=True))


def plan(deep=False):
    fields = ("s_parent s_ref_cell s_ref_ct s_dx s_dy a_parent a_ref_cell a_ref_ct "
              "a_x a_y a_cols a_rows a_csx a_csy a_rsx a_rsy e_parent e_child")
    out = dict.fromkeys(fields.split(), np.empty(0, np.int64))
    n = 2 if deep else 1
    if deep:
        out.update(s_parent=[1], s_ref_cell=[0], s_ref_ct=[0], s_dx=[-3], s_dy=[7], e_parent=[1], e_child=[0])
    out.update(n_cells=n, level=[1, 0] if deep else [0], top=n-1, cell_of=np.arange(n),
               ct_angle=core.facade_sequence(n, "float64", _native=True),
               ct_mag=np.ones(n, dtype=np.float32)[::-1], ct_mirror=np.zeros(n, bool))
    return out


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("selected", [None, [], [1, 1]])
def test_lift_plan_and_order(dtype, selected):
    p = plan(True)
    boxes = [(7, 0, 11, 1), (2, -3, 3, 2), (0, 0, 1, 1)]
    x, y, sizes = rectangles(boxes, dtype)
    groups = np.array([1, 0, 1], np.int32)
    cells = np.array([0, 0, 0], dtype=np.int64)
    ids = sorted((i for i in range(len(boxes)) if selected is None or groups[i] in selected),
                 key=lambda i: groups[i])
    take = np.array(ids, np.int64)
    expected = ((x.reshape(-1, 4)[take] - 3).ravel(), (y.reshape(-1, 4)[take] + 7).ravel(), sizes[take], take)
    p["s_dx"] = core.port_p5_concat([[-3]], _retain=True)
    for native in (False, True):
        got = core.port_p5_lift_groups(p, x, y, sizes, cells, groups, [1, 1], selected, threads=1, _retain=native)
        for col, want in zip(got, expected):
            array_equal(col.export() if native else col, want)


@pytest.mark.parametrize("size", [0, 1, 3])
def test_retained_local_map(size):
    boxes = [(0, 0, 2, 2), (0, 1, 2, 3), (6, 0, 8, 2)][:size]
    x, y, sizes = rectangles(boxes)
    got = core.port_p5_retained_interaction_map(plan(), x, y, sizes, np.zeros(size, np.int32), threads=1)
    check_local_map(got, boxes, np.int32)


def test_plan_first_error():
    p = plan()
    p.update(level=[], s_dx=[1])
    refusal(ValueError, "interaction groups: invalid placement columns",
            core.port_p5_retained_interaction_map, p, [], [], [], [], halo=-2)
    p["s_dx"] = []
    refusal(ValueError, "interaction groups: invalid cell levels", core.port_p5_lift_groups, p, [], [], [], [], [], [])
    p.update(level=[0], top=-1)
    refusal(ValueError, "interaction map: invalid top or graph columns",
            core.port_p5_retained_interaction_map, p, [], [], [], [], halo=-2)
    p["top"] = 0
    x = np.empty(0, np.int32)
    refusal(ValueError, "halo must be a non-negative dbu distance",
            core.port_p5_retained_interaction_map, p, x, x, [], [], halo=-2, side=[2])


def test_collection_concat_preserves_slices_and_caller_mutations():
    first = np.array([1, 1, 3], np.uint32)
    second = np.array([2, 4], np.int32)
    table = core.PortP5Columns([first, None, second])
    first[1] = 7
    joined = core.port_p5_concat(table, _retain=True)
    array_equal(joined.export(), np.concatenate([first, second]).astype(np.int64))
    handles = table.column(slice(None, None, -1))
    assert handles[0] is table.column(2) and handles[1] is None and handles[2] is table.column(0)
    second[0] = -4
    array_equal(table[-1], second)


@pytest.mark.parametrize("values", [[True, False], [False, -2], [2**63], [2**63-1, 2**63], (1, 37), []])
def test_column_sequence_inference_and_copy_accounting(values):
    arr = np.asarray(values)
    try:
        expected = column_model(values)
    except (TypeError, ValueError) as exc:
        refusal(type(exc), str(exc), core.PortP5Column, values)
        return
    core.port_p5_bytes_copied(reset=True)
    column = core.PortP5Column(values)
    copied = expected.nbytes if arr.dtype not in (np.int64, np.int32, np.uint32, np.bool_) else 0
    assert core.port_p5_bytes_copied()["into"] == copied
    array_equal(np.asarray(column), expected)


def test_read_pin_and_previously_exported_alias_after_forget(tmp_path):
    import _gdsgen as gds
    import davinci

    path = tmp_path / "column.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, [(0, 0), (0, 7), (4, 7), (4, 0)]))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1)
    native = core.PortP5Column(layout._column_token(1, 0, "x"))
    public = core.PortP5Column(layer.x)
    rows = np.arange(len(layer.x), dtype=np.int64)[::-1]
    expected = layer.x[rows].astype(np.int64)
    array_equal(core.port_p5_gather(native, rows), expected)
    assert layout._forget(1, 0, "polygon")
    refusal(RuntimeError, "layer 1/0 has been forgotten -- its arrays viewed engine memory that is now released. "
            "Read it again to get a live layer.", core.port_p5_gather, native, [[0]])
    array_equal(core.port_p5_gather(public, rows), expected)
