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
"""The net stack's column admission against the preserved bodies of 67173255."""
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, flatness, placement
from davinci._port_p5_cmds import attributed_rows, host

pytestmark = pytest.mark.host

NARROW = ("bool", "uint8", "int8", "int16", "uint16", "int32", "uint32")
OTHER = ("uint64", "float64", "float32", ">i4", ">u4", ">i8")


def same(got, want):
    """Dtype, shape and bytes alike, for one ndarray or a tuple of them."""
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for a, b in zip(got, want):
            same(a, b)
        return
    assert isinstance(got, np.ndarray)
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert got.tobytes() == want.tobytes()


def ref_int64(values):
    """The base's cast, ``numpy.asarray(values, dtype=numpy.int64)``."""
    return np.asarray(values, dtype=np.int64)


def values_of(dtype, n):
    """A column of ``n`` values of ``dtype`` reaching the type's extremes."""
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return (np.arange(n) % 3 == 0).astype(dt)
    if dt.kind == "f":
        return (np.arange(n, dtype=np.float64) * 3.0 - n).astype(dt)
    info = np.iinfo(dt)
    span = int(info.max) - int(info.min) + 1 if dt.itemsize < 8 else 1 << 62
    out = ((np.arange(n, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(span)).astype(np.int64)
    out = (out + int(info.min)).astype(dt) if dt.itemsize < 8 else out.astype(dt)
    if n >= 2:
        out[0], out[1] = info.min, info.max
    return out


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize("n", [0, 1, 7, 300_000])
def test_narrow_columns_widen_like_the_numpy_cast(dtype, n):
    column = values_of(dtype, n)
    got = _kernel.port_netstack_int64(column)
    same(got, ref_int64(column))
    assert got is not column


@pytest.mark.parametrize("dtype", NARROW)
def test_strided_and_reversed_views_widen_like_the_numpy_cast(dtype):
    column = values_of(dtype, 200_001)
    for view in (column[::2], column[::-1], column[5:-3:7]):
        same(_kernel.port_netstack_int64(view), ref_int64(view))


@pytest.mark.parametrize("dtype", OTHER)
@pytest.mark.parametrize("n", [0, 5])
def test_other_dtypes_take_the_numpy_cast(dtype, n):
    column = values_of(dtype, n)
    if np.dtype(dtype).kind == "u" and n:
        column[0] = np.iinfo(np.dtype(dtype)).max
    if np.dtype(dtype) == np.uint64 and n:
        # astype wrapped 2**64 - 1 to -1; the native pass refuses it, naming the column
        with pytest.raises(OverflowError, match="^column holds a value outside int64$"):
            _kernel.port_netstack_int64(column)
    else:
        same(_kernel.port_netstack_int64(column), ref_int64(column))


def test_int64_comes_back_uncopied():
    column = values_of("int64", 50)
    assert _kernel.port_netstack_int64(column) is column
    view = column[::2]
    assert _kernel.port_netstack_int64(view) is view
    foreign = column.astype(">i8")
    same(_kernel.port_netstack_int64(foreign), ref_int64(foreign))


def test_array_like_and_compiled_columns():
    for source in ([3, 1, 2], (4, 5), np.arange(6, dtype=np.uint32).reshape(2, 3), 5, []):
        same(_kernel.port_netstack_int64(source), ref_int64(source))
    held = _kernel.PortP5Column(np.arange(9, dtype=np.uint32))
    same(_kernel.port_netstack_int64(held), ref_int64(held))
    held = _kernel.PortP5Column(np.arange(9, dtype=np.int64))
    same(_kernel.port_netstack_int64(held), ref_int64(held))


def test_refused_columns_keep_the_numpy_error():
    for bad in (np.array([1.5, -2.5]), np.array(["a"]), np.array([None, 1], dtype=object)):
        try:
            want = ref_int64(bad)
        except Exception as exc:  # noqa: BLE001
            with pytest.raises(type(exc)) as got:
                _kernel.port_netstack_int64(bad)
            assert str(got.value) == str(exc)
        else:
            same(_kernel.port_netstack_int64(bad), want)


# The preserved body (67173255), the oracle for attributed_rows.
def ref_attributed_rows(layer):
    if layer._layout is None:
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()
    if flatness._generated(layer):
        plan = placement.host_plan(layer._layout)
        variant = _kernel.facade_sequence(len(sizes), value=int(plan["ident"][int(plan["top"])]))
    else:
        holder, stored = flatness._holder(layer)
        column = flatness._variant_column(holder, "polygon", stored)
        if column is None:
            return None
        rows = layer._index_ref
        variant = (np.asarray(column, dtype=np.int64) if rows is None else
                   _kernel.port_p5_gather(host(column), host(rows)))
    return x, y, np.asarray(sizes, dtype=np.int64), variant


def stub_layer(sizes, rows=None, layout=True):
    x = np.arange(int(np.asarray(sizes).sum()), dtype=np.int32)
    y = x + 1
    return SimpleNamespace(_layout=object() if layout else None, _index_ref=rows,
                           _host_row_vertices=lambda: (x, y, sizes, None))


@pytest.fixture
def scene(monkeypatch):
    state = {"generated": False, "column": None}
    monkeypatch.setattr(flatness, "_generated", lambda layer: state["generated"])
    monkeypatch.setattr(flatness, "_holder", lambda layer: (layer, False))
    monkeypatch.setattr(flatness, "_variant_column", lambda holder, kind, stored: state["column"])
    monkeypatch.setattr(placement, "host_plan", lambda core: {"ident": [7, 9, 11], "top": 2})
    return state


def outcome(call, layer):
    try:
        return "ok", call(layer)
    except Exception as exc:  # noqa: BLE001
        return type(exc), str(exc)


def assert_same_outcome(layer):
    kind, got = outcome(attributed_rows, layer)
    want_kind, want = outcome(ref_attributed_rows, layer)
    assert kind is want_kind
    if kind == "ok":
        if want is None:
            assert got is None
        else:
            same(got[2:], want[2:])
            assert got[0] is want[0] and got[1] is want[1]
    else:
        assert got == want


@pytest.mark.parametrize("sizes_dtype", ["uint32", "int64", "int32"])
def test_generated_rows(scene, sizes_dtype):
    scene["generated"] = True
    for n in (0, 1, 9):
        sizes = np.full(n, 4, dtype=sizes_dtype)
        assert_same_outcome(stub_layer(sizes))


@pytest.mark.parametrize("variant_dtype", ["uint32", "int64", "int32"])
@pytest.mark.parametrize("sizes_dtype", ["uint32", "int64"])
def test_whole_column_attribution(scene, variant_dtype, sizes_dtype):
    for n in (0, 1, 9):
        sizes = np.full(n, 4, dtype=sizes_dtype)
        scene["column"] = (np.arange(n) * 3 % 5).astype(variant_dtype)
        assert_same_outcome(stub_layer(sizes))


def test_int64_columns_are_the_layers_own(scene):
    sizes = np.full(6, 4, dtype=np.int64)
    scene["column"] = np.arange(6, dtype=np.int64)
    x, y, got_sizes, variant = attributed_rows(stub_layer(sizes))
    assert got_sizes is sizes and variant is scene["column"]


@pytest.mark.parametrize("variant_dtype", ["uint32", "int64"])
def test_row_indexed_attribution(scene, variant_dtype):
    scene["column"] = np.array([5, 6, 7, 8], dtype=variant_dtype)
    rows = np.array([3, 3, 0, 2, 1], dtype=np.int64)
    assert_same_outcome(stub_layer(np.full(5, 4, dtype=np.uint32), rows=rows))


def test_no_layout_and_no_variants_answer_none(scene):
    assert attributed_rows(stub_layer(np.full(3, 4, dtype=np.uint32), layout=False)) is None
    scene["column"] = None
    assert attributed_rows(stub_layer(np.full(3, 4, dtype=np.uint32))) is None


def test_refusals_keep_the_base_order(scene):
    # a row index past the column AND a float sizes column: the gather refuses first
    scene["column"] = np.array([5, 6], dtype=np.uint32)
    layer = stub_layer(np.full(3, 4.0), rows=np.array([0, 9, 1], dtype=np.int64))
    kind, text = outcome(attributed_rows, layer)
    assert kind != "ok" and (kind, text) == outcome(ref_attributed_rows, layer)
    # a float sizes column alone is cast exactly as the base casts it
    scene["column"] = np.array([5, 6, 7], dtype=np.uint32)
    assert_same_outcome(stub_layer(np.array([4.0, 4.0, 4.0])))
    # an unsigned 64 bit variant column beyond int64: the base's cast wrapped it, the native cast
    # refuses it naming the column
    scene["column"] = np.array([1, 2, (1 << 63) + 5], dtype=np.uint64)
    with pytest.raises(OverflowError, match="^variant holds a value outside int64$"):
        attributed_rows(stub_layer(np.full(3, 4, dtype=np.uint32)))
    scene["column"] = np.array([1, 2, (1 << 63) - 1], dtype=np.uint64)
    assert_same_outcome(stub_layer(np.full(3, 4, dtype=np.uint32)))
