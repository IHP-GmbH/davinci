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
"""Native views of read layer tables, checked against the public column exports."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import _gdsgen as gds
import davinci

pytestmark = pytest.mark.host
STALE = ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
         "that is now released. Read it again to get a live layer.")


def _open(tmp_path, repeats=1):
    """Write a GDS with duplicates, a keyhole ring and a promoting layer.

    Returns
    -------
    davinci.Layout
        The open layout, before either layer is read.
    """
    triangle = gds.boundary(1, 0, [(-3, -7), (-3, 19), (11, 13)])
    hole = gds.boundary(1, 0, [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
                               (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)])
    hi = (1 << 31) - 1
    wide = gds.boundary(2, 0, [(hi - 10, -5), (hi - 5, 10), (hi, -5)])
    records = (triangle + hole + triangle) * repeats + wide
    path = tmp_path / f"columns_{repeats}.gds"
    path.write_bytes(gds.library(gds.structure("TOP", records)))
    return davinci.Layout(str(path))


def _check_view(token, exported, start=0, count=None):
    """Compare a native span to the corresponding slice of the public export.

    Parameters
    ----------
    token, exported : object
        Live owners of the native and public views of this column.
    """
    source = np.asarray(exported)
    width = source.itemsize
    count = source.size - start if count is None else count
    address, length, stride, writable = token._view(source.dtype.name, width, start, count)
    assert (length, stride, writable) == (count, 1, source.flags.writeable)
    if count:
        assert address == source.ctypes.data + start * width
        ctype = np.ctypeslib.as_ctypes_type(source.dtype)
        got = (ctype * length).from_address(address)
        np.testing.assert_array_equal(np.ctypeslib.as_array(got), source[start:start + count])


def test_columns_across_promotion(tmp_path):
    """Held narrow buffers and new wide tokens both alias the right exports.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture directory.
    """
    layout = _open(tmp_path)
    near = layout.read_layer(1)
    x32 = near.x
    assert x32.dtype == np.int32
    early = layout._column_token(1, 0, "x")
    _check_view(early, x32)
    _check_view(early, x32, 2, 5)
    _check_view(layout._column_token(1, 0, "y"), near.y)
    sizes = layout._column_token(1, 0, "sizes")
    assert near.sizes.dtype == np.uint32
    _check_view(sizes, near.sizes)
    assert sizes._vertex_count() == int(near.sizes.sum()) == x32.size
    count = near.sizes[0]
    try:
        near.sizes[0] = count + 1
        assert sizes._vertex_count() == x32.size + 1
    finally:
        near.sizes[0] = count
    wide = layout.read_layer(2)
    assert wide.x.dtype == near.x.dtype == np.int64
    assert int(wide.x.max()) == (1 << 31) - 1
    _check_view(layout._column_token(2, 0, "x"), wide.x)
    _check_view(layout._column_token(1, 0, "x"), near.x)
    _check_view(early, x32)
    np.testing.assert_array_equal(x32, near.x)


@pytest.mark.parametrize("kind,width,error,message", [
    ("uint32", 4, ValueError, "Buffer dtype mismatch, expected 'uint32_t' but got 'int'"),
    ("int32", 8, ValueError,
     "Item size of buffer (4 bytes) does not match size of 'int32_t' (8 bytes)"),
])
def test_checked_dtype(tmp_path, kind, width, error, message):
    """Type and item size are independently checked, even for an empty slice.

    Parameters
    ----------
    kind, width, error, message : object
        Requested representation and its refusal.
    """
    layout = _open(tmp_path)
    layout.read_layer(1)
    token = layout._column_token(1, 0, "x")
    with pytest.raises(error) as exc:
        token._view(kind, width, 0, 0)
    assert type(exc.value) is error and str(exc.value) == message


@pytest.mark.parametrize("number", [1, 71], ids=["populated", "empty"])
def test_slice_boundaries(tmp_path, number):
    """Zero items at the end are valid, including on a missing GDS layer.

    Parameters
    ----------
    number : int
        Layer number to read.
    """
    layout = _open(tmp_path)
    read = layout.read_layer(number)
    token = layout._column_token(number, 0, "x")
    n = len(read.x)
    assert bool(n) == (number == 1)
    _check_view(token, read.x, n, 0)
    assert layout._column_token(number, 0, "sizes")._vertex_count() == n
    for start, count in [(n + 1, 0), (n, 1), (0, n + 1), (-1, 0),
                         (0, -1), (1, (1 << 63) - 1)]:
        with pytest.raises(IndexError) as exc:
            token._view("int32", 4, start, count)
        assert type(exc.value) is IndexError and str(exc.value) == "column row out of range"


def test_reread_invalidates_only_the_old_token(tmp_path):
    """Rereading reuses the layer identity and leaves held NumPy exports live.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture directory.
    """
    layout = _open(tmp_path)
    held = layout.read_layer(1).x
    old = layout._column_token(1, 0, "x")
    snapshot = held.copy()
    wide = layout.read_layer(2)
    unaffected = layout._column_token(2, 0, "sizes")
    assert layout._forget(1, 0, "polygon")
    fresh = layout.read_layer(1)
    with pytest.raises(RuntimeError) as exc:
        old._view("int32", 4, 0, held.size)
    assert type(exc.value) is RuntimeError and str(exc.value) == STALE
    assert unaffected._vertex_count() == wide.x.size
    _check_view(layout._column_token(1, 0, "x"), fresh.x)
    assert not np.shares_memory(fresh.x, held)
    np.testing.assert_array_equal(held, snapshot)
    np.testing.assert_array_equal(fresh.x, snapshot)


@pytest.mark.parametrize("layout_first", [True, False])
def test_destruction_order(tmp_path, layout_first):
    """A token holds the layer memory independently of the layout wrapper.

    Parameters
    ----------
    layout_first : bool
        Which owner is collected first.
    """
    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    owner = weakref.ref(np.asarray(layer.x).base.obj.owner)
    core = weakref.ref(layout.core)
    expected = len(layer.x)
    token = layout._column_token(1, 0, "sizes")
    del layer
    if layout_first:
        del layout
        gc.collect()
        assert core() is None and owner() is not None
        assert token._vertex_count() == expected
        del token
    else:
        del token
        gc.collect()
        assert core() is not None and owner() is not None
        assert layout._column_token(1, 0, "sizes")._vertex_count() == expected
        del layout
    gc.collect()
    assert core() is None and owner() is None


def _race_reader(token, start, expected):
    """Run whole-column native reads as a release races their admission.

    Parameters
    ----------
    token, start, expected : object
        Ring size token, shared barrier and vertex total before release.
    """
    assert token._vertex_count() == expected
    start.wait()
    for _ in range(100):
        try:
            result = token._vertex_count()
        except RuntimeError as exc:
            assert type(exc) is RuntimeError and str(exc) == STALE
            return
        assert result == expected


def test_worker_release(tmp_path):
    """Only the token pins its detached tables as several native reads race.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture directory.
    """
    layout = _open(tmp_path, 2048)
    read = layout.read_layer(1)
    expected = read.x.size
    owner = weakref.ref(np.asarray(read.x).base.obj.owner)
    del read
    token = layout._column_token(1, 0, "sizes")
    readers = 4
    start = Barrier(readers + 1, timeout=30)
    with ThreadPoolExecutor(readers) as pool:
        futures = [pool.submit(_race_reader, token, start, expected) for _ in range(readers)]
        start.wait()
        assert layout._forget(1, 0, "polygon")
        assert layout.read_layer(1).x.size == expected
        for future in futures:
            future.result()
    assert owner().holds_tables
    with pytest.raises(RuntimeError) as exc:
        token._vertex_count()
    assert type(exc.value) is RuntimeError and str(exc.value) == STALE
    del token, exc
    gc.collect()
    assert owner() is None
