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
"""Flat operand admission, dynamic coordinate widths and windowed projection."""
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, _cppcmds as cmds, _kernel as kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_cmd_edges import _source

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def box(x, y=0, side=5):
    return [(x, y), (x, y + side), (x + side, y + side), (x + side, y)]


def columns(rings, width):
    points = np.asarray([pt for ring in rings for pt in ring], dtype=width).reshape(-1, 2)
    return points[:, 0].copy(), points[:, 1].copy(), np.asarray(list(map(len, rings)), dtype=np.int64)


def same_columns(got, want):
    for actual, expected in zip(got, want, strict=True):
        if isinstance(actual, kernel._PinnedColumn):
            actual = actual.export()
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("rings", [[], [box(-(1 << 31))], [box(4), box(4), box((1 << 31) - 6)]])
def test_flat_admission_and_bridge(rings, width):
    layer = _source(rings, width)
    wanted = columns(rings, width)
    flat = cmds._flat_rows(layer)
    same_columns(flat[:3], wanted)
    assert flat[3:] == (False, False)
    same_columns(cmds._bridged_rows(layer), tuple(col.astype(np.int64) for col in wanted))
    adopted = CppLayer.adopt(layer)
    assert cmds._holds_no_rows(layer) == (len(rings) == 0)
    region = adopted._cpp_region()
    assert region.count() == len(set(tuple(r) for r in rings))
    assert region.exact_area() == len(set(tuple(r) for r in rings)) * 25
    assert adopted._cpp_region() is region


def _validate(x, y, sizes, starts):
    allowed = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64]
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("C++ bridge x/y must be equal one-dimensional columns")
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("C++ bridge x/y must share dynamic int32 or int64 width")
    if sizes.dtype not in allowed or starts.dtype not in allowed:
        raise TypeError("polygon sizes/starts must be integer index/count columns")
    if sizes.ndim != 1 or starts.ndim != 1 or len(sizes) != len(starts):
        raise ValueError("polygon sizes/starts must be equal 1-D columns")
    windows = list(zip(map(int, starts), map(int, sizes)))
    if any(s < 0 or n < 0 for s, n in windows):
        raise ValueError("polygon sizes/starts cannot be negative")
    if any(s + n > len(x) for s, n in windows):
        raise ValueError("polygon window lies outside the vertex columns")
    if any(s + n > t for (s, n), (t, _) in zip(windows, windows[1:])):
        raise ValueError("polygon windows must be ordered and non-overlapping")


@pytest.mark.parametrize("y,sizes,starts", [
    (np.arange(4.), [-1, 12], [0, 1]), (np.arange(5, dtype=np.int64), [-1], [1]),
    (np.arange(5, dtype=np.int32), np.asarray([4.]), [9]),
    (np.arange(5, dtype=np.int32), [[4]], [9]), (np.arange(5, dtype=np.int32), [-1, 9], [0, -2]),
    (np.arange(5, dtype=np.int32), [3, 3], [0, 3]), (np.arange(5, dtype=np.int32), [3, 2], [0, 2]),
])
def test_malformed_carrier_first_error(y, sizes, starts):
    x = np.arange(5, dtype=np.int32)
    with pytest.raises((ValueError, TypeError)) as want:
        _validate(x, y, np.asarray(sizes), np.asarray(starts))
    layer = SimpleNamespace(is_ref=False, x=x, y=y, sizes=sizes, starts=starts)
    with pytest.raises(type(want.value)) as got:
        cmds._bridged_rows(layer)
    assert type(got.value) is type(want.value) and str(got.value) == str(want.value)


def test_host_protocol_and_forgotten_order():
    class Foreign:
        device = "host"

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            raise RuntimeError("external buffer unavailable")

    assert cmds._host_column(Foreign()) is None
    assert not cmds._holds_no_rows(SimpleNamespace(_valid=False))
    data = np.arange(3)
    assert cmds._host_column(data) is data
    np.testing.assert_array_equal(cmds._host_column([4, 2]), [4, 2])
    carrier = SimpleNamespace(is_ref=False, starts=[-1], x=Foreign(), y=data, sizes=[8])
    with pytest.raises(TypeError) as error:
        cmds._bridged_region(carrier, 1)
    assert str(error.value) == "native ring admission requires host buffers"


def test_reference_bridges_only_the_selected_vertex_windows():
    rings = [box(-7), [(2, 0), (2, 3), (5, 0)], box(41)]
    parent = _source(rings, np.int32)
    positions = np.array([0, 2], dtype=np.int64)
    reference = parent.select(positions)
    expected = columns([rings[i] for i in positions], np.int32)
    same_columns(cmds._flat_rows(reference)[:3], expected)
    same_columns(cmds._bridged_rows(reference, _native=True), tuple(c.astype(np.int64) for c in expected))


def placed(tmp_path):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, box(0)))
    top = gds.structure("TOP", gds.sref("LEAF", 0, 0) + gds.sref("LEAF", 100, 0))
    path = tmp_path / "placed.gds"
    path.write_bytes(gds.library(leaf + top))
    return Layout(str(path)).read_layer(1, 0)._source


def test_windowed_projection_and_cover(tmp_path, monkeypatch):
    layer = placed(tmp_path)
    monkeypatch.setattr(cmds, "_SPLIT_MIN_ROWS", 2)
    # One dbu growth includes the first box. The second placement lies outside.
    partner = kernel.Region.from_rings(1, *columns([box(6)], np.int64))
    window = np.asarray([[5, -1, 12, 6]], dtype=np.int64)
    xs, ys = np.asarray(layer.x), np.asarray(layer.y)
    if sum(int(x) * int(b) - int(y) * int(a) for x, y, a, b in
           zip(xs, ys, np.roll(xs, -1), np.roll(ys, -1))) > 0:
        xs, ys = xs[::-1], ys[::-1]
    want = xs, ys, np.asarray([len(xs)], dtype=np.int64)
    assert cmds._flat_row_count(layer) == 2
    for got in (cmds.flat_rows_within(layer, window), cmds._flat_rows_near(layer, partner)):
        same_columns(got[:3], want)
        assert got[3:] == (True, False, 2)
        assert all(isinstance(col, np.ndarray) for col in got[:3])
    from davinci import placement
    project = placement.route_projection
    calls = []

    def observed(source, own_frame=False, windows=None):
        calls.append(windows.copy())
        return project(source, own_frame=own_frame, windows=windows)

    monkeypatch.setattr(placement, "route_projection", observed)
    same_columns(cmds._flat_rows_near(layer, partner, _native=True)[:3], want)
    np.testing.assert_array_equal(calls[0], window)
    monkeypatch.setattr(cmds, "_COVER_MOST_POLYGONS", 0)
    assert cmds._flat_rows_near(layer, partner) is None


def test_projection_error_translation(monkeypatch):
    from davinci import placement

    def refused(*args, **kwargs):
        raise OverflowError("coordinate outside run width")
    monkeypatch.setattr(placement, "route_projection", refused)
    with pytest.raises(NotImplementedError) as error:
        cmds.flat_rows_within(None, [])
    assert str(error.value) == "the flat projection is refused: coordinate outside run width"
    assert type(error.value.__cause__) is OverflowError


def test_forgotten_carrier_refuses_before_projection(tmp_path, monkeypatch):
    from test_py2cpp_full_f0 import _open

    core = _open(tmp_path)
    read = core.read_layer(1, 0)
    source = getattr(read, "_source", None)
    source = read if source is None else source
    assert core._forget(1, 0, "polygon")
    assert not cmds._holds_no_rows(source)
    monkeypatch.setattr(cmds, "_flat_rows", lambda *args, **kwargs: pytest.fail("read past admission"))
    with pytest.raises(RuntimeError) as got:
        cmds._bridged_rows(source)
    assert str(got.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                              "that is now released. Read it again to get a live layer.")
