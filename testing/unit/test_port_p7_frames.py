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
"""Native per-cell frame merges, packed columns and projection parity."""

import gc

import numpy as np
import pytest

from davinci import _kernel, placement
from test_port_p7_rows import _fail

pytestmark = pytest.mark.host


def _columns(dtype=np.int64):
    """Two cell bands with identical coordinates and deliberately unsorted cell IDs."""
    x = np.array([0, 0, 20, 20, 10, 10, 30, 30, 0, 0, 20, 20], dtype=dtype)
    y = np.array([0, 20, 20, 0, 0, 20, 20, 0, 0, 20, 20, 0], dtype=dtype)
    return x, y, np.array([0, 4, 8]), np.array([4, 4, 4]), np.array([9, 9, 7], dtype=np.uint32)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_cell_bands_keep_owner_and_ring_order(dtype, monkeypatch):
    """Overlapping same-cell rectangles merge; another cell remains independent."""
    monkeypatch.setattr(placement, "_exclusive_sum", _fail)
    monkeypatch.setattr(placement, "_counter_clockwise", _fail)
    args = _columns(dtype)
    got = placement._merged_in_own_frames(*args, np.arange(3), np.array([8, 8, 2]))
    x, y, sizes, owner, hole = got
    assert sizes.tolist() == [4, 4] and owner.tolist() == [9, 7] and hole.tolist() == [0, 0]
    assert sorted(zip(x[:4], y[:4])) == [(0, 0), (0, 20), (30, 0), (30, 20)]
    assert sorted(zip(x[4:], y[4:])) == [(0, 0), (0, 20), (20, 0), (20, 20)]
    assert x.dtype == y.dtype == np.int64 and owner.dtype == np.uint32
    del args, got
    gc.collect()
    assert x.shape == (8,) and x.base is not None


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_frame_resolution_keeps_original_vertex_storage(dtype):
    """Unchosen row starts retain their original addressing; merged rows follow the old vertices."""
    args = _columns(dtype)
    got = _kernel.p7_resolve_frames(*args, [False, True], [0]*7+[0, 0, 1], 64, 2**58)
    x, y, starts, sizes, owner, hole = got
    assert x.dtype == y.dtype == dtype
    assert x[:12].tolist() == args[0].tolist() and y[:12].tolist() == args[1].tolist()
    assert starts.tolist() == [8, 12] and sizes.tolist() == [4, 4]
    assert owner.tolist() == [7, 9] and hole.tolist() == [0, 0]
    assert _kernel.p7_resolve_frames(*args, [False, False], [0]*10, 64, 2**58) is None
    assert _kernel.p7_resolve_frames(*args, [False, True], [0]*7+[0, 0, 1], 64, 1) is None


def test_frame_validation_and_orientation():
    """Malformed starts, picks and mappings raise; each ring orientation is decided independently."""
    args = _columns()
    with pytest.raises(ValueError, match="one cell"):
        _kernel.p7_merge_frames(*args, [0], [], 64, 2**58)
    with pytest.raises(ValueError, match="picked frame"):
        _kernel.p7_merge_frames(*args, [3], [0], 64, 2**58)
    with pytest.raises(ValueError, match="outside vertex"):
        _kernel.p7_merge_frames(args[0], args[1], [100, 4, 8], *args[3:], [0], [0], 64, 2**58)
    with pytest.raises(ValueError, match="outside mapping"):
        _kernel.p7_resolve_frames(*args, [True], [0], 64, 2**58)
    x = np.array([0, 0, 20, 20, 0, 20, 20, 0], dtype=np.int64)
    y = np.array([0, 20, 20, 0, 0, 0, 20, 20], dtype=np.int64)
    assert placement._counter_clockwise(x, y, np.array([0, 4]), np.array([4, 4])).tolist() == [0, 1]
    empty = np.empty(0, dtype=np.int64)
    assert placement._counter_clockwise(empty, empty, empty, empty).shape == (0,)


def _deep_layout(path, flat):
    """Four levels, every orthogonal orientation, mirrored arrays and repeated placements."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    li = layout.layer(1, 0)
    leaf = layout.create_cell("LEAF")
    leaf.shapes(li).insert(kdb.Polygon([kdb.Point(0, 0), kdb.Point(300, 200), kdb.Point(0, 400)]))
    holed = kdb.Polygon(kdb.Box(1000, 0, 1800, 800))
    holed.insert_hole(kdb.Box(1200, 200, 1600, 600))
    leaf.shapes(li).insert(holed)
    leaf.shapes(li).insert(kdb.Polygon.ellipse(kdb.Box(2000, 0, 2800, 800), 24))
    c, d, top = [layout.create_cell(n) for n in ("C", "D", "TOP")]
    c.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans()))
    d.insert(kdb.CellInstArray(c.cell_index(), kdb.Trans()))
    for code in range(8):
        tr = kdb.Trans(code % 4, code >= 4, (code % 4)*5000, (code//4)*6000)
        top.insert(kdb.CellInstArray(d.cell_index(), tr, kdb.Vector(30000, 0), kdb.Vector(0, 30000), 2, 2))
    top.insert(kdb.CellInstArray(d.cell_index(), kdb.Trans()))
    if flat:
        top.flatten(-1, True)
    layout.write(str(path))
    return kdb.Region(top.begin_shapes_rec(li)).merged()


@pytest.mark.parametrize("flat", [True, False])
def test_projection_uses_native_frame_assembly(tmp_path, monkeypatch, flat):
    """The routed merge equals the geometry oracle, with native frame assembly traced."""
    import klayout.db as kdb
    import davinci
    from davinci.cpproute import CppLayer
    from davinci.settings import settings

    path = tmp_path / "frame_projection.gds"
    want = _deep_layout(path, flat)
    before = settings.device
    settings.device = "cpu"
    original, calls = _kernel.placement_resolve, []

    def traced(*args):
        calls.append("native")
        return original(*args)

    monkeypatch.setattr(_kernel, "placement_resolve", traced)
    monkeypatch.setattr(placement, "_merged_in_own_frames", _fail)
    monkeypatch.setattr(placement, "_exclusive_sum", _fail)
    try:
        layout = davinci.Layout(str(path))
        layer = CppLayer.adopt(layout.read_layer(1, 0))
        x, y, sizes = layer._cpp_region().hull_and_hole_rings()
        got, at = kdb.Region(), 0
        for size in sizes:
            ring = kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at+size], y[at:at+size])])
            if placement._counter_clockwise(x[at:at+size], y[at:at+size], [0], [size])[0]:
                got -= kdb.Region(ring)
            else:
                got += kdb.Region(ring)
            at += size
        assert (got ^ want).is_empty()
        placement.route_projection(layer, own_frame=True)
        assert calls
    finally:
        settings.device = before


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_orientation_retains_input_width_differences(dtype):
    """The reference subtracts in the input width before its float64 orientation pass."""
    x = np.array([-(2**31)+1, -(2**31)+1, 2**31-1, 2**31-1], dtype=dtype)
    y = np.array([0, 10, 10, 0], dtype=dtype)
    assert placement._counter_clockwise(x, y, [0], [4]).tolist() == [int(dtype == np.int32)]
