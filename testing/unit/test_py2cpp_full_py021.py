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
"""Stored ring addressing, frame resolution and host-plan compatibility."""
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, placement
from davinci.settings import settings
from test_py2cpp_full_py020 import design, plan_reference, refused, same

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def host_reference(core, top):
    p = plan_reference(core, top)
    names = ("cell_of", "matrix", "n_cells", "ident", "level", "top", "ct_angle", "ct_mag", "ct_mirror",
             "e_parent", "e_child", "n_ct", "s_ref_ct", "s_ref_cell", "s_parent", "s_parent_ct", "a_ref_ct",
             "a_ref_cell", "a_parent", "a_parent_ct", "s_dx", "s_dy", "a_x", "a_y", "a_cols", "a_rows",
             "a_csx", "a_csy", "a_rsx", "a_rsy", "_flat_multiplicity", "_tree")
    return {k: p[k] for k in names}


def test_cached_counts_and_plan(tmp_path):
    core = design(tmp_path / "cache.gds")
    plan = placement.host_plan(core)
    cells, counts = placement.host_cell_counts(core, [])
    same(plan, host_reference(core, 2))
    same(cells, plan["cell_of"])
    same(counts, plan["_flat_multiplicity"])
    assert placement.host_plan(core) is plan
    plan["caller"] = 7
    assert placement.host_plan(core)["caller"] == 7
    original = cells.copy()
    core.read_layer(1, 0)
    new = placement.host_plan(core)
    same(new, host_reference(core, 2))
    grown, again = placement.host_cell_counts(core, [len(cells)])
    same(cells, original)
    same(grown, new["cell_of"])
    assert grown is not cells and again is counts and new is not plan
    core.chosen_top_cells = [0]
    single = placement.host_plan(core)
    same(single, host_reference(core, 0))
    tables = placement._host_placements(core, single["cell_of"], single["_tree"].live_rows())
    for key in tables:
        same(tables[key], single[key])


def orientation(x, y):
    dx, dy = (a - a[0] for a in (x, y))
    dx, dy = dx.astype(float), dy.astype(float)
    return np.sum(dx * np.roll(dy, -1) - np.roll(dx, -1) * dy) > 0


def stored_reference(layer, rows=None):
    x, y, offsets, sizes = (np.asarray(c) for c in (layer._x, layer._y, layer._offsets, layer._sizes))
    chosen = slice(None) if rows is None else rows
    return x, y, offsets[:-1][chosen], sizes[chosen].astype("i8"), layer._polygon_array.cell_trans_id[chosen]


def drawing(path, repeats, displacement):
    box = gds.boundary(1, 0, [(0, 0), (0, 8), (10, 8), (10, 0)])
    triangle = gds.boundary(1, 0, [(30, 0), (35, 8), (40, 0)])
    data = gds.structure("LEAF", (box + triangle) * repeats)
    data += gds.structure("TOP", gds.sref("LEAF", displacement, 20, reflect=True))
    path.write_bytes(gds.library(data))
    return _core.Layout(str(path)).read_layer(1, 0)


def expansion(stored, dx, dy, window):
    x, y, starts, sizes, _ = stored
    xx, yy, counts, sources = [], [], [], []
    for i, (first, n) in enumerate(zip(starts, sizes)):
        vx = x[first:first + n] + dx
        vy = dy - y[first:first + n]
        if window and (vx.max() < window[0] or vy.max() < window[1] or vx.min() > window[2] or vy.min() > window[3]):
            continue
        if orientation(vx, vy):
            vx, vy = vx[::-1], vy[::-1]
        xx.extend(vx)
        yy.extend(vy)
        counts.append(n)
        sources.append(i)
    return tuple(np.asarray(col, dtype=dtype) for col, dtype in
                 zip((counts, xx, yy, sources), ("i8", x.dtype, y.dtype, "i8")))


@pytest.mark.parametrize("dx", [12, (1 << 31) - 1])
@pytest.mark.parametrize("repeats", [0, 1, 3])
def test_stored_and_flatten(tmp_path, dx, repeats):
    layer = drawing(tmp_path / "stored.gds", repeats, dx)
    stored = stored_reference(layer)
    for rows in (None, np.arange(0, len(stored[3]), 2, dtype="i8")):
        selected = layer if rows is None else layer.select(rows)
        for got, expected in zip(placement._stored_rings(selected), stored_reference(layer, rows), strict=True):
            same(got, expected)
    for window in (None, (dx, -100, dx + 11, 100), (0, -1, 0, -2)):
        actual = placement.native_flatten(layer, with_source=True, window=window)
        for got, expected in zip(actual, expansion(stored, dx, 20, window), strict=True):
            same(got, expected)


@pytest.mark.parametrize("dtype", ["i4", "i8"])
def test_prefix_orientation_and_frame_merge(dtype):
    first, last = -(1 << 31) + 1, (1 << 31) - 1
    x = np.array([first, first, last, last, 0, 0, 12, 12], dtype=dtype)
    y = np.array([0, 10, 10, 0, 0, 6, 6, 0], dtype=dtype)
    for sizes in ([], [4], [4, 4]):
        n = np.array(sizes, dtype="i8")
        starts = np.cumsum(n) - n
        same(placement._exclusive_sum(n), starts)
        expected = np.array([orientation(x[i:i + k], y[i:i + k]) for i, k in zip(starts, n)], dtype="u1")
        same(placement._counter_clockwise(x, y, starts, n), expected)
    a = np.array([0, 0, 6, 6, 4, 4, 10, 10], dtype=dtype)
    b = np.array([0, 8, 8, 0] * 2, dtype=dtype)
    got = placement._merged_in_own_frames(a, b, [0, 4], [4, 4], [7, 7], [0, 1], [9, 9])
    assert set(zip(got[0], got[1])) == {(0, 0), (0, 8), (10, 8), (10, 0)}
    assert not orientation(*got[:2])
    for column, values, kind in zip(got[2:], [[4], [7], [0]], ["i8", "u4", "u1"]):
        same(column, np.array(values, dtype=kind))
    assert placement._merged_in_own_frames(a, b, [], [], [], [], []) is None
    refused(ValueError, "ring sizes: negative or overflow", placement._exclusive_sum, [5, -1])
    refused(ValueError, "one cell per picked frame ring required", placement._merged_in_own_frames,
            a, b, [900], [4], [7], [8], [])


def test_resolution_alias_and_fault_order(tmp_path):
    layer = drawing(tmp_path / "frames.gds", 1, 12)
    tree = placement.layout_tree(layer._layout)
    x, y, first, size, owner = stored_reference(layer, [0])
    original = (x, y, first, size, owner)
    answer = placement._resolved_in_own_frames(tree, layer, *original)
    assert all(a is b for a, b in zip(answer, original)) and answer[-1] is None
    refused(ValueError, "frame coordinate dimensions or widths differ", placement._resolved_in_own_frames,
            tree, layer, x, y.astype("i8"), first, size, owner.astype("i8"))
    refused(ValueError, "own_frame_cells: start, size and owner need one entry per ring",
            placement._resolved_in_own_frames, tree, layer, x.reshape(1, -1), y, first, size, [])
    layer._offsets = np.array([len(x) + 1, 4, 8], dtype="i8")
    layer._polygon_array.cell_trans_id = np.full(2, 999, dtype="u4")
    refused(ValueError, "flatten: ring 0's vertices lie outside x / y", placement.native_flatten, layer)


def test_foreign_reference_gathers():
    rows = np.array([1, 0, 1], dtype="u4")
    base = SimpleNamespace(x=np.arange(6, dtype="i4"), y=np.arange(6, dtype="i4"),
                           offsets=np.array([0, 3, 6], dtype="i2"), sizes=np.array([3, 3], dtype="u2"),
                           polygon_array=SimpleNamespace(cell_trans_id=np.array([2.5, 3.75])))
    ref = SimpleNamespace(_refbase=lambda: base, _index_ref=rows)
    out = placement._stored_rings(ref)
    assert out[0] is base.x and out[1] is base.y
    for answer, col in zip(out[2:], (base.offsets, base.sizes, base.polygon_array.cell_trans_id)):
        dtype = col.dtype if col is base.polygon_array.cell_trans_id else np.int64
        same(answer, col.astype(np.int64)[rows].astype(dtype))


@pytest.mark.parametrize("p3", [False, True])
def test_stored_reference_keeps_native_rows_until_export(tmp_path, p3):
    from davinci import _kernel

    layer = drawing(tmp_path / "indices.gds", 2, 12)
    positions = np.array([0, 2], dtype=np.int64)
    ref = layer.select(positions)
    rows = (_kernel.port_p3_checked(layer.size, positions, _owned=True) if p3 else
            _kernel.facade_column(positions, _native=True))
    ref._index_ref = rows
    for got, want in zip(placement._stored_rings(ref), stored_reference(layer, positions), strict=True):
        same(got, want)
    assert _kernel._slot_argument(rows) is rows
    ref.index_ref[:] = [1, 3]
    for got, want in zip(placement._stored_rings(ref), stored_reference(layer, [1, 3]), strict=True):
        same(got, want)
