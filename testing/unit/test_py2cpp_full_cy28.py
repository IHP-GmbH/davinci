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
"""Hierarchy, winding-marker and rectangle-filter exports on the CPU."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _hier(offsets=()):
    arrays = "a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    n = len(offsets)
    return dict(dict.fromkeys(arrays.split(), ()), cell_count=3, tops=[0], s_parent=[0] * n,
                s_child=[1] * n, s_code=[0] * n, s_x=list(offsets), s_y=[0] * n)


def _box(x, y, w=4, h=4):
    return [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]


def _rows(rings, cells, dtype=np.int32):
    xy = np.array([p for ring in rings for p in ring], dtype).reshape(-1, 2)
    return dict(x=xy[:, 0], y=xy[:, 1], sizes=np.array(list(map(len, rings)), np.uint32),
                cell=np.asarray(cells, dtype=np.int16))


def _cycle(ring):
    # Polygon streams may choose any initial vertex. Preserve winding and all vertices.
    return min(ring[i:] + ring[:i] for i in range(len(ring)))


def _read(x, y, sizes):
    for col in (x, y, sizes):
        assert col.dtype == np.int64 and col.ndim == 1 and col.flags.writeable
    assert sum(sizes) == len(x) == len(y)
    stops = np.cumsum(np.r_[0, sizes])
    return [_cycle(list(zip(x[a:b].tolist(), y[a:b].tolist()))) for a, b in zip(stops[:-1], stops[1:])]


def _placed(box, offsets, mode):
    resident = [[(x + dx, y) for x, y in box] for dx in reversed(offsets)]
    if mode == "resident" or len(resident) < 2:
        return resident
    (x, y), _, (right, top), _ = box
    return [_box(x + min(offsets), y, right - x + max(offsets) - min(offsets), top - y)]


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_hierarchy_copies_and_measures_placement_touches(n, dtype):
    offsets = [0, 3][:n]
    x = (1 << 31) - 5 if dtype == np.int32 else (1 << 34)
    box, noise = _box(x, 0), _box(0, 12)
    # Cell 2 is never placed. Repeated shapes in cell 1 have one hull.
    source = ([box] * n + [noise]) if n else []
    cells = ([1] * n + [2]) if n else []
    rows = _rows(source, cells, dtype)
    if n == 1:
        rows = {k: kernel.facade_column(v, _native=True) for k, v in rows.items()}
    hier = _hier(offsets)
    table = kernel.PlacementTable(hier)
    merge = kernel.HierMerge(hier, rows, 0, threads=1, placements=table)
    del rows, hier, table
    assert merge.stats()["stored_rows"] == len(source)
    m = merge.merged()
    hulls = [box, noise] if n else []
    assert _read(m["hx"], m["hy"], m["hsizes"]) == list(map(_cycle, hulls))
    assert _read(m["ox"], m["oy"], m["osizes"]) == []
    np.testing.assert_array_equal(m["hcell"], np.array([1, 2] if n else [], np.int64), strict=True)
    np.testing.assert_array_equal(m["oowner"], np.empty(0, np.int64), strict=True)
    expected_marks = np.array([len(offsets) > 1, False] if n else [], dtype=bool)
    mask = merge.marks()
    np.testing.assert_array_equal(mask, expected_marks, strict=True)
    mask[:] = ~mask
    flags = merge.marks(_native=True)
    for mode in ("resident", "clusters", "top_pool"):
        view = merge.flat_view(mode)
        assert _read(*view) == list(map(_cycle, _placed(box, offsets, mode)))
        for col, pin in zip(view, merge.flat_view(mode, _native=True)):
            np.testing.assert_array_equal(pin.export(), col, strict=True)
    del merge
    np.testing.assert_array_equal(flags.export(), expected_marks, strict=True)


def test_hole_export_owns_its_coordinates_and_keeps_hull_first():
    outer, hole = _box(-8, -8, 16, 16), _box(-4, -4, 8, 8)[::-1]
    ring = outer + [outer[0]] + hole + [hole[0]]
    merge = kernel.HierMerge(_hier(), _rows([ring], [0]), 0, threads=1)
    result = merge.merged()
    assert _read(result["hx"], result["hy"], result["hsizes"]) == [_cycle(outer)]
    assert _read(result["ox"], result["oy"], result["osizes"]) == [_cycle(hole)]
    np.testing.assert_array_equal(result["oowner"], np.array([0], np.int64), strict=True)
    pins = merge.flat_view(_native=True)
    # Identity placement emits the original first vertices and visits the hull before its holes.
    raw = tuple(np.concatenate([result["h" + field], result["o" + field]]) for field in ("x", "y", "sizes"))
    for pin, expected in zip(pins, raw):
        np.testing.assert_array_equal(pin.export(), expected, strict=True)
    for col in result.values():
        assert col.flags.owndata
        col[:] = -91
    del merge
    assert _read(*(pin.export() for pin in pins)) == [_cycle(outer), _cycle(hole)]


def _strange(boxes, turns, ids):
    # For repeated traversals of a rectangle, exactly |winding| > 1 is marked.
    return ([b for b, t in zip(boxes, turns) if abs(t) > 1],
            np.array([v for v, t in zip(ids, turns) if abs(t) > 1], np.int64))


@pytest.mark.parametrize("n", [0, 1, 4])
@pytest.mark.parametrize("with_ids", [False, True])
def test_winding_markers_stay_in_source_and_variant_order(n, with_ids):
    boxes = [_box((1 << 31) - 6, 0), _box(0, 0), _box(0, 0), _box(-10, 4)][:n]
    turns = [2, 1, -3, 2][:n]
    rows = _rows([(b if t > 0 else b[::-1]) * abs(t) for b, t in zip(boxes, turns)], [0] * n)
    ids = np.array([5, 8, -2, 5][:n], dtype=">i4")
    want, variants = _strange(boxes, turns, ids if with_ids else [0] * n)
    cells = kernel.facade_column(ids, _native=True) if with_ids else None
    got = kernel.strange_polygon_check(rows["x"], rows["y"], rows["sizes"], cells)
    assert _read(*got[:3]) == list(map(_cycle, want))
    np.testing.assert_array_equal(got[3], variants, strict=True)


def _rect_keep(first, wide, owner, layer, modes, rows, edge_frames, marker_frames):
    # Match whole edges by row, rounded pieces by their last exact framed subject edge.
    markers, edges = list(zip(*first)), list(zip(*wide))
    source = {(*edge, frame): r for r, (edge, frame) in enumerate(zip(edges, edge_frames)) if layer[r] == 0}
    matched = []
    for i, marker in enumerate(markers):
        r = rows[i] if rows is not None else source.get((*marker, marker_frames[i]), -1)
        matched.append(r if 0 <= r < len(edges) and not layer[r] and marker == edges[r] else -1)
    excluded = set()
    for r in set(matched) - {-1}:
        a = b = r
        while a and owner[a - 1] == owner[r]:
            a -= 1
        while b + 1 < len(owner) and owner[b + 1] == owner[r]:
            b += 1
        axes = [(x == u, y == v) for x, y, u, v in edges[a:b + 1]]
        if len(axes) != 4 or set(axes) != {(True, False), (False, True)} or axes[::2] != [axes[0]] * 2:
            continue
        if axes[1::2] != [axes[1]] * 2 or axes[0] == axes[1]:
            continue
        sides = {s - a for s in matched if a <= s <= b}
        flags = {1: 1, 2: 2 | (8 if sides in ({0, 2}, {1, 3}) else 4), 3: 16, 4: 32}
        if modes & flags[len(sides)]:
            excluded.update(range(a, b + 1))
    return np.array([r not in excluded for r in matched], bool)


def _edges(box):
    return [(*p, *q) for p, q in zip(box, box[1:] + box[:1])]


def _columns(edges, dtype):
    return tuple(np.asarray(edges, dtype).reshape(-1, 4).T)


@pytest.mark.parametrize("which", [[], [0], [0, 1, 1], [0, 2], [0, 1, 2], [0, 1, 2, 3, 3]])
@pytest.mark.parametrize("whole", [False, True])
def test_rectangle_modes_frame_keys_and_duplicate_markers(which, whole):
    side = _edges(_box(-(1 << 31), 1))
    wide = _columns(side * 3, np.int32)
    first = _columns([side[j] for j in which], np.dtype(">i8"))
    owner, layer = [5] * 4 + [7] * 4 + [8] * 4, [0] * 8 + [1] * 4
    edge_frames, marker_frames = [9] * 4 + [1] * 8, [9] * len(which)
    rows = list(which) if whole else None
    for mode in (0, 1, 2, 4, 8, 16, 32, 63):
        want = _rect_keep(first, wide, owner, layer, mode, rows, edge_frames, marker_frames)
        args = tuple(kernel.facade_column(v, _native=True) for v in first) if whole else first
        got = kernel.rect_filter_keep(args, wide, owner, layer, mode, rows, edge_frames, marker_frames)
        np.testing.assert_array_equal(got, want, strict=True)


def test_scanner_distinguishes_frames_unmatched_rows_and_reused_edge_coordinates():
    edges = _edges(_box(0, 0))
    # The same first edge also occurs on a nonrectangular polygon and on another layer.
    wide = _columns(edges + [edges[0]] * 2, np.int32)
    first = _columns([edges[0]] * 4, np.int64)
    owner, layer = [5, 5, 5, 5, 7, 8], [0, 0, 0, 0, 0, 1]
    frames, keys = [8, 8, 8, 8, 2, 8], [8, 2, 0, 8]
    for rows in (None, [0, 4, -1, 5]):
        want = _rect_keep(first, wide, owner, layer, 1, rows, frames, keys)
        handle = kernel.rect_filter_keep(first, wide, owner, layer, 1, rows, frames, keys, _native=True)
        np.testing.assert_array_equal(handle.export(), want, strict=True)


def _refusal(error, message, func, *args):
    with pytest.raises(error) as exc:
        func(*args)
    assert type(exc.value) is error and str(exc.value) == message


def test_hierarchy_and_winding_refusals_are_ordered():
    rows = _rows([_box(0, 0)], [])
    _refusal(ValueError, "hier placements: s_x has 1 values, s_parent 0", kernel.HierMerge,
             _hier() | {"s_x": [1]}, rows, 0)
    _refusal(ValueError, "hier rows: one cell per row", kernel.HierMerge, _hier(), rows | {"x": [0.5]}, 0)
    _refusal(TypeError, "hier rows: x and y must be both int32 or both int64", kernel.HierMerge,
             _hier(), rows | {"cell": [0], "y": rows["y"].astype(np.int64)}, 0)
    empty = kernel.HierMerge(_hier(), _rows([], []), 0, threads=1)
    _refusal(ValueError, "flat_view: unknown mode 'noise'", empty.flat_view, "noise")
    _refusal(ValueError, "ring stream: a ring size is negative", kernel.strange_polygon_check, [2], [3], [-1], [])
    _refusal(ValueError, "strange_polygon_check: one variant per source polygon",
             kernel.strange_polygon_check, [2], [3], [1], [[1]])


def test_rectangle_argument_precedence_and_external_conversions():
    rect = _columns(_edges(_box(0, 0)), np.int64)
    _refusal(ValueError, "rectangle filter: owner and layer columns required", kernel.rect_filter_keep,
             [], [], None, None, 1)
    _refusal(ValueError, "rectangle filter: four equal length columns required", kernel.rect_filter_keep,
             rect[:3], rect, [], [], 1)
    _refusal(ValueError, "rectangle filter: metadata length mismatch", kernel.rect_filter_keep, rect, rect, [], [], 1)
    ro = rect[1].copy()
    ro.flags.writeable = False
    _refusal(ValueError, "buffer source array is read-only", kernel.rect_filter_keep, (ro,) + rect[1:], rect, [], [], 1)

    class Last:
        def __array__(self, dtype=None, copy=None):
            raise LookupError("last coordinate conversion")

    _refusal(LookupError, "last coordinate conversion", kernel.rect_filter_keep,
             (rect[0], [], [], Last()), rect, [], [], 1)
