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
"""Row ownership, retained cutters, and directed edge placement on the CPU."""

from bisect import bisect_left

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel
from davinci.settings import settings
from _deliberate import set_header


pytestmark = pytest.mark.host
KEY = 1 << 16


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def _export(value):
    return value.export() if isinstance(value, _kernel._PinnedColumn) else np.asarray(value)


def _same(got, want):
    actual = _export(got)
    assert actual.dtype == want.dtype
    np.testing.assert_array_equal(actual, want)


def _error(kind, message, fn, *args):
    with pytest.raises(kind) as error:
        fn(*args)
    assert type(error.value) is kind
    assert str(error.value) == message


def _box(x):
    return [(x, 0), (x, 8), (x + 4, 8), (x + 4, 0)]


def _columns(rings, dtype=np.int32):
    points = np.asarray([xy for ring in rings for xy in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.array(list(map(len, rings)), dtype=np.int64)


def _raw(rings):
    return _kernel.Region.from_rings(KEY, *_columns(rings), merge=False)


def _layout(path, reflected=False):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, _box(0)))
    top = gds.structure("TOP", gds.sref("LEAF", 19, -7, reflect=reflected))
    path.write_bytes(gds.library(leaf + top))
    core = _core.Layout(str(path))
    layer = core.read_layer(1)
    return core, int(layer.polygon_array.cell_trans_id[0])


def _placed(rows, reflected):
    points = np.asarray(rows, dtype=np.int64).reshape(-1, 2, 2).copy()
    if reflected:
        points = points[:, ::-1].copy()
        points[:, :, 1] *= -1
    return (points + np.array([19, -7], np.int64)).reshape(-1, 4), np.arange(len(points), dtype=np.int64)


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("rows", [[], [(1, 3, 5, 8)], [(5, 9, 1, 6), (1, 6, 5, 9), (5, 9, 1, 6)]])
def test_directed_placement(tmp_path, reflected, rows):
    core, variant = _layout(tmp_path / "placed.gds", reflected)
    table = np.array(rows, dtype=np.int32).reshape(-1, 4)
    owners = np.full(len(rows), variant, dtype=np.uint32)
    expected, ids = _placed(table, reflected)
    actual, source = _kernel.port_p2_project_edges(core, table, owners)
    _same(actual, expected)
    _same(source, ids)
    edges, pin = _kernel.port_p2_project_edges(core, table, owners, key=KEY)
    assert isinstance(pin, _kernel._PinnedColumn)
    _same(edges.rows(), expected.astype(np.int32))
    _same(pin, ids)


@pytest.mark.parametrize("table,owners,message", [
    ([[1, 2, 3]], [-5], "one variant per four-column edge row is required"),
    ([[1, 2, 3, 4]], [[8]], "Buffer has wrong number of dimensions (expected 1, got 2)"),
    ([[1, 2, 3, 4]], [1], "edge variant outside its registry"),
])
def test_edge_error_order(table, owners, message):
    _error(ValueError, message, _kernel._p2_expand_edges, None, table, owners, {"cell_of": [0]})


def test_variant_count_follows_existing_array_view():
    owners = _kernel.port_p2_constant(1, 0, owned=True)
    set_header(owners.export(), dtype=np.int32)
    _error(ValueError, "one variant per four-column edge row is required",
           _kernel._p2_expand_edges, None, [[1, 2, 3, 4]], owners, {"cell_of": [0]})


def _pack(x, y, starts, sizes):
    if len(x) != len(y) or len(starts) != len(sizes):
        raise ValueError("ring column length mismatch")
    rows = []
    for start, size in zip(starts, sizes):
        if min(start, size) < 0 or start + size > len(x):
            raise ValueError("ring window outside its vertices")
        rows.extend(range(start, start + size))
    return x[rows], y[rows], sizes


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("starts,sizes", [([], []), ([3], [0]), ([2], [1]), ([1, 0, 1], [2, 1, 2])])
def test_windows(dtype, starts, sizes):
    xx = np.array([2**31 - 1, -2**31, 53], dtype)[::-1]
    yy = xx[::-1]
    counts = np.array(sizes, np.int64)
    expected = _pack(xx, yy, starts, counts)
    got = _kernel.port_p2_window_rings(xx, yy, starts, counts)
    assert got[2] is counts
    for actual, want in zip(got, expected):
        _same(actual, want.astype(np.int64))
    held = _kernel.port_p2_window_rings(xx, yy, starts, counts, owned=True)
    for actual, want in zip(held, expected):
        assert isinstance(actual, _kernel._PinnedColumn)
        _same(actual, want)


def test_narrow_window_admission_precedes_index_converter():
    coords = np.array([7], dtype=np.int32)

    class Sizes:
        def __array__(self, dtype=None, copy=None):
            coords[0] = 19
            return np.ones(1, dtype=np.int64)

    x, y, _ = _kernel.port_p2_window_rings(coords, coords, [0], Sizes(), owned=True)
    _same(x, np.array([7], dtype=np.int32))
    _same(y, np.array([7], dtype=np.int32))


@pytest.mark.parametrize("x,y,starts,sizes", [([7], [], [-1], [9]), ([3], [4], [2], [1]), ([], [], [0, -1], [1])])
def test_window_refusals(x, y, starts, sizes):
    xx, yy = np.asarray(x, dtype=np.int32), np.asarray(y, dtype=np.int32)
    with pytest.raises(ValueError) as error:
        _pack(xx, yy, starts, sizes)
    for owned in (False, True):
        with pytest.raises(ValueError) as actual:
            _kernel.port_p2_window_rings(xx, yy, starts, sizes, owned=owned)
        assert type(actual.value) is ValueError and str(actual.value) == str(error.value)


@pytest.mark.parametrize("keys", [[], [0], [0, 4, 4, 9], [10, 4, 5, 0]])
@pytest.mark.parametrize("negate", [False, True])
def test_membership_and_generated_rows(keys, negate):
    values = np.array([4, 10, -2**31, 4, 2**31 - 1, 5, 9], np.int64)
    positions = [(i, bisect_left(keys, val)) for i, val in enumerate(values)]
    answer = [i for i, pos in positions if (pos < len(keys) and keys[pos] == values[i]) != negate]
    for owned in (False, True):
        _same(_kernel.port_p2_membership_positions(values, keys, negate, owned=owned), np.array(answer, "i8"))
        for n in (0, 1, len(values)):
            _same(_kernel.port_p2_positions(n, owned=owned), np.arange(n, dtype=np.int64))
            _same(_kernel.port_p2_constant(n, 2**55, owned=owned), np.full(n, 2**55, dtype=np.int64))
    _error(ValueError, "row count must be non-negative", _kernel.port_p2_positions, -1)
    _error(ValueError, "column size cannot be negative", _kernel.port_p2_constant, -1, 4)


def _selected(source, subset):
    cursor = 0
    indices = []
    for row in subset:
        while cursor < len(source) and source[cursor] != row:
            cursor += 1
        if cursor == len(source):
            raise ValueError("selection is not an ordered subset")
        indices.append(cursor)
        cursor += 1
    return np.asarray(indices, dtype=np.int64)


@pytest.mark.parametrize("source,subset", [([], []), ([2], [2]), ([0, 0, 8, 0], [0, 8, 0]), ([2], [8])])
def test_ordered_subset(source, subset):
    left, picked = _raw([_box(x) for x in source]), _raw([_box(x) for x in subset])
    try:
        expected = _selected(source, subset)
    except ValueError as error:
        _error(ValueError, str(error), _kernel.port_p2_selected_rows, left, picked)
        return
    for owned in (False, True):
        _same(_kernel.port_p2_selected_rows(left, picked, owned=owned), expected)


@pytest.mark.parametrize("source,targets", [([], []), ([0], [0]), ([0, 2, 20, 20], [1, 20]), ([0], [10])])
def test_first_contributor(source, targets):
    mine, merged = _raw([_box(x) for x in source]), _raw([_box(x) for x in targets])
    groups = [[i for i, x in enumerate(source) if x <= t + 4 and t <= x + 4] for t in targets]
    saved = _kernel.port_p2_contributors(mine, merged)
    for held in (None, saved):
        if not all(groups):
            _error(ValueError, "merged polygon has no contributing source", _kernel.port_p2_merge_members, mine, merged, held)
        else:
            answer = np.array([ids[0] for ids in groups], dtype=np.int64)
            _same(_kernel.port_p2_merge_members(mine, merged, held, owned=True), answer)
    bad = _kernel.port_p2_contributors(mine, merged, True)
    _error(ValueError, "contributor groups of another kind", _kernel.port_p2_merge_members, mine, merged, bad)


def test_retained_cutters_and_hole():
    # A keyhole stream, clockwise outside and counterclockwise around its void.
    ring = [(0, 0), (0, 12), (12, 12), (12, 0), (0, 0), (3, 3), (9, 3), (9, 9), (3, 9), (3, 3)]
    x, y, sizes = _columns([ring])
    pins = _kernel.port_p2_window_rings(x, y, [0], sizes, owned=True)
    material = _kernel.Region.from_rings(KEY, *pins, merge=True)
    cutters = _kernel.port_p2_clip_cutters(pins, material)
    del pins
    for a, b in [(-2, 14), (14, -2)]:
        edges = _kernel.Edges.from_rows(KEY, np.array([[a, 6, b, 6]], dtype=np.int32))
        prepared = _kernel.port_p2_clip_prepare_held(edges, cutters, "inside_part")
        ordered = sorted((0, 3, 9, 12), reverse=a > b)
        expected = [(ordered[i], 6, ordered[i + 1], 6) for i in (0, 2)]
        _same(prepared.run(material).rows(), np.array(expected, dtype=np.int32))
    assert _kernel.port_p2_clip_cutters((x.astype("i8") + 2**35, y.astype("i8"), sizes), material) is None
    _error(ValueError, "isolated frames: x and y must share one length and width",
           _kernel.port_p2_clip_cutters, (x, y.astype("i8"), [-1]), material)


def test_empty_sizes_leave_vertices_unused_in_clip():
    coords = np.array([1], np.int32)
    material = _raw([])
    edges = _kernel.Edges.from_rows(KEY, np.array([[0, 0, 8, 0]], np.int64))
    expected = np.array([[0, 0, 8, 0]], np.int32)
    for stream in [(coords, coords, []), (coords, coords, _kernel.port_p2_positions(0, owned=True))]:
        cutters = _kernel.port_p2_clip_cutters(stream, material)
        assert cutters is not None
        prepared = _kernel.port_p2_clip_prepare(edges, stream, "outside_part", material)
        _same(prepared.run(material).rows(), expected)
        _same(_kernel.port_p2_clip_rows(edges, stream, "outside_part", material).rows(), expected)


def test_projection_budget_before_edge_adoption(tmp_path, monkeypatch):
    from davinci import placement

    core, variant = _layout(tmp_path / "limited.gds")
    table = np.array([[2**31 - 1, 0, 5, 1]], np.int64)
    owners = np.array([variant], np.uint32)
    plan = placement.host_plan(core)
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 0)
    _error(MemoryError, "flatten: the flat projection takes 48 bytes, over the budget of 0",
           _kernel._p2_expand_edges, core, table, owners, plan)
    empty, source = _kernel._p2_expand_edges(core, table[:0], owners[:0], plan)
    _same(empty, table[:0])
    _same(source, np.empty(0, np.int64))
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 48)
    rows, source = _kernel._p2_expand_edges(core, table, owners, plan)
    expected, ids = _placed(table, False)
    _same(rows, expected)
    _same(source, ids)
    with pytest.raises(OverflowError) as refused:
        _kernel.Edges.from_rows(KEY, expected)
    with pytest.raises(type(refused.value)) as actual:
        _kernel._p2_expand_edges(core, table, owners, plan, key=KEY)
    assert type(actual.value) is OverflowError and str(actual.value) == str(refused.value)
