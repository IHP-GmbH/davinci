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
"""Differential tests for the CPU graph, hierarchy and ring column commands."""

from collections import Counter, deque
from itertools import accumulate
from weakref import ref

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
I32 = np.iinfo(np.int32)
I64 = np.iinfo(np.int64)


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device
    try:
        settings.device = "cpu"
        yield
    finally:
        settings.device = before


def _column(values):
    return np.asarray(values, dtype=np.int64)


def _check(got, want):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for actual, expected in zip(got, want):
            _check(actual, expected)
    elif isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want)
        for key in want:
            _check(got[key], want[key])
    elif isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray) and got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    elif want is None:
        assert got is None
    else:
        assert type(got) is type(want) and got == want


def _check_retained(got, exported):
    if isinstance(exported, tuple):
        assert isinstance(got, tuple) and len(got) == len(exported)
        for handle, array in zip(got, exported):
            _check_retained(handle, array)
    elif isinstance(exported, dict):
        assert list(got) == list(exported)
        for key in got:
            if key == "indices":
                _check_retained(got[key], _column(exported[key]))
            else:
                _check_retained(got[key], exported[key])
    elif isinstance(exported, np.ndarray):
        assert isinstance(got, _kernel._PinnedColumn)
        _check(got.export(), exported)
    else:
        _check(got, exported)


def _run(name, *args):
    call = getattr(_kernel, "port_p5_" + name)
    exported = call(*args)
    _check_retained(call(*args, _retain=True), exported)
    return exported


def _starts(sizes):
    return _column(list(accumulate(map(int, sizes), initial=0)))


def _components(a, b, nodes, offset=0, active=False, dense=True):
    adjacent = [set() for _ in range(nodes)]
    for left, right in zip(a, b):
        right = int(right) + offset
        adjacent[left].add(right)
        adjacent[right].add(left)
    labels = np.full(nodes, -1, np.int64)
    count = 0
    for start, neighbors in enumerate(adjacent):
        if labels[start] != -1 or (active and not neighbors):
            continue
        queue = [start]
        while queue:
            node = queue.pop()
            if labels[node] == -1:
                labels[node] = count if dense else start
                queue.extend(adjacent[node])
        count += 1
    return labels, count


@pytest.mark.parametrize("offset,active,dense", [(0, False, True), (1, False, False),
                                                 (-1, True, True), (0, True, False)])
@pytest.mark.parametrize("size", [0, 1, 7])
def test_components(size, offset, active, dense):
    left = np.array([0, 2, 0, 4, 4, 6, 2], ">i4")[:size]
    targets = np.array([0, 6, 0, 4, 4, 4, 6], np.int64)[:size]
    right = (targets[::-1].copy() - offset)[::-1]
    nodes = size
    got = _run("components", left, right, nodes, offset, active, dense, 1)
    _check(got, _components(left, right, nodes, offset, active, dense))


def test_components_second_endpoint_can_mutate_unaligned_first_endpoint():
    raw = bytearray(17)
    left = np.ndarray((2,), dtype=np.int64, buffer=raw, offset=1)
    assert left.flags.c_contiguous and not left.flags.aligned
    targets = np.array([0, 1], dtype=np.int32)

    class UpdateFirst:
        def __array__(self, dtype=None, copy=None):
            left[1] = 1
            return targets

    for retained in (False, True):
        left[:] = 0
        labels, groups = _kernel.port_p5_components(left, UpdateFirst(), 2, threads=1, _retain=retained)
        _check((labels.export() if retained else labels, groups), _components([0, 1], targets, 2))


@pytest.mark.parametrize("source_dtype", [np.int16, ">i4", np.int64])
def test_converted_endpoint_releases_temporary_source_before_second_admission(source_dtype):
    first_sources = []

    class First:
        def __array__(self, dtype=None, copy=None):
            values = np.array([0, 7, 1, 7, 0], source_dtype)[::2]
            first_sources.append(ref(values))
            return values

    class Second:
        def __array__(self, dtype=None, copy=None):
            assert first_sources[-1]() is None
            return np.array([0, 1, 2], np.int64)

    left = np.ascontiguousarray(np.asarray(First()), dtype=np.int64)
    right = np.ascontiguousarray(np.asarray(Second()), dtype=np.int64)
    _check(_run("components", First(), Second(), 3, 0, False, True, 1), _components(left, right, 3))


def _pairs_ptr(rows, nodes):
    return np.searchsorted(rows, np.arange(nodes + 1)).astype(np.int64)


def _groups(labels, groups):
    blocks = [np.flatnonzero(labels == group) for group in range(groups)]
    return _starts(map(len, blocks)), _column([row for block in blocks for row in block])


def _segment(ptr, values, maximum, fill):
    reduce = max if maximum else min
    return _column([reduce([fill, *values[lo:hi]]) for lo, hi in zip(ptr, ptr[1:])])


@pytest.mark.parametrize("labels,groups", [([], 0), ([0], 1), ([3, 1, 1, 4, 3, 3], 6)])
def test_offsets_members_and_segment_reductions(labels, groups):
    label = np.array(labels, ">u4")
    ptr, members = _groups(label, groups)
    _check(_run("group_csr", label, groups), (ptr, members))
    ordered = np.sort(label)
    second = np.broadcast_to(np.uint8(0), ordered.shape)
    _check(_run("pairs_ptr", ordered, second, groups), _pairs_ptr(ordered, groups))
    values = np.array([I32.min, -4, 5, I32.max, -7, 9], dtype=np.int32)[:len(label)][::-1]
    for maximum, fill in ((False, I64.max), (True, I64.min), (True, I32.max), (False, -3)):
        got = _run("segment", ptr, values, maximum, fill)
        _check(got, _segment(ptr, values, maximum, fill))


def _ancestors(node, parents):
    path = [node]
    while parents[node] != node:
        node = parents[node]
        path.append(node)
    return path


def _common(nodes, parents):
    if not len(nodes):
        return 0
    path = _ancestors(nodes[0], parents)
    shared = set(path).intersection(*(_ancestors(n, parents) for n in nodes[1:]))
    return next(n for n in path if n in shared)


def _dominators(parent, child, level, root):
    idom = np.full(len(level), root, np.int64)
    depth = np.zeros(len(level), np.int64)
    for n in sorted(range(len(level)), key=level.__getitem__):
        incoming = [p for p, c in zip(parent, child) if c == n]
        if level[n] > 0 and incoming:
            idom[n] = _common(incoming, idom)
            depth[n] = depth[idom[n]] + 1
    return idom, depth


def _group_dominators(ptr, cells, parents):
    return _column([_common(cells[lo:hi], parents) for lo, hi in zip(ptr, ptr[1:])])


def _combine(groups, gids, cells, parents):
    if not len(gids) and len(parents):
        return np.full(groups, parents[0], np.int64)
    return _column([_common(cells[gids == g], parents) for g in range(groups)])


@pytest.mark.parametrize("parent,child,level,root,pairs,ptr,ids,groups", [
    ([], [], [], 17, ([], []), [0], [], 0),
    ([], [], [0], 0, ([0], [0]), [0, 0, 1], [1], 2),
    ([], [], [-1, 0, -1], 1, ([], []), [0, 0], [], 4),
    ([2, 2, 3, 4, 5, 4, 4], [3, 4, 5, 5, 6, 7, 7], [-1, -1, 0, 1, 1, 2, 3, 2], 2,
     ([7, 5, 6, 0, 1, 3], [4, 3, 5, 1, 2, 4]), [0, 2, 2, 3, 6], [3, 3, 1, 3, 0, 1], 5),
])
def test_dominator_tree_queries_and_reductions(parent, child, level, root, pairs, ptr, ids, groups):
    idom, depth = _dominators(parent, child, level, root)
    _check(_run("dominators", np.array(parent, np.uint8), child, level, root), (idom, depth))
    left, right = map(_column, pairs)
    _check(_run("lca", left, right, idom, depth), _column([_common(p, idom) for p in zip(left, right)]))
    _check(_run("group_dominators", ptr, left, idom, depth), _group_dominators(ptr, left, idom))
    gids = np.array(ids, np.int32)
    _check(_run("combine_dominators", gids, left, groups, idom, depth), _combine(groups, gids, left, idom))


def _interaction(left, right, nodes, level, cells, top, cell_level, idom):
    labels, groups = _components(left, right, nodes)
    ptr, members = _groups(labels, groups)
    blocks = [members[lo:hi] for lo, hi in zip(ptr, ptr[1:])]
    frames = heights = None
    if level is not None:
        heights = _column([min(level[block]) for block in blocks])
    if cells is not None and top is not None:
        frames = []
        for block in blocks:
            seen = cells[block]
            if idom is None:
                frames.append(seen[0] if len(set(seen)) == 1 else top)
            else:
                frames.append(_common(seen, idom))
        frames = _column(frames)
        if cell_level is not None:
            heights = _column(cell_level[frames])
    return dict(indptr=_pairs_ptr(left, nodes), indices=right, group_ptr=ptr,
                members=members, group_of=labels, top_cell=frames, top_level=heights)


@pytest.mark.parametrize("n", [0, 1, 6])
@pytest.mark.parametrize("mode", ["bare", "level", "no_top", "cell", "tree", "cell_level"])
def test_interaction_partition_and_optional_frames(n, mode):
    edges = [(0, 0), (0, 3), (0, 3), (1, 2), (3, 4)]
    left = np.array([a for a, b in edges if b < n and a < n], np.int32)
    right = np.array([b for a, b in edges if b < n and a < n], np.uint8)
    level = None if mode == "bare" else np.array([8, 3, 4, 7, 1, -8], ">i8")[:n]
    cells = np.array([3, 2, 2, 1, 3, 4], np.int16)[:n] if mode not in ("bare", "level") else None
    top = 0 if mode in ("cell", "tree", "cell_level") else None
    cell_level = np.array([30, 32, 34, 37, 31]) if mode == "cell_level" else None
    idom, depth = ([0, 0, 0, 1, 1], [0, 1, 1, 2, 2]) if mode in ("tree", "cell_level") else (None, None)
    got = _run("interaction_groups", left, right, n, level, cells, top, cell_level, idom, depth, 1)
    assert got["indices"] is right
    _check(got, _interaction(left, right, n, level, cells, top, cell_level, idom))


def test_retained_interaction_indices_own_their_wide_snapshot():
    left = np.array([0, 0, 1], dtype=np.int32)
    right = np.array([2, 1, 0], dtype=np.uint8)
    before = right.astype(np.int64)
    column = _kernel.port_p5_interaction_groups(left, right, 3, _retain=True)["indices"]
    assert isinstance(column, _kernel._PinnedColumn)
    right[0] = 1
    exported = column.export()
    _check(exported, before)
    assert exported.flags.writeable and not np.shares_memory(right, exported)
    exported[1] = -5
    assert right[1] == 1 and column.export()[1] == -5


def _sparse(row, col, nodes):
    counts = Counter(zip(row, col))
    entries = sorted(counts)
    lengths = Counter(r for r, c in entries)
    return (_starts(lengths[i] for i in range(nodes)),
            _column([c for r, c in entries]), _column([counts[e] for e in entries]))


def _depth(child, parent, nodes, roots):
    out = np.full(nodes, -1, np.int64)
    queue = deque((r, 0) for r in roots)
    while queue:
        node, level = queue.popleft()
        if out[node] < 0:
            out[node] = level
            queue.extend((c, level + 1) for p, c in zip(parent, child) if p == node)
    return out


@pytest.mark.parametrize("row,col,n,roots", [
    ([], [], 0, []), ([0], [0], 1, [0]),
    ([2, 0, 1, 2, 4, 2, 4], [2, 2, 2, 4, 2, 4, 1], 7, [0, 6, 6])])
def test_sparse_multiplicity_and_depth(row, col, n, roots):
    a, b = np.array(row, np.int32)[::-1], np.array(col, np.uint64)[::-1]
    _check(_run("sparse_graph", a, b, n), _sparse(a, b, n))
    _check(_run("graph_depth", b, a, n, roots), _depth(b, a, n, roots))


def _take_rings(x, y, sizes, ids):
    offsets = _starts(sizes)
    vertices = [v for r in ids for v in range(offsets[r], offsets[r + 1])]
    return _column(x[vertices]), _column(y[vertices]), _column([sizes[r] for r in ids])


def _areas(x, y, sizes):
    offsets = _starts(sizes)
    areas = []
    for lo, hi in zip(offsets, offsets[1:]):
        points = list(zip(map(int, x[lo:hi]), map(int, y[lo:hi])))
        twice = sum(a * d - b * c for (a, b), (c, d) in zip(points, points[1:] + points[:1]))
        areas.append(abs(twice) // 2)
    return _column(areas)


@pytest.mark.parametrize("polygons,ids", [
    ([], []), ([[(I32.max, I32.min)]], [0]),
    ([[(0, 0), (0, 9), (9, 9), (9, 0), (0, 0), (2, 2), (6, 2), (6, 6), (2, 6), (2, 2)], [],
      [(I32.min, I32.min), (I32.min, I32.max), (I32.min + 1, I32.max)]], [2, 1, 0, 2])])
def test_rings_holes_and_duplicate_selection(polygons, ids):
    x = np.array([x for ring in polygons for x, y in ring], np.int32)
    y = np.array([y for ring in polygons for x, y in ring], ">i8")
    sizes = np.array(list(map(len, polygons)), np.uint32)
    _check(_run("ring_starts", sizes), _starts(sizes))
    _check(_run("take_rings", x, y, sizes, ids, 1), _take_rings(x, y, sizes, ids))
    _check(_run("ring_areas", x, y, sizes, 1), _areas(x, y, sizes))


def _rows(labels, source, n, force):
    groups = [[v for v, j in zip(labels, source) if j == i] for i in range(n)]
    return (_column([g[-1] if g else 0 for g in groups]),
            np.array([force or len(set(g)) > 1 for g in groups], dtype=bool))


def _order(before, after, n):
    first = list(dict.fromkeys([*before, *after, *range(n)]))
    return _column([first.index(g) for g in range(n)])


@pytest.mark.parametrize("n,source,labels,new", [
    (0, [], [], []), (1, [0], [I32.min], []),
    (6, [4, 2, 4, 3, 2], [I32.max, 1, I32.min, 3, 1], [5, 2, 5])])
def test_rows_and_first_ring_order(n, source, labels, new):
    labels = np.array(labels, np.int32)
    for force in (False, True):
        _check(_run("rows_and_forks", labels, source, n, force), _rows(labels, source, n, force))
    _check(_run("first_ring_order", source, new, n), _order(source, new, n))


COUNT = "graph: negative count"
INDEX = "graph: index outside the node range"
LENGTH = "graph: first column length against second differs"
OFFSETS = "graph: invalid CSR offsets"
TREE = "graph: invalid dominator tree"
SHAPE = "ring stream: graph column must be 1-D, not 2-D"
COORD = "rings: coordinate beyond geometry range"
SIZE = "rings: invalid vertex count"
TILE = "rings: sizes do not tile vertices"


@pytest.mark.parametrize("operation,args,kind,message", [
    ("components", ([[0]], [True], -1), ValueError, "components: negative node count"),
    ("components", ([[0]], [True], 1), ValueError, "ring stream: a must be 1-D, not 2-D"),
    ("components", ([True], [[1]], 1), TypeError, "ring stream: a must hold integers, not bool"),
    ("components", ([1, 2], [0.5], 1), TypeError, "ring stream: b must hold integers, not float64"),
    ("components", (np.arange(6, dtype=">i4")[::2], np.zeros(6, bool)[::-2], 1), TypeError,
     "ring stream: b must hold integers, not bool"),
    ("components", ([2], [], 1, 0, False, True, -1), ValueError, "components: endpoint column lengths differ"),
    ("components", ([-1], [1], 1, 0, False, True, -1), ValueError, "components: negative thread count"),
    ("components", ([0], [I64.max], 1, 2), ValueError, "components: endpoint out of range"),
    ("pairs_ptr", ([[1]], [0.1], -1), ValueError, SHAPE),
    ("pairs_ptr", ([1, 0], [2], -1), ValueError, COUNT),
    ("pairs_ptr", ([1, 0], [2], 1), ValueError, LENGTH),
    ("pairs_ptr", ([1, 0], [2, 0], 1), ValueError, "pairs_to_csr: pid_1 must be ascending"),
    ("group_csr", ([2], -1), ValueError, COUNT),
    ("group_csr", ([-1], 1), ValueError, INDEX),
    ("segment", ([1, 0], [], False), ValueError, OFFSETS),
    ("segment", ([1], [0.5]), TypeError, "ring stream: graph column must hold integers, not float64"),
    ("dominators", ([0], [], [-1], 2), ValueError, LENGTH),
    ("dominators", ([0, 3], [1, 1], [0, 0], 0), ValueError, "dominator tree: levels must be topological"),
    ("lca", ([5], [], [-1], [-2]), ValueError, LENGTH),
    ("lca", ([5], [1], [0, 0], [3, 1]), ValueError, TREE),
    ("lca", ([0], [1], [0, 1], [0, 0]), RuntimeError, "dominator LCA: the two walks never met"),
    ("group_dominators", ([4], [5], [-1], [0]), ValueError, OFFSETS),
    ("group_dominators", ([0, 1], [1], [0], [-1]), ValueError, TREE),
    ("combine_dominators", ([0], [], -1, [-1], [0]), ValueError, COUNT),
    ("combine_dominators", ([0], [], 0, [-1], [0]), ValueError, LENGTH),
    ("interaction_groups", ([1, 0], [0, 0], 2, [], [], 0), ValueError, "pairs_to_csr: pid_1 must be ascending"),
    ("interaction_groups", ([0], [1], 2, [], [], 0), ValueError, "group: level count differs"),
    ("interaction_groups", ([0], [1], 2, None, [], 0, []), ValueError, "group: cell count differs"),
    ("sparse_graph", ([-1], [], -1), ValueError, COUNT),
    ("sparse_graph", ([-1], [], 2), ValueError, LENGTH),
    ("graph_depth", ([I32.max], [], 2, [2]), ValueError, LENGTH),
    ("graph_depth", ([0], [1], 2, [2]), ValueError, INDEX),
    ("ring_starts", ([I64.max, 1],), ValueError, SIZE),
    ("take_rings", ([0], [], [-1], [2]), ValueError, SIZE),
    ("take_rings", ([0], [], [2], [2]), ValueError, LENGTH),
    ("take_rings", ([0], [1], [2], [2]), ValueError, TILE),
    ("ring_areas", ([0], [], [-1]), ValueError, LENGTH),
    ("ring_areas", ([2**60 + 1], [0], [2]), ValueError, TILE),
    ("ring_areas", ([2**60 + 1], [0], [1]), OverflowError, COORD),
    ("ring_areas", ([0, 2**60, 0], [0, 0, 2**60], [3]), OverflowError, "rings: area exceeds int64"),
    ("rows_and_forks", ([1], [], -1), ValueError, COUNT),
    ("rows_and_forks", ([1], [], 0), ValueError, LENGTH),
    ("rows_and_forks", ([1], [-1], 0), ValueError, INDEX),
    ("first_ring_order", ([-1], [2], -1), ValueError, COUNT),
    ("first_ring_order", ([0], [2], 1), ValueError, INDEX),
])
def test_exact_refusals_and_first_error(operation, args, kind, message):
    call = getattr(_kernel, "port_p5_" + operation)
    for retained in (False, True):
        with pytest.raises(kind) as caught:
            call(*args, _retain=retained)
        assert type(caught.value) is kind and str(caught.value) == message


def test_handle_chain_from_read_layer_to_ring_area(tmp_path):
    ring = gds.boundary(1, 0, [(0, 0), (7, 0), (7, 3), (0, 3)])
    path = tmp_path / "rings.gds"
    path.write_bytes(gds.library(gds.structure("TOP", ring + ring)))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1)
    x, y, sizes = (layout._column_token(1, 0, key) for key in ("x", "y", "sizes"))
    picked = _kernel.port_p5_take_rings(x, y, sizes, [1, 0, 1], 1, _retain=True)
    expected = _take_rings(layer.x, layer.y, layer.sizes, [1, 0, 1])
    assert layout._forget(1, 0, "polygon")
    areas = _kernel.port_p5_ring_areas(*picked, threads=1, _retain=True)
    del picked
    _check(areas.export(), _areas(*expected))
    with pytest.raises(RuntimeError) as caught:
        _kernel.port_p5_take_rings(x, [[0]], [-1], [5])
    assert type(caught.value) is RuntimeError
    assert str(caught.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                 "that is now released. Read it again to get a live layer.")


def test_components_take_kernel_owned_columns_before_any_export():
    labels = _kernel.port_p5_first_ring_order([1, 0, 2], [], 3, _retain=True)
    isolated, n = _kernel.port_p5_components([], [], 3, _retain=True)
    got = _kernel.port_p5_components(labels, isolated, n, _retain=True)
    _check((got[0].export(), got[1]), _components([1, 0, 2], [0, 1, 2], 3))
