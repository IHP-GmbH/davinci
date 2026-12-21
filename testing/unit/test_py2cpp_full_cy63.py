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
"""CPU differential tests for ring selection, graph columns and coordinate transforms."""

import math

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
I32 = np.iinfo(np.int32)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _same(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for column, ref in zip(actual, expected):
            _same(column, ref)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected


def _gather(x, y, sizes, rows):
    starts = np.r_[np.int64(0), np.cumsum(sizes, dtype=np.int64)]
    selected = [j for row in rows for j in range(starts[row], starts[row + 1])]
    counts = sizes[rows].astype(np.int64)
    return x[selected], y[selected], counts, np.r_[np.int64(0), counts.cumsum()]


def _boxes(x, y, sizes, variant, count):
    limit = np.iinfo(x.dtype)
    owner = np.repeat(variant, sizes.astype(np.int64))
    sides = []
    for column, reduce, sentinel in ((x, min, limit.max), (y, min, limit.max),
                                     (x, max, limit.min), (y, max, limit.min)):
        sides.append(np.array([reduce(column[owner == i], default=sentinel)
                               for i in range(count)], dtype=x.dtype))
    return (*sides, np.isin(np.arange(count), owner))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("sizes,variant,rows,count", [
    ([], [], [], 0),
    ([1], [0], [0], 1),
    ([10, 0, 2], [2, 0, 2], [2, 0, 1, 0], 4),
    ([10, 2], [1, 0], [], 3),
])
def test_selected_rings_and_local_boxes(dtype, sizes, variant, rows, count):
    # The first contour returns along its cut after circling a hole.
    x = np.array([0, 0, 20, 20, 0, 5, 15, 15, 5, 5, I32.min, I32.max], dtype)
    y = np.array([0, 20, 20, 0, 0, 5, 5, 15, 15, 5, I32.max, I32.min], dtype)
    x, y = x[:sum(sizes)], y[:sum(sizes)]
    sizes = np.array(sizes, np.uint32)
    variant, rows = np.array(variant, np.uint8), np.array(rows, np.int16)
    _same(_kernel.facade_gather_rings(x, y, sizes, rows), _gather(x, y, sizes, rows))
    _same(_kernel.facade_local_boxes(x, y, sizes, variant, count),
          _boxes(x, y, sizes, variant, count))


def test_gather_core_columns_survives_forget(tmp_path, monkeypatch):
    ring = [(0, 0), (0, 17), (13, 17), (13, 0)]
    path = tmp_path / "gather.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(2, 0, ring))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(2, 0)
    x, y, sizes = (layout._column_token(2, 0, key) for key in ("x", "y", "sizes"))
    rows = np.array([0, 0])
    expected = _gather(layer.x, layer.y, layer.sizes, rows)
    expected_points = _transform(*expected[:2], -90, 1, True, 19, -14)
    index = _kernel.facade_column(rows, _native=True)

    def unexpected_array(*args, **kwargs):
        raise AssertionError("native gather and transform must consume pinned columns directly")

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", unexpected_array)
        picked = _kernel.facade_gather_rings(x, y, sizes, index, _native=True)
        mapped = _kernel.facade_transform(*picked[:2], -90, 1, True, 19, -14, _native=True)
    assert all(isinstance(c, _kernel._PinnedColumn) for c in (*picked, *mapped))
    assert layout._forget(2, 0, "polygon")
    msg = ("layer 2/0 has been forgotten -- its arrays viewed engine memory "
           "that is now released. Read it again to get a live layer.")
    with pytest.raises(RuntimeError) as stale:
        _kernel.facade_gather_rings(x, y, sizes, object())
    assert type(stale.value) is RuntimeError and str(stale.value) == msg
    del layer, layout, x, y, sizes
    _same(tuple(c.export() for c in picked), expected)
    _same(tuple(c.export() for c in mapped), expected_points)


def _graph(children, parents, count, selected):
    kids = [set() for _ in range(count)]
    refs = [set() for _ in range(count)]
    for child, parent in zip(children, parents):
        refs[child].add(parent)
        kids[parent].add(child)
    tops = [i for i, above in enumerate(refs) if not above]
    remaining = set(range(count))
    while roots := {i for i in remaining if not (refs[i] & remaining)}:
        remaining -= roots
    stuck = sorted(remaining)
    heights = np.zeros(count, np.int64)
    remaining = set(range(count))
    while leaves := {i for i in remaining if not (kids[i] & remaining)}:
        for node in leaves:
            for parent in refs[node]:
                heights[parent] = max(heights[parent], heights[node] + 1)
        remaining -= leaves
    depths = np.full(count, -1, np.int64)
    seen = set(selected)
    frontier = seen.copy()
    level = 0
    while frontier:
        depths[list(frontier)] = level
        frontier = set().union(*(kids[i] for i in frontier)) - seen
        seen.update(frontier)
        level += 1
    return (np.array(tops, np.int64), np.array(stuck, np.int64), depths,
            depths.clip(0, 255).astype(np.uint8), depths >= 0, heights)


@pytest.mark.parametrize("count,children,parents,tops", [
    (0, [], [], []),
    (1, [], [], [0]),
    (7, [1, 1, 2, 3, 4], [0, 0, 1, 1, 3], [1, 1, 5]),
    (6, [1, 2, 1, 3, 4], [0, 1, 2, 2, 3], [0]),
    (260, range(1, 260), range(259), [0]),
])
def test_graph_metrics_and_tops(count, children, parents, tops):
    child, parent = np.array(children, np.uint16), np.array(parents, np.int32)
    expected = _graph(child, parent, count, tops)
    _same(_kernel.facade_graph_info(child, parent, count, tops), expected)
    _same(_kernel.facade_tops(child, count), expected[0])


def test_native_graph_and_pair_columns():
    cells = np.array([1, 0, 2], np.uint32)
    child, parent = np.array([2, 0], np.int16), np.array([0, 1], np.int64)
    inputs = [_kernel.facade_column(col, _native=True) for col in (cells, child, parent)]
    ends = _kernel.facade_graph_columns(*inputs, _native=True)
    tops = _kernel.facade_column(np.array([0.9]), _native=True)
    expected = _graph(cells[child], cells[parent], 3, [0])
    result = _kernel.facade_graph_info(*ends, 3, tops, _native=True)
    assert all(isinstance(c, _kernel._PinnedColumn) for c in (*ends, *result))
    _same(tuple(c.export() for c in result), expected)
    pair = np.array([9, -2], np.int32)
    handle = _kernel.facade_column(pair, _native=True)
    row_ids = _kernel.facade_column(child, _native=True)
    actual = _kernel.facade_split_pairs([handle] * 8, None, row_ids, 2, _native=True)
    _same(tuple(c.export() for c in actual), _split([pair] * 8, None, child, 2))


def test_open_and_lazy_cell_graph_keep_native_endpoints(tmp_path, monkeypatch):
    ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    boundary = gds.boundary(1, 0, ring)
    path = tmp_path / "multi.gds"
    path.write_bytes(gds.library(gds.structure("LEAF", boundary)
                                 + gds.structure("TOP", gds.sref("LEAF", 5, 6))
                                 + gds.structure("OTHER", boundary)))
    columns = _kernel.facade_graph_columns
    open_read = _kernel._open_layout_read
    admitted, consumed = [], []

    def endpoints(cell, child, parent, **kw):
        assert all(isinstance(col, _kernel._PinnedColumn) for col in (cell, child, parent))
        result = columns(cell, child, parent, **kw)
        assert all(isinstance(col, _kernel._PinnedColumn) for col in result)
        admitted.append(result)
        return result

    def hierarchy(core, path, top, child, parent):
        assert child is admitted[-1][0] and parent is admitted[-1][1]
        consumed.append((child, parent))
        return open_read(core, path, top, child, parent)

    with monkeypatch.context() as patch:
        patch.setattr(_kernel, "facade_graph_columns", endpoints)
        patch.setattr(_kernel, "_open_layout_read", hierarchy)
        layout = davinci.Layout(str(path), top_cell="TOP")
    assert len(admitted) == len(consumed) == 1
    ids = {layout.cells.name(i): i for i in range(layout.cell_count)}
    depth = np.zeros(layout.cell_count, np.uint8)
    depth[ids["LEAF"]] = 1
    _same(layout.hier_depth, depth)
    assert layout.hier_depth is layout.hier_depth
    override = depth[::-1]
    layout.hier_depth = override
    assert layout.hier_depth is override
    assert layout.read_layer(1, 0).size == 1

    def refuse_export(*args, **kwargs):
        raise AssertionError("lazy CSR must read native endpoints")

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", refuse_export)
        graph = layout.cell_graph
    expected = np.zeros((layout.cell_count, layout.cell_count), np.int64)
    expected[ids["LEAF"], ids["TOP"]] = 1
    _same(graph.toarray(), expected)


@pytest.mark.parametrize("size", [0, 1, 7])
def test_graph_mapping_scope_and_integer_queries(size):
    cells = np.array([2, 1, 0], np.uint32)[::-1]
    child = np.resize([2, 2, 0], size).astype(np.uint8)
    parent = np.resize([1, 0], size).astype(np.int16)
    expected = cells[child].astype(np.int64), cells[parent].astype(np.int64)
    _same(_kernel.facade_graph_columns(cells, child, parent), expected)
    reachable = np.array([True, True, False])
    selected = np.flatnonzero(reachable[cells[child]]).astype(np.int64)
    _same(_kernel.facade_scoped_rows(reachable, cells, child), selected)
    _same(_kernel.facade_checked_rows(selected.astype("u2"), size), selected)
    negative = np.broadcast_to(np.int32(I32.min), (size,))
    _same(_kernel.facade_max(negative), max(map(int, negative), default=-1))
    for rhs in (negative.astype("i8"), parent, parent[:1]):
        _same(_kernel.facade_equal(negative, rhs), np.array_equal(negative, rhs))


def _matrix(angle, mag, mirror, cells, count):
    ortho = (angle % 90 == 0) & (mag == 1)
    quarter = (angle // 90 % 4).astype(np.uint8)
    ident = np.full(count, -1, dtype=np.int64)
    for i in np.flatnonzero((angle == 0) & (mag == 1) & (mirror == 0)):
        ident[cells[i]] = i
    return ortho, quarter, mirror.astype(bool), np.flatnonzero(~ortho).astype(np.int64), ident


@pytest.mark.parametrize("size", [0, 1, 7])
def test_matrix_identity_last_variant_and_quarters(size):
    angle = np.array([0, -90, -0.25, 180, 360, 0, 0])[:size]
    mag = np.array([1, 1, 1, 2, 1, 1, 1], np.float64)[:size]
    mirror = np.array([0, 1, 0, 1, 0, 1, 0], np.uint8)[:size]
    cells = np.array([0, 1, 1, 2, 0, 1, 0], np.int32)[:size]
    _same(_kernel.facade_matrix_info(angle, mag, mirror, cells, 4),
          _matrix(angle, mag, mirror, cells, 4))


def _name_rows(names, wanted):
    raw = [name.encode("utf-8") for name in names]
    pattern = wanted.encode("utf-8")
    return np.array([i for i, value in enumerate(raw) if value == pattern], dtype=np.int64)


@pytest.mark.parametrize("names,wanted", [
    ([], ""), (["é"], "é"), (["é", "e\u0301", "é", "", "a\0b"], "é"),
    (["", "a\0b", "b"], "a\0b"),
])
def test_cell_name_rows(names, wanted):
    _same(_kernel.facade_name_rows(iter(names), wanted), _name_rows(names, wanted))


def test_cell_name_refusals_follow_iteration_order():
    for names, wanted in [([1, "\udcf0"], "\udcee"), (["a", "\udcf0"], "\udcee"), (["ok"], "\udcee")]:
        with pytest.raises((AttributeError, UnicodeEncodeError)) as expected:
            _name_rows(iter(names), wanted)
        with pytest.raises(type(expected.value)) as actual:
            _kernel.facade_name_rows(iter(names), wanted)
        assert type(actual.value) is type(expected.value)
        assert str(actual.value) == str(expected.value)


def test_cell_name_encoders_run_before_bytes_are_copied():
    shared = bytearray(b"before")

    class Mutable:
        def encode(self, encoding):
            assert encoding == "utf-8"
            return shared

    class Rewrite:
        def encode(self, encoding):
            shared[:] = b"after"
            return b"other"

    names = [Mutable(), Rewrite(), "after"]
    expected = _name_rows(names, "after")
    shared[:] = b"before"
    _same(_kernel.facade_name_rows(names, "after"), expected)


def _split(columns, symmetric, rows, side):
    # each pair in its own order, symmetric or not (decision 349: the reference's first_edges does no lesser /
    # greater normalization); `symmetric` is read for its shape only
    out = [[] for _ in range(5)]
    for i, label in enumerate(rows):
        first, second = [c[i] for c in columns[:4]], [c[i] for c in columns[4:]]
        for edge in ([first, second] if side == 2 else [[first, second][side]]):
            out[0].append(label)
            for values, point in zip(out[1:], edge):
                values.append(point)
    return (np.array(out[0], np.int64), *(np.array(col, columns[0].dtype) for col in out[1:]))


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("side", [0, 1, 2])
@pytest.mark.parametrize("default_sym", [False, True])
def test_split_pair_order_and_width(size, side, default_sym):
    coords = [(I32.max, 0, -1, 3), (7, 1, 3, 4), (0, 0, 0, 0), (4, 2, 3, 1),
              (I32.min, 0, -1, 3), (8, 1, 1, 4), (0, 2, 0, 0), (1, 2, 3, 1)]
    cols = [np.array(col[:size], np.int32) for col in coords]
    sym = None if default_sym else np.array([True, True, True, False])[:size]
    rows = np.array([41, -3, 41, 0], np.int16)[:size]
    _same(_kernel.facade_split_pairs(cols, sym, rows, side), _split(cols, sym, rows, side))


def test_default_pair_symmetry_uses_original_length_before_rows():
    class First:
        def __array__(self, dtype=None, copy=None):
            return np.array([0, 1], dtype=np.int32)

        def __len__(self):
            raise LookupError("first column length")

    columns = [First()] + [np.arange(2, dtype=np.int32)] * 7
    with pytest.raises(LookupError) as caught:
        _kernel.facade_split_pairs(columns, None, object(), -4)
    assert type(caught.value) is LookupError and str(caught.value) == "first column length"


def _transform(x, y, turn, mag, mirror, dx, dy):
    quarter = turn / 90
    exact = mag == 1 and quarter.is_integer()
    rad = math.radians(turn)
    cos, sin = mag * math.cos(rad), mag * math.sin(rad)
    points = []
    for a, b in zip(map(int, x), map(int, y)):
        if mirror:
            b = -b
        if exact:
            tx, ty = ((a, b), (-b, a), (-a, -b), (b, -a))[int(quarter) % 4]
        else:
            u, v = cos * a - sin * b, sin * a + cos * b
            tx, ty = (int(math.copysign(math.floor(abs(z) + 0.5), z)) for z in (u, v))
        points.append((tx + dx, ty + dy))
    return tuple(np.array([p[i] for p in points], x.dtype) for i in (0, 1))


@pytest.mark.parametrize("turn,mag,mirror,dx,dy", [(0, 0.5, False, 0, 0), (45, 1.2, True, -3, 5),
                                                   (-270, 1, True, 6, -9)])
@pytest.mark.parametrize("size,dtype", [(0, "i4"), (1, "i8"), (6, "i4")])
def test_transform_integer_width_and_rounding(size, dtype, turn, mag, mirror, dx, dy):
    x = np.array([3, -1, 2, 0, 102, -302], dtype)[:size][::-1]
    y = np.array([-3, 9, 0, 0, -33, 77], dtype)[:size]
    _same(_kernel.facade_transform(x, y, turn, mag, mirror, dx, dy),
          _transform(x, y, turn, mag, mirror, dx, dy))


def test_wide_quarter_turn_uses_integer_coordinates():
    x = np.array([2**60 + 1, -2**60 + 3], np.int64)
    y = np.array([2**59 - 3, 2**60 - 9], np.int64)
    _same(_kernel.facade_transform(x, y, -90, 1, True, -11, 5),
          _transform(x, y, -90, 1, True, -11, 5))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("size", [0, 1, 6])
def test_outward_rounding_and_mask(dtype, up, size):
    raw = np.array([I32.max, -2.75, 1.25, np.nan, I32.min, 0.5])[:size]
    has = np.isfinite(raw)
    rounded = np.ceil(raw) if up else np.floor(raw)
    expected = np.where(has, rounded, 0).astype(dtype)
    _same(_kernel.facade_round(raw, dtype, up, has), expected)
    _same(_kernel.facade_round(raw[has], dtype, up), rounded[has].astype(dtype))


@pytest.mark.parametrize("coords", [None, [], (I32.min, 1, I32.max, 5), (2, 1, 2, 5), (3, 1, 2, 5)])
@pytest.mark.parametrize("dtype", ["i4", "i8"])
def test_rectangle_winding_and_width(coords, dtype):
    x, y, sizes = [], [], []
    if coords:
        lft, bot, right, top = coords
        x, y, sizes = [lft, right, right, lft], [bot, bot, top, top], [4]
        if right > lft and top > bot:
            x.reverse()
            y.reverse()
    expected = np.array(x, dtype), np.array(y, dtype), np.array(sizes, np.int64)
    _same(_kernel.facade_box_ring(coords, dtype), expected)


@pytest.mark.parametrize("func,args,exc,reason", [
    ("gather_rings", ([1], [0, 0], [-2], [4]), ValueError, "column lengths differ"),
    ("gather_rings", ([1], [0], [-2], [4]), ValueError, "negative polygon size"),
    ("gather_rings", ([1], [0], [2], [4]), ValueError, "polygon sizes do not span vertices"),
    ("local_boxes", ([1], np.zeros(1, "i4"), [1], [], 0), ValueError, "column lengths differ"),
    ("local_boxes", ([1], [0], [1], [1], 0), IndexError, "variant outside bounds"),
    ("graph_columns", ([3], [4], [0, 1]), ValueError, "column lengths differ"),
    ("graph_columns", ([3], [4], [1.0]), IndexError, "column row outside bounds"),
    ("graph_info", ([5], [0], 2, [9]), IndexError, "cell outside graph"),
    ("graph_info", ([1], [0], 2, [-1]), IndexError, "top cell outside graph"),
    ("scoped_rows", ([True], [5], [0]), IndexError, "column row outside bounds"),
    ("matrix_info", ([np.nan], [1], [0], [9], 1), ValueError, "nonfinite transform"),
    ("matrix_info", ([0, np.nan], [1, 1], [0, 0], [9, 0], 1), IndexError, "variant cell outside bounds"),
    ("checked_rows", ([1, 1, 7], 2), ValueError, "rows must be strictly ascending and unique"),
    ("checked_rows", ([1, -1, -1], 2), IndexError, "rows must lie inside the layer"),
    ("checked_rows", ([False], 0), ValueError, "rows must be a one-dimensional integer index"),
    ("tops", ([1], 1), IndexError, "graph cell outside bounds"),
    ("max", ([1.0],), ValueError, "expected an integer column"),
    ("max", (np.array([2**63], np.uint64),), OverflowError, "integer exceeds int64"),
    ("split_pairs", ([[1]] * 7, [False], [0], 7), ValueError, "pairs need eight columns"),
    ("split_pairs", ([[1]] * 7 + [np.zeros(1, "i4")], [], [0], 7),
     ValueError, "pair coordinates must share int32 or int64"),
    ("split_pairs", ([[1]] * 8, [False], [0.5], 7), ValueError, "invalid pair side"),
    ("transform", ([1], np.zeros(1, "i4"), 0, -1), ValueError, "coordinates must share int32 or int64"),
    ("transform", (np.array([I32.max], "i4"), np.zeros(1, "i4"), 0, 1, False, 1),
     OverflowError, "transformed coordinate leaves run width"),
    ("round", ([np.nan], "i4", True, []), ValueError, "column lengths differ"),
    ("round", ([np.nan], "i4", False), OverflowError, "box bound leaves int64"),
    ("round", ([int(I32.max) + 1], "i4", True), OverflowError, "coordinate does not fit int32"),
    ("box_ring", ([1, 2, 3], "i4"), ValueError, "box takes four corners"),
    ("equal", ([1.0], [1]), ValueError, "expected an integer column"),
])
def test_exact_refusals_and_first_error(func, args, exc, reason):
    with pytest.raises(exc) as caught:
        getattr(_kernel, "facade_" + func)(*args)
    assert type(caught.value) is exc and str(caught.value) == reason


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("gap", [2, 4])
def test_pair_commands_keep_packed_inputs_and_edge_results(width, gap):
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer
    from test_layer import Registry

    coords = np.array([[0, 2, 5, 2, 5, 0, 0, 0], [0, 0, 5, 0, 5, 2, 0, 2]], width)
    sym = np.array([True, False])
    foreign = EdgePairArray(*coords.T, symmetric=sym)
    packed, _, _ = _kernel.port_p4_distance_filter(foreign, gap, gap + 1, False, owned=True)
    public = EdgePairArray._from_native(packed)
    registry = Registry()
    source = Layer.from_vertices(1, 0, np.array([0, 0, 1], width), np.array([0, 1, 0], width),
                                 np.array([3], np.uint32), layout=registry)
    pairs = Layer.from_edge_pairs(source, public)
    expected = coords if gap == 2 else coords[:0]
    labels = np.arange(len(expected), dtype=np.int64)
    for side, cmd in enumerate((pairs.first_edges, pairs.second_edges, pairs._both_edges)):
        edges = cmd().edge_array
        assert public._native_pairs is packed
        assert edges._native_edges is not None
        got = tuple(getattr(edges, name) for name in ("poly_id", "x1", "y1", "x2", "y2"))
        _same(got, _split(expected.T, sym[:len(expected)], labels, side))
    subset = labels[1:]
    reference = pairs.select(subset)
    for side, cmd in enumerate((reference.first_edges, reference.second_edges, reference._both_edges)):
        edges = cmd().edge_array
        assert public._native_pairs is packed
        got = tuple(getattr(edges, name) for name in ("poly_id", "x1", "y1", "x2", "y2"))
        _same(got, _split(expected[subset].T, sym[subset], subset, side))
    if len(expected):
        reference.index_ref[0] = len(expected)
        with pytest.raises(IndexError, match="^pair row out of range$"):
            reference.first_edges()
        public.a_y1[:] = 8
        assert public._native_pairs is None
        mutated = expected.copy()
        mutated[:, 1] = 8
        edges = pairs.first_edges().edge_array
        got = tuple(getattr(edges, name) for name in ("poly_id", "x1", "y1", "x2", "y2"))
        _same(got, _split(mutated.T, sym, labels, 0))
