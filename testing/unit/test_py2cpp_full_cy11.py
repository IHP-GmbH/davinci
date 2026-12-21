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
"""Doubled area, placement column and probe exports against Python models."""

from collections import Counter
from itertools import combinations
from operator import index

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel

pytestmark = pytest.mark.host

I32 = (1 << 31) - 1
I64 = (1 << 63) - 1
BOX = [(0, 0), (0, 16), (16, 16), (16, 0)]
HOLE = [(4, 4), (12, 4), (12, 12), (4, 12)]
KEYHOLE = BOX + [BOX[0]] + HOLE + [HOLE[0], BOX[0]]


def _col(actual, expected):
    assert type(actual) is np.ndarray
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _error(operation, cls, message):
    with pytest.raises(cls) as raised:
        operation()
    assert type(raised.value) is cls and str(raised.value) == message


def _equivalent(reference, actual, *args):
    try:
        expected = reference(*args)
    except Exception as exc:
        _error(lambda: actual(*args), type(exc), str(exc))
    else:
        result = actual(*args)
        if isinstance(expected, np.ndarray):
            _col(result, expected)
        else:
            assert type(result) is type(expected) and result == expected


def _vector(values, dtype):
    array = np.ascontiguousarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {array.ndim})")
    return array


def _measures(x, y, starts, sizes):
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.dtype != y.dtype:
        raise ValueError("row-measure coordinate columns differ")
    starts, sizes = _vector(starts, np.int64), _vector(sizes, np.int64)
    if len(starts) != len(sizes):
        raise ValueError("row-measure windows differ in length")
    if x.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise TypeError("row measures need int32 or int64 coordinates")
    rows = [(int(i), int(i) + int(n)) for i, n in zip(starts, sizes)]
    if any(not 0 <= lo <= hi <= len(x) for lo, hi in rows):
        raise ValueError("row measure window outside vertices")
    ans = []
    for lo, hi in rows:
        points = list(zip(x[lo:hi].tolist(), y[lo:hi].tolist()))
        span = max((max(a) - min(a) for a in zip(*points)), default=0)
        if span >= 1 << 31 or 2 * len(points) * span**2 >= 1 << 62:
            raise OverflowError("deep area ring exceeds the exact shoelace budget")
        terms = [a * d - b * c for (a, b), (c, d) in zip(points, points[1:] + points[:1])]
        ans.append(abs(sum(terms)))
    return np.array(ans, np.int64)


@pytest.mark.parametrize("width,origin", [(np.int32, I32 - 18), (np.int32, -I32 - 1),
                                          (np.int64, 1 << 53)])
def test_ring_measures(width, origin):
    pts = np.array(KEYHOLE + BOX, dtype=width) + width(origin)
    x, y = pts.T
    for starts, sizes in [([], []), ([0], [len(KEYHOLE)]),
                          ([len(KEYHOLE), 0, 0, len(x)], [len(BOX), len(KEYHOLE), 0, 0])]:
        _equivalent(_measures, _core.native_ring_measures, x, y, starts, sizes)


@pytest.mark.parametrize("x,y,start,size", [
    ([0], np.array([0], np.int32), [[0]], []), ([[1]], [1], [], []),
    ([1.], [2.], [0], []), ([1.], [2.], [2], [1]), ([1], [2], [[0]], []),
    ([0, I32], [0, I32], [0, 1], [2, I64]), ([0, I32], [0, I32], [0], [2]),
    ([], [], [], []), (np.array([], np.int32), np.array([], np.int32), [], []),
])
def test_ring_input_order(x, y, start, size):
    _equivalent(_measures, _core.native_ring_measures, x, y, start, size)


def _fractional_sum(terms):
    # Use the four-lane CPU setting in the differential tests. Within each
    # lane the four chains carry into the next sum after sixteen blocks.
    lanes = 4 if len(terms) >= 16 else 1
    stride = 4 * lanes
    end = len(terms) // stride * stride
    sums = np.zeros((4, 4, lanes), np.float64)
    for start in range(0, end, stride):
        sums[0] += terms[start:start + stride].reshape(4, lanes)
        carry = start // stride + 1
        for level in range(3):
            if carry % 16:
                break
            sums[level + 1] += sums[level]
            sums[level].fill(0)
            carry //= 16
    for higher in sums[1:]:
        sums[0] += higher
    while lanes > 1 and len(terms) - end >= lanes:
        sums[0, 0] += terms[end:end + lanes]
        end += lanes
    tail = 0.
    for term in terms[end:]:
        tail += term
    if lanes == 1:
        sums[0, 0, 0] += tail
        tail = 0.
    for a, b, c, d in sums[0].T:
        tail += ((a + b) + c) + d
    return float(tail)


def _weighted(measures, cells, weights):
    m = _vector(measures, np.int64)
    owners = np.ascontiguousarray(cells)
    c = _vector(cells, np.uint32) if owners.dtype.kind not in "iuO" else _vector(owners, None)
    w = _vector(weights, np.float64)
    if len(m) != len(c):
        raise ValueError("weighted rows differ in length")
    if c.dtype.kind == "O":
        c = [index(i) for i in c]
    if any(not 0 <= int(i) < min(len(w), 2**32) for i in c):
        raise ValueError("weighted cell outside plan")
    factors = [float(w[i]) for i in c]
    if any(not 0 <= f < 2**63 for f in factors):
        raise OverflowError("deep scalar weight exceeds int64")
    if all(f.is_integer() for f in factors):
        total = 0
        for n, f in zip(m, factors):
            total += int(n) * int(f)
            if not -(2**127) <= total < 2**127:
                raise OverflowError("frame measure sum exceeds int128")
        if not 0 <= total <= I64:
            raise OverflowError("deep scalar exceeds int64")
        return total
    total = _fractional_sum(m.astype(np.float64) * factors)
    if not 0 <= total < np.inf:
        raise OverflowError("deep weighted scalar is not finite and nonnegative")
    return round(total)


@pytest.mark.parametrize("m,c,w", [
    ([], [], [np.nan]), ([5], [0], [.5]), ([7], [0], [.5]),
    ([7], np.array([2**32], np.uint64), [3.]), ([6], ["0"], [2.]),
    ([1], ["bad owner"], [["bad weight"]]),
    ([4, 7, 0], np.array([1, 1, 0], object), [2., 3.]), ([5], [0], [3., np.inf]),
    ([2**62, 2**62, 1], [0, 0, 1], [2., .5]), ([-1], [0], [.5]),
    ([2**62] * 9, [0] * 9, [2**62]),
    (np.resize(np.array([2**55 + 1, 1, 3, 9]), 4135), np.arange(4135) % 2, [.5, .75]),
    ([I64], [0], [2]), ([1, 1], [0, 2], [np.nan]), ([1], [3, 3], [np.nan]),
    ([3], [0], [-1.]), ([3], [0], [1 << 63]), ([3], [3, 3], [[0]]),
    ([[3]], [[1]], ["bad"]), ([3], [[9]], ["bad"]),
    (np.arange(10)[::3], np.zeros(4, dtype=">u4"), np.array([.25], dtype=">f8")),
])
def test_weighted_sum_and_admission(m, c, w, monkeypatch):
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx2")
    _equivalent(_weighted, _core.native_weighted_total, m, c, w)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8, np.bool_, np.uint32, np.float64,
                                   np.uint64, np.int8, np.int16, np.uint16])
def test_deep_pinned_column_kinds(dtype):
    other = np.array([-3, 0, 257], np.int32)
    values = other[::-1].astype(dtype)
    pin = _kernel.facade_column(values, _native=True)
    other_pin = _kernel.facade_column(other, _native=True)
    x, y, *_ = _core._ring_columns(pin, other_pin, [], [], [], "project")
    _col(np.asarray(x), values)
    _col(np.asarray(y), other.astype(dtype))
    if dtype in (np.int32, np.int64):
        _col(_core.native_ring_measures(pin, pin, [], []), np.empty(0, np.int64))
    else:
        _error(lambda: _core.native_ring_measures(pin, pin, [], []),
               TypeError, "row measures need int32 or int64 coordinates")
    owners = np.array([1, 1, 0], dtype)
    owner_pin = _kernel.facade_column(owners, _native=True)
    assert _core.native_weighted_total(pin, owner_pin, [0., 3.]) == _weighted(values, owners, [0., 3.])


def _projection(extent, rings, vertices, width, limits):
    coordinate = limits.get("coordinate")
    if coordinate is not None and not extent * (1.0 + 2.0**-40) + 2.0 <= coordinate:
        raise OverflowError(f"project: the flat projection may reach |coordinate| "
                            f"{extent:.6g}, past the run width's {coordinate:.6g}")
    needed = 2 * int(vertices) * width + 8 * int(rings) * limits.get("ring_columns", 1)
    if 0 <= limits["budget"] < needed:
        raise MemoryError(f"flatten: the flat projection takes {needed} bytes, "
                          f"over the budget of {limits['budget']}")


@pytest.mark.parametrize("args", [
    (0., 0, 0, 4, {"budget": 0}), (5., 0, 0, 8, {"coordinate": 7., "budget": -1}),
    (I32, 1, 1, 4, {"coordinate": I32, "budget": 0}),
    (np.nan, 1, 1, 4, {"coordinate": I32}), (0., 2, 7, 4, {"budget": 88, "ring_columns": 2}),
    (0., 2, 7, 4, {"budget": 87, "ring_columns": 2}), (0., 2, 7, 4, {}),
    (0., 2**64 - 1, 2**64 - 1, 8, {"budget": 1, "ring_columns": 2**75}),
])
def test_projection_admission(args):
    _equivalent(_projection, _core._check_projection, *args)


def _layout(tmp_path, cells):
    path = tmp_path / "profile.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(name, body) for name, body in cells)))
    return _core.Layout(str(path))


def _ring_columns(x, y, start, size, owner, what):
    x = np.ascontiguousarray(x)
    y, start, size, owner = (np.ascontiguousarray(a, dtype=t) for a, t in
                             zip((y, start, size, owner), (x.dtype, np.int64, np.int64, np.uint32)))
    if len(start) != len(size) or len(size) != len(owner):
        raise ValueError(f"{what}: start, size and owner need one entry per ring")
    if len(y) != len(x):
        raise ValueError(f"{what}: x and y hold {len(x)} and {len(y)} vertices")
    return x, y, start, size, owner


def test_ring_columns_and_error_order():
    x = np.arange(8, dtype=np.int32)
    args = (x, x.astype(np.int64)[::-1], [4, 0], np.array([4, 4], np.uint32),
            np.array([0, 0], np.uint32), "project")
    actual = _core._ring_columns(*args)
    for got, want in zip(actual, _ring_columns(*args)):
        _col(got, want)
        assert got.flags.c_contiguous
    assert actual[0] is x and actual[4] is args[4]
    for inputs in [(x, x[:-1], [], [1], [], "expand"), (x, x[:-1], [0], [1], [0], "expand"),
                   (x, x, [], [1], ["bad"], "expand")]:
        _equivalent(_ring_columns, _core._ring_columns, *inputs)


def _window_reference(windows):
    boxes = np.ascontiguousarray(np.asarray(windows, np.int64).reshape(-1, 4))
    hit = any(x0 <= x1 and y0 <= y1 and x0 <= 16 and x1 >= 0 and y0 <= 16 and y1 >= 0
              for x0, y0, x1, y1 in boxes)
    rings = [BOX, HOLE] if hit else []
    points = np.array([p for ring in rings for p in ring], np.int32).reshape(-1, 2)
    return np.array(list(map(len, rings)), np.int64), *points.T, 2


@pytest.mark.parametrize("windows", [[], [16, 16, 16, 16], [[1, 0, 0, 1]], [I64] * 4,
                                     [(0, 0, 0, 0)] * 9, [[-I64 - 1, -I64 - 1, I64, I64]],
                                     [0, 0, 1], [I64 + 1] * 4])
def test_closed_windows_and_hole_owner(tmp_path, windows):
    db = _layout(tmp_path, [("TOP", gds.boundary(1, 0, BOX))])
    owner = int(db.read_layer(1).polygon_array.cell_trans_id[0])
    tree = _core.PlacementTree(db)
    x, y = np.array(BOX + HOLE, np.int32).T
    args = x, y.astype(np.int64), [0, 4], [4, 4], [owner, owner]
    try:
        expected = _window_reference(windows)
    except Exception as exc:
        _error(lambda: tree.project(*args, windows=windows, hole=[0, 1]), type(exc), str(exc))
    else:
        result = tree.project(*args, windows=windows, hole=[0, 1])
        assert type(result) is tuple and len(result) == 4 and result[-1] == expected[-1]
        for val, want in zip(result[:3], expected):
            _col(val, want)


def test_reachable_levels_counts_and_live_indices(tmp_path):
    rows = [("MID", "LEAF", 1), ("DEAD", "LEAF", 1), ("TOP", "MID", 1),
            ("TOP", "MID", 1), ("TOP", "LEAF", 6)]
    records = {}
    for parent, child, sites in rows:
        ref = gds.sref(child, 0, 0) if sites == 1 else gds.aref(child, 0, 0, sites, 1, 9, 0)
        records[parent] = records.get(parent, b"") + ref
    cells = ["LEAF", "MID", "DEAD", "TOP"]
    db = _layout(tmp_path, [(c, records.get(c, b"")) for c in cells])
    cells = db.cells.names
    tree = _core.PlacementTree(db, cells.index("TOP"))
    counts, levels = Counter(TOP=1), Counter()
    for parent in ("TOP", "MID"):
        for source, child, sites in rows:
            if source == parent:
                counts[child] += counts[source] * sites
                levels[child] = max(levels[child], levels[parent] + 1)
    live = [(p, c, s) for p, c, s in rows if counts[p]]
    edges = list(dict.fromkeys((cells.index(p), cells.index(c)) for p, c, _ in live))
    for method, expected, dtype in [(tree.levels, [levels[c] for c in cells], np.int64),
                                    (tree.multiplicity, [counts[c] for c in cells], np.int64),
                                    (tree.reached, [bool(counts[c]) for c in cells], bool)]:
        answer = method()
        _col(answer, np.array(expected, dtype))
        answer[:] = 0
        _col(method(), np.array(expected, dtype))
    for got, want in zip(tree.live_edges(), zip(*edges)):
        _col(got, np.array(want, np.int64))
    for got, is_array in zip(tree.live_rows(), [False, True]):
        group = [p for p, c, s in rows if (s > 1) == is_array]
        _col(got, np.array([i for i, p in enumerate(group) if counts[p]], np.int64))


def _top_profile(layers, max_pairs):
    """Build the flat single-cell hierarchy profile from its polygon layer numbers."""
    counts = Counter(k << 16 for k in layers)
    keys = sorted(counts)
    n = len(keys)
    points = np.array(BOX)
    box = [*points.min(axis=0), *points.max(axis=0)] if n else [1, 1, 0, 0]
    mult = np.zeros((n, 6), np.uint64)
    unit = np.zeros((n, 4), np.uint64)
    for i, key in enumerate(keys):
        mult[i, 0] = counts[key]
        unit[i, int(counts[key] > 1)] = counts[key]
    kcounts = np.array([counts[k] for k in keys], np.uint64)
    pairs = list(combinations(keys, 2))
    return {
        "keys": np.array(keys, np.uint32), "reaches": np.empty(0, np.int64), "depth": 0,
        "mult_profile": mult, "unit_profile": unit, "depth_profile": kcounts.reshape(n, 1),
        "array_flat_polygons": np.zeros(n, np.uint64), "lc_offsets": np.arange(n + 1, dtype=np.uint64),
        "lc_cell": np.zeros(n, np.uint32), "lc_sub_polygons": kcounts,
        "lc_sub_box": np.tile(np.array(box, np.int64), (n, 1)), "lc_class": np.zeros(n, np.uint8),
        "lc_fill": kcounts.astype(np.float32), "lc_chip_share": np.ones(n, np.float32),
        "chip_box": list(map(int, box)), "rows_visited": 0, "cell_box": np.array([box], np.int64),
        **{f"pseudo_{k}": np.empty(0, np.uint32) for k in ("parent", "child", "nx", "ny")},
        **{f"pseudo_pitch_{k}": np.empty(0, np.int64) for k in ("x", "y")},
        "pairs_complete": len(pairs) <= max_pairs,
        "pair_a": np.array([a for a, b in pairs[:max_pairs]], np.uint32),
        "pair_b": np.array([b for a, b in pairs[:max_pairs]], np.uint32),
        "pair_cells": np.ones(len(pairs[:max_pairs]), np.uint64),
        "pair_occurrences": np.ones(len(pairs[:max_pairs]), np.uint64),
    }


def _neighbours(layers, wanted, reaches):
    counts = Counter(k << 16 for k in layers)
    keys = sorted(set(map(int, wanted)).intersection(counts))
    reaches = sorted(set(map(int, reaches)))
    n, r = len(keys), len(reaches)
    return {
        "keys": np.array(keys, np.uint32), "reaches": np.array(reaches, np.int64),
        "iso_flat_polygons": np.zeros((n, r), np.uint64), "unit_saving": np.zeros((n, r), np.uint64),
        "lc_offsets": np.arange(n + 1, dtype=np.uint64),
        "lc_cell": np.zeros(n, np.uint32 if n else np.float64),
        "lc_gap": np.full(n, I64, np.int64 if n else np.float64),
        "lc_class": np.zeros(n, np.uint8 if n else np.float64),
        "lc_sub_polygons": np.array([counts[k] for k in keys], np.uint64 if n else np.float64),
        "rows_visited": 0, "box_pairs_tested": 0, "grids": 0, "grid_shapes": 0, "grid_bytes": 0,
    }


def _check_profile(actual, expected):
    assert set(actual) == {*expected, "seconds"}
    assert type(actual["seconds"]) is float and actual["seconds"] >= 0
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            _col(actual[name], value)
            actual[name].fill(0)
        else:
            assert type(actual[name]) is type(value) and actual[name] == value


@pytest.mark.parametrize("layers,max_pairs", [([], 0), ([5], 1), ([2, 1, 2], 0), ([2, 1, 2], 1)])
def test_profile_and_neighbour_exports(tmp_path, layers, max_pairs):
    db = _layout(tmp_path, [("TOP", b"".join(gds.boundary(layer, 0, BOX) for layer in layers))])
    tree = _core.PlacementTree(db)
    ref = _top_profile(layers, max_pairs)
    for _ in range(2):
        _check_profile(tree.hier_profile(.1, .2, max_pairs=max_pairs), ref)
    wanted = ["999", *reversed([layer << 16 for layer in layers])]
    reaches = ["12", 0.9, 12]
    expected = _neighbours(layers, wanted, reaches)
    for warm in (False, True):
        result = tree.neighbour_checks(iter(wanted), iter(reaches), .1, .2)
        _check_profile(result, expected)
        if warm:
            assert result["seconds"] == 0


def test_regular_placements_profile_boxes_and_isolation(tmp_path):
    pitch, count = 32, 4
    refs = b"".join(gds.sref("LEAF", i * pitch, 0) for i in range(count))
    db = _layout(tmp_path, [("LEAF", gds.boundary(1, 0, BOX)), ("TOP", refs)])
    tree = _core.PlacementTree(db)
    leaf, top = (db.cells.names.index(name) for name in ("LEAF", "TOP"))
    local = [0, 0, 16, 16]
    chip = [0, 0, pitch * (count - 1) + 16, 16]
    boxes = np.empty((2, 4), np.int64)
    boxes[leaf], boxes[top] = local, chip
    base = _top_profile([1], 1)
    base.update(depth=1, mult_profile=np.array([[0, count, 0, 0, 0, 0]], np.uint64),
                unit_profile=np.array([[count, 0, 0, 0]], np.uint64),
                depth_profile=np.array([[0, count]], np.uint64),
                array_flat_polygons=np.array([count], np.uint64),
                lc_offsets=np.array([0, 2], np.uint64), lc_cell=np.array([top, leaf], np.uint32),
                lc_sub_polygons=np.array([count, 1], np.uint64), lc_sub_box=boxes[[top, leaf]],
                lc_class=np.array([1, 0], np.uint8), lc_fill=np.array([0, 1], np.float32),
                lc_chip_share=np.array([0, 16 / chip[2]], np.float32), chip_box=chip, cell_box=boxes,
                rows_visited=count, pseudo_parent=np.array([top], np.uint32),
                pseudo_child=np.array([leaf], np.uint32), pseudo_nx=np.array([count], np.uint32),
                pseudo_ny=np.array([1], np.uint32), pseudo_pitch_x=np.array([pitch], np.int64),
                pseudo_pitch_y=np.array([0], np.int64))
    _check_profile(tree.hier_profile(.1, .2), base)
    key, gap = 1 << 16, pitch - 16
    wanted, reaches = [key, key], [gap, 0, gap]
    ref = _neighbours([1], wanted, reaches)
    ref.update(lc_cell=base["lc_cell"], lc_sub_polygons=base["lc_sub_polygons"],
               lc_class=base["lc_class"], lc_offsets=base["lc_offsets"],
               lc_gap=np.array([I64, gap], np.int64),
               iso_flat_polygons=np.array([[count, 0]], np.uint64),
               unit_saving=np.array([[count - 1, 0]], np.uint64))
    first = tree.neighbour_checks(wanted, reaches, .1, .2)
    assert first["rows_visited"] == count and first["box_pairs_tested"] > 0
    cached = tree.neighbour_checks(wanted, reaches, .1, .2)
    _check_profile(cached, ref)
    assert cached["seconds"] == 0


def test_neighbour_column_parameters(tmp_path):
    db = _layout(tmp_path, [("TOP", gds.boundary(1, 0, BOX))])
    layer = db.read_layer(1)
    tree = _core.PlacementTree(db)
    keys = np.array([1 << 16, 7, 1 << 16], np.uint32)
    reaches = np.array([16, 0, 16], np.int64)
    _check_profile(tree.neighbour_checks(keys, reaches, .1, .2), _neighbours([1], keys, reaches))
    sizes = db._column_token(1, 0, "sizes")
    x = db._column_token(1, 0, "x")
    _check_profile(tree.neighbour_checks(sizes, x, .1, .2), _neighbours([1], layer.sizes, layer.x))
    assert db._forget(1, 0, "polygon")
    _error(lambda: tree.neighbour_checks(sizes, ["bad"], .1, .2), RuntimeError,
           "layer 1/0 has been forgotten -- its arrays viewed engine memory that is now released. "
           "Read it again to get a live layer.")


def test_profile_refusal_order(tmp_path):
    db = _layout(tmp_path, [("TOP", gds.boundary(1, 0, BOX))])
    tree = _core.PlacementTree(db)
    for value in (-1, 1 << 32):
        _error(lambda: tree.hier_profile(0., -1., max_pairs=value), ValueError, "max_pairs must fit uint32")
    _error(lambda: tree.hier_profile(0., -1.), ValueError, "profile: large_share must be finite and nonnegative")
    _error(lambda: tree.neighbour_checks(["key"], ["reach"], 0., -1.), ValueError,
           "invalid literal for int() with base 10: 'key'")
    _error(lambda: tree.neighbour_checks([1 << 16], [-1], 0., -1.), ValueError,
           "profile: reach must be in [0, INT64_MAX - 2]")
    del db
    _error(lambda: tree.hier_profile(0., -1., max_pairs=-1), RuntimeError,
           "placement tree: its layout has been closed")
    _error(lambda: tree.neighbour_checks(["key"], [-1], 0., -1.), RuntimeError,
           "placement tree: its layout has been closed")


@pytest.mark.parametrize("layer_id", [1, 17])
def test_native_scalar_columns_and_release(tmp_path, layer_id):
    db = _layout(tmp_path, [("TOP", gds.boundary(1, 0, BOX) * 3)])
    layer = db.read_layer(layer_id)
    x, y, sizes = (db._column_token(layer_id, 0, name) for name in ("x", "y", "sizes"))
    starts = np.cumsum(np.r_[0, layer.sizes], dtype=np.int64)[:-1]
    expected = _measures(layer.x, layer.y, starts, layer.sizes)
    result = _core.native_ring_measures(x, y, starts, sizes)
    _col(result, expected)
    cells = np.zeros(len(starts), np.uint32)
    assert _core.native_weighted_total(sizes, cells, sizes) == _weighted(layer.sizes, cells, layer.sizes)
    assert db._forget(layer_id, 0, "polygon")
    stale = (f"layer {layer_id}/0 has been forgotten -- its arrays viewed engine memory "
             "that is now released. Read it again to get a live layer.")
    _error(lambda: _core.native_ring_measures(x, y, [[1]], []), RuntimeError, stale)
    _error(lambda: _core.native_weighted_total([], sizes, [["bad"]]), RuntimeError, stale)
    _col(result, expected)
