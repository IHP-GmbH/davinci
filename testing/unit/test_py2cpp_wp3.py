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
"""Row and window contracts on the CPU route, including the placement ABI."""

from bisect import bisect_left
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.host


@pytest.fixture
def kernel():
    from davinci import _kernel
    return _kernel


def _same(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _refusal(kind, message, call, *args):
    with pytest.raises(kind) as exc:
        call(*args)
    assert type(exc.value) is kind
    assert str(exc.value) == message


def _merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            return None
        if left[i] < right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return np.array(result + list(left[i:]) + list(right[j:]), dtype=np.int64)


@pytest.mark.parametrize("left,right", [
    ([], []), ([], [4, -2]), ([1, 2], []), ([1, 1, 7], [0, 3, 3, 9]),
    ([1, 4, 7], [1, 9]), ([1, 4, 7], [3, 7]), ([9, 1], [3, 1]),
    ([-(2**63), 2**60], [-1, 2**63-1]),
])
def test_join_indices(kernel, left, right):
    expected = _merge(left, right)
    actual = kernel.port_p2_join_indices(left, right)
    if expected is None:
        assert actual is None
    else:
        _same(actual, expected)


def _check_windows(x, y, sizes, starts):
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("C++ bridge x/y must be equal one-dimensional columns")
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("C++ bridge x/y must share dynamic int32 or int64 width")
    species = (np.uint8, np.int8, np.int16, np.int32, np.int64, np.uint16, np.uint32)
    if sizes.dtype not in species or starts.dtype not in species:
        raise TypeError("polygon sizes/starts must be integer index/count columns")
    if sizes.ndim != 1 or starts.ndim != 1 or len(sizes) != len(starts):
        raise ValueError("polygon sizes/starts must be equal 1-D columns")
    windows = list(zip(starts.tolist(), sizes.tolist()))
    if any(min(pair) < 0 for pair in windows):
        raise ValueError("polygon sizes/starts cannot be negative")
    if any(start + size > len(x) for start, size in windows):
        raise ValueError("polygon window lies outside the vertex columns")
    if any(a + size > b for (a, size), (b, _) in zip(windows, windows[1:])):
        raise ValueError("polygon windows must be ordered and non-overlapping")


def _check_decision(kernel, *args):
    try:
        _check_windows(*args)
    except (TypeError, ValueError) as exc:
        _refusal(type(exc), str(exc), kernel.port_p2_check_windows, *args)
    else:
        assert kernel.port_p2_check_windows(*args) is None


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("sizes,starts", [
    ([], []), ([0, 1, 0], [0, 2, 4]), ([1, 0], [4, -1]),
    ([4, 2], [0, 3]), ([1, 1], [2, 1]), ([0, 0], [2, 2]),
    ([1, 2**63-1], [0, 1]), ([0], [2**63-1]), ([-1, 0], [0, 8]),
])
def test_window_validation(kernel, width, sizes, starts):
    coords = np.arange(12, dtype=width)[::3]
    _check_decision(kernel, coords, coords[::-1], np.array(sizes, "i8"), np.array(starts, "i8"))


@pytest.mark.parametrize("x,y,sizes,starts", [
    (np.zeros((1, 1)), np.zeros(2), [], []),
    (np.zeros(2, "i4"), np.zeros(2, "i8"), [], []),
    (np.zeros(2, "f4"), np.zeros(2, "f4"), [], []),
    ([1], [2], np.empty((0, 2), "u8"), []),
    ([1], [2], np.empty((0, 2), "i4"), np.empty(0, "u4")),
    ([1], [2], np.empty(0, "u1"), np.zeros(1, "i2")),
    ([1], [2], np.zeros(1, "u4"), np.zeros(1, "i1")),
])
def test_window_admission(kernel, x, y, sizes, starts):
    _check_decision(kernel, *map(np.asarray, (x, y, sizes, starts)))


@pytest.mark.parametrize("n", [0, 1, 9])
def test_edge_columns(kernel, n):
    wide = np.arange(3*n, dtype="i8")[::3] + 2**55
    args = (wide[::-1], np.arange(n, dtype="i2"), -wide, np.arange(n, dtype="u4"))
    _same(kernel.port_p2_edge_columns(*args), np.column_stack(args).astype("i8"))
    _refusal(ValueError, "edge column length mismatch", kernel.port_p2_edge_columns, [], [], [0], [])


@pytest.mark.parametrize("idx", [[], [1, 0, 1], [-1], [3], [0, 2**63-1]])
def test_compose_rows(kernel, idx):
    parent = np.arange(7, dtype=np.int16)[::-3]
    index = np.array(idx, dtype="i8")
    if np.any((index < 0) | (index >= len(parent))):
        _refusal(IndexError, "row position outside its owner", kernel.port_p2_compose_rows, parent, index)
    else:
        _same(kernel.port_p2_compose_rows(parent, index), parent.astype("i8")[index])


def test_foreign_row_buffers(kernel):
    backing = bytearray(1 + 32)
    words = np.ndarray(4, dtype="i8", buffer=backing, offset=1)
    words[:] = [2**60 + 1, -11, 0, 2**54 - 1]
    words.setflags(write=False)
    index = np.array([3, 0, 3], dtype=">i8")
    _same(kernel.port_p2_compose_rows(words, index), words[index])
    _same(kernel.port_p2_edge_columns(words, words, words, words), np.column_stack([words]*4))


@pytest.mark.parametrize("n,m", [(0, 0), (0, 3), (4, 0), (4, 3)])
@pytest.mark.parametrize("keep", [False, True])
def test_join_column(kernel, n, m, keep):
    left = np.arange(3*n, dtype="u4")[1::3]
    right = np.arange(m, dtype="i8")[::-1] - 2**54
    expected = np.concatenate([left, right]) if keep else np.zeros(n+m, "i8")
    _same(kernel.port_p2_join_column(left, right, keep), expected)


@pytest.mark.parametrize("width", ["i4", "i8"])
@pytest.mark.parametrize("starts,sizes", [
    ([], []), ([6, 2, 2, 0], [0, 3, 3, 1]), ([0, 4], [1, 2]), ([2, 3], [0, 0]),
    ([2, 4], [3, -1]), ([-1], [0]), ([7], [0]), ([1], [2**63-1]), ([1], []),
])
def test_window_packing(kernel, width, starts, sizes):
    x = np.arange(18, dtype=width)[::3]
    if width == "i8":
        x += 2**54
    y = x[::-1]
    counts = np.repeat(np.array(sizes, "i8"), 3)[::3]
    if len(starts) != len(sizes):
        _refusal(ValueError, "ring column length mismatch", kernel.port_p2_window_rings, x, y, starts, counts)
    elif any(s < 0 or k < 0 or s+k > len(x) for s, k in zip(starts, sizes)):
        _refusal(ValueError, "ring window outside its vertices", kernel.port_p2_window_rings, x, y, starts, counts)
    else:
        index = np.array([v for s, k in zip(starts, sizes) for v in range(s, s+k)], "i8")
        px, py, got = kernel.port_p2_window_rings(x, y, starts, counts)
        _same(px, x[index].astype("i8"))
        _same(py, y[index].astype("i8"))
        _same(got, counts)
        assert got is counts


@pytest.mark.parametrize("members", [[], [1], [-3, 0, 0, 9], [7, -3, 6, 0], [-(2**63), 2**63-1]])
@pytest.mark.parametrize("negate", [False, True])
def test_membership(kernel, members, negate):
    values = np.array([2**63-1, 4, 0, -3, 9, 0, -(2**63), 1], "i8")[::-1]
    keys = np.array(members, "i8")
    positions = [bisect_left(members, int(v)) for v in values]
    want = [i for i, k in enumerate(positions) if (k < len(keys) and keys[k] == values[i]) != negate]
    _same(kernel.port_p2_membership_positions(values, keys, negate), np.array(want, "i8"))
    _same(kernel.port_p2_membership_positions([], keys, negate), np.empty(0, "i8"))


@pytest.mark.parametrize("size", [-1, 0, 1, 4096, 2**62])
def test_positions(kernel, size):
    if size < 0:
        _refusal(ValueError, "row count must be non-negative", kernel.port_p2_positions, size)
    elif size > np.iinfo(np.intp).max // 8:
        with pytest.raises(ValueError) as exc:
            np.empty(size, dtype="i8")
        _refusal(ValueError, str(exc.value), kernel.port_p2_positions, size)
    else:
        result = kernel.port_p2_positions(size)
        _same(result, np.arange(size, dtype="i8"))
        assert result.flags.owndata and result.flags.writeable


def _boxes(kernel, lefts):
    x = np.array([v + dx for v in lefts for dx in (0, 0, 4, 4)], "i8")
    y = np.tile(np.array([0, 4, 4, 0], "i8"), len(lefts))
    return kernel.Region.from_rings(7, x, y, np.full(len(lefts), 4, "i8"), merge=False)


@pytest.mark.parametrize("lefts,targets,kind", [
    ([], [], False), ([0, 1, 20], [0, 20], False), ([0], [0, 20], False),
    ([0, 1], [0], True),
])
def test_first_contributors(kernel, lefts, targets, kind):
    source, merged = _boxes(kernel, lefts), _boxes(kernel, targets)
    groups = kernel.port_p2_contributors(source, merged, kind)
    read = kernel.port_p2_merge_members
    if kind:
        _refusal(ValueError, "contributor groups of another kind", read, source, merged, groups)
        return
    starts, rows = groups.columns()
    assert np.any(np.diff(starts) == 0) == (targets == [0, 20] and lefts == [0])
    if np.any(np.diff(starts) == 0):
        _refusal(ValueError, "merged polygon has no contributing source", read, source, merged, groups)
        _refusal(ValueError, "merged polygon has no contributing source", read, source, merged)
    else:
        expected = rows[starts[:-1]].astype("i8")
        _same(read(source, merged, groups), expected)
        _same(read(source, merged), expected)


def _record_tree(monkeypatch, core):
    """Compare the exact ABI arguments and count calls to the real tree."""
    from davinci import placement
    tree = placement.layout_tree(core)
    calls = []

    def expand(*args, **kwargs):
        calls.append((args, kwargs))
        return tree.expand(*args, **kwargs)

    monkeypatch.setattr(placement, "layout_tree", lambda _: SimpleNamespace(expand=expand))
    return tree, calls


@pytest.mark.parametrize("n", [0, 8, 80])
@pytest.mark.parametrize("mirror", [False, True])
def test_one_edge_expansion(kernel, tmp_path, monkeypatch, n, mirror):
    from davinci import placement
    from test_port_p2_round3 import _edges
    layer = _edges(tmp_path, 90, 1, mirror, False)
    core = layer._layout
    plan = placement.host_plan(core)
    variants = np.full(n, layer._edge_variants[0], "i8")
    table = np.arange(n*8, dtype="i4").reshape(n, 8)[:, ::2]
    x = table[:, (0, 2)].ravel().astype("i8")
    y = table[:, (1, 3)].ravel().astype("i8")
    args = (x, y, np.arange(0, 2*n, 2, dtype="i8"), np.full(n, 2, "i8"), variants.astype("u4"))
    opts = dict(with_source=True, host=True, threads=3, budget=placement._memory_box_bytes())
    tree, calls = _record_tree(monkeypatch, core)
    _, px, py, ids = tree.expand(*args, **opts)
    expected = np.column_stack((px[::2], py[::2], px[1::2], py[1::2]))
    out, source = kernel._p2_expand_edges(core, table, variants, plan, 3)
    _same(out, expected)
    _same(source, ids)
    assert len(ids) == 5*n
    assert len(calls) == 1
    submitted, flags = calls[0]
    assert flags == opts
    for actual, wanted in zip(submitted, args, strict=True):
        _same(actual, wanted)


@pytest.mark.parametrize("table,owners,message", [
    ([[1, 2, 3]], [-1], "one variant per four-column edge row is required"),
    ([[1, 2, 3, 4]], [], "one variant per four-column edge row is required"),
    ([[1, 2, 3, 4]], [-1], "edge variant outside its registry"),
    ([[1, 2, 3, 4]], [2**32], "edge variant outside its registry"),
    ([[1, 2, 3, 4]], [.5], "edge variant outside its registry"),
])
def test_edge_admission(kernel, table, owners, message):
    _refusal(ValueError, message, kernel._p2_expand_edges, None, table, owners, {"cell_of": [0]})


@pytest.mark.parametrize("lefts", [[], [0, 0, 12]])
def test_raw_region_projection(kernel, tmp_path, monkeypatch, lefts):
    from davinci import placement
    from test_port_p2_round3 import _edges
    layer = _edges(tmp_path, 90, 1, True, False)
    core = layer._layout
    variant = int(layer._edge_variants[0])
    region = _boxes(kernel, lefts)
    x, y, sizes = region.rings()
    if lefts:
        # A triangle before duplicate boxes distinguishes a prefix scan from a fixed stride.
        region = kernel.Region.from_rings(region.layer_key, np.r_[30, 30, 34, x],
                                          np.r_[0, 4, 0, y], np.r_[3, sizes], merge=False)
        x, y, sizes = region.rings()
    starts = np.cumsum(np.r_[np.int64(0), sizes], dtype="i8")[:-1]
    args = (x, y, starts, sizes, np.full(len(sizes), variant, "u4"))
    opts = dict(host=True, threads=1, budget=placement._memory_box_bytes())
    tree, calls = _record_tree(monkeypatch, core)
    ns, px, py = tree.expand(*args, **opts)
    expected = kernel.Region.from_rings(region.layer_key, px, py, ns, merge=False)
    actual = kernel.port_p2_project_region(core, region, variant)
    assert actual.layer_key == expected.layer_key
    for got, want in zip(actual.rings(), expected.rings(), strict=True):
        _same(got, want)
    assert len(calls) == 1
    submitted, flags = calls[0]
    assert flags == opts
    for got, want in zip(submitted, args, strict=True):
        _same(got, want)
    for bad in (-1, 2**32):
        _refusal(ValueError, "region projection variant is outside its registry",
                 kernel.port_p2_project_region, core, region, bad)
    assert len(calls) == 1


@pytest.mark.parametrize("operation", ["compose", "join", "edges", "membership", "windows"])
def test_row_columns_observe_later_conversion(kernel, operation):
    parent = np.ndarray(1, np.int64, buffer=bytearray(9), offset=1)
    parent[:] = 7

    class Later:
        def __array__(self, dtype=None, copy=None):
            parent[0] = 9
            return np.array([0], np.int64)

    if operation == "compose":
        got = kernel.port_p2_compose_rows(parent, Later())
        expected = parent[[0]]
    elif operation == "join":
        got = kernel.port_p2_join_column(parent, Later())
        expected = np.r_[parent, 0]
    elif operation == "edges":
        got = kernel.port_p2_edge_columns(parent, [1], [2], Later())
        expected = np.column_stack((parent, [1], [2], [0]))
    elif operation == "membership":
        class Member:
            def __array__(self, dtype=None, copy=None):
                parent[0] = 9
                return np.array([9], np.int64)

        got = kernel.port_p2_membership_positions(parent, Member())
        expected = np.flatnonzero(parent == 9)
    else:
        got, _, _ = kernel.port_p2_window_rings(parent, [4], Later(), [1])
        expected = parent
    np.testing.assert_array_equal(got, expected)


def test_projection_owner_width_before_tree_call(kernel):
    with pytest.raises(ValueError, match="edge variant outside its registry"):
        kernel._p2_expand_edges(None, [[0, 0, 1, 0]], [2**32], {"cell_of": range(2**32 + 1)})
