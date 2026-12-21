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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""CPU contracts for contributor rows, merged properties and ring counts."""
from functools import partial

import numpy as np
import pytest

from davinci import Layout, _kernel as kernel
from davinci.props import Props
from davinci.settings import settings
from _deliberate import set_header


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def _columns(rings, width):
    points = [pt for ring in rings for pt in ring]
    return (np.array([p[0] for p in points], width), np.array([p[1] for p in points], width),
            np.array([len(ring) for ring in rings], np.int64))


def _region(rings, width=np.int32):
    return kernel.Region.from_rings(7, *_columns(rings, width), merge=False)


def _box(left, right):
    return [(left, 0), (left, 4), (right, 4), (right, 0)]


def _array(got, expected):
    assert isinstance(got, np.ndarray) and got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


def _same_call(call, oracle):
    try:
        return oracle()
    except Exception as expected:
        with pytest.raises(type(expected)) as got:
            call()
        assert type(got.value) is type(expected)
        assert str(got.value) == str(expected)


def _ring_key(ring):
    return min(tuple(ring[i:] + ring[:i]) for i in range(len(ring)))


@pytest.mark.parametrize("width", ["i4", "i8"])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("left,right", [
    ([], []), ([(0, 4)], []), ([], [(0, 4)]),
    ([(-2**31, -2**31+2), (4, 9), (4, 9), (2**31-4, 2**31-1)], [(4, 9), (2**31-4, 2**31-1)]),
])
def test_identity_keeps_subject_positions(left, right, width, negate):
    rows, other = [_box(*v) for v in left], [_box(*v) for v in right]
    rotated = [ring[1:] + ring[:1] for ring in other]
    keys = {_ring_key(r) for r in rotated}
    expected = [i for i, row in enumerate(rows) if (_ring_key(row) in keys) != negate]
    _array(kernel.port_p2_identity(_region(rows, width), _region(rotated), negate), np.array(expected, "i8"))


def _as_indices(value):
    col = np.ascontiguousarray(value, dtype="i8")
    if col.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {col.ndim})")
    return col


def _join(left, right):
    a, b = _as_indices(left), _as_indices(right)
    i = j = 0
    merged = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            return None
        use_left = a[i] < b[j]
        merged.append(a[i] if use_left else b[j])
        i += int(use_left)
        j += int(not use_left)
    return np.array(merged + a[i:].tolist() + b[j:].tolist(), "i8")


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("left,right", [
    ([], []), ([2], []), (np.arange(10, dtype=">i4")[::-2], [-2**63, 2**63-1]),
    ([-1, 3, 3, 7], [-3, 1, 8, 8]), ([4, 1], [2, 1]), ([3, 4], [1, 4]),
    (["bad left"], ["bad right"]), ([[0, 1]], [[2]]), ([[0]], ["bad right"]),
])
def test_join_two_ordered_heads(left, right, owned):
    call = partial(kernel.port_p2_join_indices, left, right, owned=owned)
    try:
        expected = _join(left, right)
    except (ValueError, OverflowError):
        _same_call(call, lambda: _join(left, right))
    else:
        if expected is None:
            assert call() is None
        else:
            result = call()
            _array(result.export() if owned else result, expected)


@pytest.mark.parametrize("right", [[1, 2], [1, 3]])
def test_join_decides_before_public_allocation(monkeypatch, right):
    left = np.array([0, 2], np.int64)
    expected = _join(left, right)
    empty = np.empty

    def allocate(*args, **kwargs):
        left[:] = 1
        return empty(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", allocate)
        got = kernel.port_p2_join_indices(left, right)
    if expected is None:
        assert got is None and left.tolist() == [0, 2]
    else:
        _array(got, expected)
        assert left.tolist() == [1, 1]


def _interval_groups(intervals):
    groups = []
    for row in sorted(range(len(intervals)), key=intervals.__getitem__):
        lo, hi = intervals[row]
        if groups and lo <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append(row)
        else:
            groups.append([lo, hi, [row]])
    return {(lo, hi): sorted(rows) for lo, hi, rows in groups}


def _group_rows(merged, intervals):
    model = _interval_groups(intervals)
    x, y, sizes = merged.rings()
    starts = np.cumsum(np.r_[0, sizes])
    spans = [(x[i:j], y[i:j]) for i, j in zip(starts, starts[1:])]
    bounds = [(int(xs.min()), int(xs.max())) for xs, _ in spans]
    assert sorted(bounds) == sorted(model)
    for (lo, hi), (xs, ys) in zip(bounds, spans):
        area = sum(int(x0)*int(y1)-int(y0)*int(x1) for x0, y0, x1, y1 in
                   zip(xs, ys, np.roll(xs, -1), np.roll(ys, -1)))
        assert abs(area) == 8 * (hi - lo)
    return [model[key] for key in bounds]


def _maximum(column, rows):
    if column.dtype == object:
        return max((column[r] for r in rows if column[r] is not None), default=None)
    best = max((column[r] for r in rows if not np.isnan(column[r])), default=np.nan)
    return best if np.isfinite(best) else np.nan


@pytest.mark.parametrize("intervals", [[], [(0, 4)], [(0, 4), (0, 4), (3, 7), (20, 21), (40, 49), (49, 53)]])
def test_merged_properties_and_group_counters(intervals):
    source = _region([_box(*v) for v in intervals])
    kernel.port_p2_merge_group_work(True)
    kernel.port_p2_contributor_walks(True)
    merged, contributors = kernel.port_p2_merge_groups(source)
    groups = _group_rows(merged, intervals)
    count = len(groups)
    assert kernel.port_p2_merge_group_work() == (1, count, count, 0, 0)
    expected_starts = np.cumsum([0] + [len(rows) for rows in groups], dtype="i8")
    expected_rows = np.array([r for group in groups for r in group], "i4")
    starts, rows = contributors.columns()
    _array(starts, expected_starts)
    _array(rows, expected_rows)
    starts.fill(-1)
    rows.fill(-1)
    n = len(intervals)
    columns = {"z": np.resize(np.array([-0., 0., np.nan, np.inf, -np.inf, 4]), n),
               "a": np.resize(np.array([None, "α", "α", "", None, None], object), n)}
    props = Props(n)
    for key, col in columns.items():
        props.put(key, col)
    for walks, held in enumerate([contributors, None]):
        result = kernel.port_p2_merged_properties(source, merged, props, False, held)
        assert isinstance(result, Props) and result.names() == sorted(columns)
        for name, col in columns.items():
            expected = np.array([_maximum(col, group) for group in groups], col.dtype)
            got = result.column(name)
            _array(got, expected)
            if col.dtype != object:
                np.testing.assert_array_equal(np.signbit(got[got == 0]), np.signbit(expected[expected == 0]))
        assert kernel.port_p2_contributor_walks() == walks
    assert kernel.port_p2_contributor_walks(True) == 1
    assert kernel.port_p2_contributor_walks() == 0
    assert kernel.port_p2_merge_group_work(True) == (1, count, count, 0, 0)
    assert kernel.port_p2_merge_group_work() == (0,) * 5


def _reduce_admission(rows, props, held_component, component):
    if props.size != rows:
        raise ValueError("property rows do not match projected geometry")
    if held_component != component:
        raise ValueError("contributor groups of another kind")


@pytest.mark.parametrize("n", [0, 1])
def test_count_precedes_wrong_contributor_kind(n):
    source = _region([_box(0, 2)])
    groups = kernel.port_p2_contributors(source, source, component_last=True)
    props = Props(n)
    _same_call(lambda: kernel.port_p2_merged_properties(source, source, props, False, groups),
               lambda: _reduce_admission(1, props, True, False))


def _property(values, size):
    if isinstance(values, np.ndarray) and values.ndim == 1:
        if len(values) != size:
            raise ValueError("a property column has one value per row")
        return (values.astype(object), "string") if values.dtype == object else (values.astype("f8"), "number")
    if isinstance(values, str):
        out = np.empty(size, dtype=object)
        for row in range(size):
            out[row] = values
        return out, "string"
    if not isinstance(values, (bool, int, float, np.number)):
        raise TypeError("properties must be numbers or strings")
    return np.full(size, float(values), dtype="f8"), "number"


@pytest.mark.parametrize("values,size", [
    ("雪\x00", 3), (False, 0), (np.float32(-0.), 1), (np.array([None, 2, "z"], object), 3),
    (np.array([2**31-1, -2**31, 17, 33], ">i4")[::2], 2), (np.array(["bad"]), 2),
    (np.arange(5, dtype="i4")[::-2], 3), (np.array([2**64-1, 0], "u8"), 2),
    (np.array(["bad"]), 1), ({"x": 3}, -1), (np.empty((2, 1)), 2), ("", -1),
])
def test_property_column_exports(values, size):
    try:
        expected, kind = _property(values, size)
    except (TypeError, ValueError):
        _same_call(lambda: kernel.port_p2_property_column(values, size), lambda: _property(values, size))
    else:
        actual, actual_kind = kernel.port_p2_property_column(values, size)
        _array(actual, expected)
        assert actual_kind == kind and actual.flags.writeable
        if isinstance(values, np.ndarray):
            assert not np.shares_memory(values, actual)


def test_property_input_uses_current_export_dtype():
    pin = kernel.port_p2_constant(2, 3, owned=True)
    exported = pin.export()
    set_header(exported, dtype=np.int32)
    result, kind = kernel.port_p2_property_column(pin, len(exported))
    expected, expected_kind = _property(exported, len(exported))
    assert kind == expected_kind
    _array(result, expected)


def _hole_count(ring):
    # A closed subpath with the opposite winding contributes one hole. In these
    # fixtures each contour returns to its start before traversing the bridge back.
    trail, areas = [], []
    for point in ring + ring[:1]:
        if point in trail:
            start = trail.index(point)
            loop = trail[start:] + [point]
            areas.append(sum(a*d-c*b for (a, b), (c, d) in zip(loop, loop[1:])))
            trail = trail[:start]
        trail.append(point)
    return sum(area * sum(areas) < 0 for area in areas)


def _holes(x, y, sizes):
    x, y, sizes = [np.ascontiguousarray(v, "i8").reshape(-1) for v in (x, y, sizes)]
    if len(x) != len(y) or sizes.sum() != len(x) or np.any(sizes < 0):
        raise ValueError("row_hole_loops: sizes do not tile the vertices")
    points = list(zip(x.tolist(), y.tolist()))
    offsets = np.cumsum(np.r_[0, sizes])
    return np.array([_hole_count(points[i:j]) for i, j in zip(offsets, offsets[1:])], "i8")


@pytest.mark.parametrize("width", ["i4", ">i8"])
def test_hole_counts_with_keyholes_empty_and_shifted_rows(width):
    hull = _box(0, 12)
    hole = [(2, 1), (5, 1), (5, 3), (2, 3)]
    ring = hull + hull[:1] + hole + hole[:1] + hull[:1]
    shifted = [(x + 2**31 - 13, y - 2**31) for x, y in reversed(ring)]
    columns = _columns([[], hull, ring, shifted, []], width)
    _array(kernel.port_row_hole_loops(*columns), _holes(*columns))


@pytest.mark.parametrize("args", [
    ([], [], []), ([], [], [0]), ([[0]], [[0]], [[1]]), ([], [1], [-1]),
    (["bad x"], ["bad y"], [-1]), ([0], ["bad y"], ["bad size"]),
])
def test_hole_input_admission(args):
    try:
        expected = _holes(*args)
    except ValueError:
        _same_call(lambda: kernel.port_row_hole_loops(*args), lambda: _holes(*args))
    else:
        _array(kernel.port_row_hole_loops(*args), expected)


def test_public_membership_and_property_merge(tmp_path):
    from test_port_p2_native import _write

    layout = Layout(_write(tmp_path, False))
    source = layout.read_layer(1, 0)
    props = Props(source.size)
    nums = np.array([4., -1., 2.])
    props.put("value", nums)
    source._props = props
    groups = _interval_groups([(0, 1000), (700, 1700), (2500, 3000)])
    values = [_maximum(nums, rows) for rows in groups.values()]
    assert sorted(source.merged_props().props["value"]) == sorted(values)
    raw = source.raw()
    kept = raw.in_(raw)
    assert isinstance(kept._buffer_index_ref, kernel._PinnedColumn)
    _array(kept.index_ref, np.arange(len(nums), dtype="i8"))
    assert raw.not_in(raw).size == 0


@pytest.mark.parametrize("p3_parent", [False, True])
def test_routed_reference_composes_mixed_owners(tmp_path, p3_parent):
    from davinci.cpproute import CppLayer
    from test_port_p2_native import _write

    def indices(values, p3):
        if p3:
            return kernel.port_p3_checked(3, values, _owned=True)
        return kernel.facade_column(values, "int64", _native=True)

    like = Layout(_write(tmp_path, False)).read_layer(1, 0)
    rings = _region([_box(0, 2), _box(4, 6), _box(8, 10)])
    layer = CppLayer.born("polygon", like, rings)
    parent = indices([0, 2], p3_parent)
    ref = layer._cpp_reference("select", rings, parent, rings.select(parent))
    assert ref._buffer_index_ref is parent
    rows = indices([1], not p3_parent)
    handle = ref._handle
    nested = ref._cpp_reference("select", handle, rows, handle.select(rows))
    assert nested._ref_base_id == ref._ref_base_id
    assert isinstance(nested._index_ref, kernel._P3Column)
    _array(nested.index_ref, np.array([2], np.int64))
    assert nested.index_ref is nested._index_ref.export()
    with pytest.raises(IndexError, match="^column row outside bounds$") as error:
        ref._cpp_reference("select", handle, indices([2], not p3_parent), handle)
    assert type(error.value) is IndexError


def test_read_pins_and_stale_first_argument(tmp_path):
    from test_py2cpp_full_f0 import _open, STALE

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    x, y, sizes = (layout._column_token(1, 0, key) for key in ("x", "y", "sizes"))
    _array(kernel.port_row_hole_loops(x, y, sizes), _holes(layer.x, layer.y, layer.sizes))
    values, kind = kernel.port_p2_property_column(sizes, layer.size)
    assert kind == "number"
    _array(values, layer.sizes.astype("f8"))
    assert not np.shares_memory(values, layer.sizes)
    assert layout._forget(1, 0, "polygon")
    with pytest.raises(RuntimeError) as got:
        kernel.port_p2_join_indices(x, ["invalid"])
    assert type(got.value) is RuntimeError and str(got.value) == STALE


@pytest.mark.parametrize("owner", ["array", "pin", "record"])
def test_gather_accepts_stored_and_pinned_unsigned_indices(owner):
    from davinci.arrays import PolygonArray

    values = np.arange(65536, dtype=np.int32)[::-1]
    rows = np.array([65535, 32768, 0], dtype=np.uint16)
    source, selected = values, rows
    if owner == "pin":
        source, selected = (kernel.facade_column(col, _native=True) for col in (values, rows))
    elif owner == "record":
        source, selected = (PolygonArray(col, None)._buffer_cell_trans_id for col in (values, rows))
    actual = kernel.port_p3_gather(source, selected, _owned=True)
    np.testing.assert_array_equal(actual.export(), values[rows], strict=True)
