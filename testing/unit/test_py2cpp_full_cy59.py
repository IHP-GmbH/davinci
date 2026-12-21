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
"""Placement records, painted cover and attributed table ownership on the CPU."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy57 import _audit, _equal, _parts, _pin, _refusal, _rings
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _wrap(v):
    return (v+2**63) % 2**64 - 2**63


def _area(r):
    return _wrap(sum(x*v-u*y for (x, y), (u, v) in zip(r, r[1:]+r[:1])))


def _classify(rings, sloped, vertices, hollow):
    out = []
    for ring in rings:
        xs, ys = zip(*ring)
        x, y, u, v = min(xs), min(ys), max(xs), max(ys)
        slope = any(a != c and b != d for (a, b), (c, d) in zip(ring, ring[1:]+ring[:1]))
        loose = len(ring) > vertices or _wrap(2*(u-x)*(v-y)) > _wrap(hollow*abs(_area(ring)))
        selected = slope if sloped else loose
        if selected:
            out.append((x, y, u, v))
    return np.array(out, np.int64).reshape(-1, 4)


def _zone(boxes, grow, grid):
    if not boxes:
        return lambda box: False
    a, b = min(v[0] for v in boxes)-grow, min(v[1] for v in boxes)-grow
    c, d = max(v[2] for v in boxes)+grow, max(v[3] for v in boxes)+grow
    step = max(1, grow, (c-a+grid)//grid, (d-b+grid)//grid)
    painted = set()
    for x, y, u, v in boxes:
        painted.update((i, j) for i in range((x-grow-a)//step, (u+grow-a)//step+1)
                       for j in range((y-grow-b)//step, (v+grow-b)//step+1))

    def meets(box):
        x, y, u, v = box
        return any((x-a)//step <= i <= (u-a)//step and (y-b)//step <= j <= (v-b)//step for i, j in painted)

    return meets


@pytest.mark.parametrize("boxes", [[], [[-2**31, -3, -2**31+5, 2]], [[1, 2, 5, 6]],
                                   [[1, 2, 5, 6], [1, 2, 5, 6], [40, 20, 48, 32]]])
@pytest.mark.parametrize("native", [False, True])
def test_painted_zone_queries_and_ring_selection(boxes, native):
    seeds = np.array(boxes, np.int64).reshape(-1, 4)
    zone = kernel.P7Zone(_pin(seeds) if native else seeds, 1, 4)
    also_boxes = [[-4, -4, 1, 1]]
    also = kernel.P7Zone(also_boxes, 0, 3)
    queries = np.array([[-2**31, 0, -2**31+1, 4], [1, 1, 3, 4], [12, 2, 13, 7], [40, 22, 42, 23]], np.int32)
    hit = np.array([_zone(boxes, 1, 4)(q) for q in queries.tolist()], bool)
    _equal(zone.meets(_pin(queries) if native else queries, _native=native), hit, native)
    hit |= [_zone(also_boxes, 0, 3)(q) for q in queries.tolist()]
    x, y, sizes = _rings(queries)
    x = x.astype(np.int32)
    args = tuple(map(_pin, (x, y, sizes))) if native else (x, y, sizes)
    got = zone.select(*args, also, _native=native)
    keep = np.repeat(hit, sizes)
    _equal(got, (x[keep], y[keep], sizes[hit]), native)


@pytest.mark.parametrize("sloped,vertices,hollow", [(True, 0, 0), (False, 3, 2), (False, 6, 1)])
def test_classified_boxes_winding_duplicates_and_limits(sloped, vertices, hollow):
    rings = [[(-2**31, -2**31), (-2**31, 2**31-1), (2**31-1, 2**31-1), (2**31-1, -2**31)],
             [(0, 0), (4, 2), (1, 8)], [(0, 0), (1, 8), (4, 2)]]
    xy = np.array([p for ring in rings for p in ring], np.int32)
    s = np.array(list(map(len, rings)), np.int16)
    args = sloped, vertices, hollow
    _equal(kernel.p7_classified_boxes(_pin(xy[:, 0]), _pin(xy[:, 1]), _pin(s), *args, _native=True),
           _classify(rings, *args), True)
    _equal(kernel.p7_classified_boxes([], [], [], *args), _classify([], *args))


@pytest.mark.parametrize("n", [0, 1, 5])
@pytest.mark.parametrize("native", [False, True])
def test_records_packing_concatenation_and_union(n, native):
    cols = [np.array([2, 1, 2, 2, 3], np.uint16)[:n], np.array([-4, 3, -4, 3, -1], np.int32)[:n]]
    args = list(map(_pin, cols)) if native else cols
    table = np.column_stack(cols).astype(np.int64)
    indices = {}
    for i, record in enumerate(zip(*cols)):
        indices.setdefault(record, i)
    _equal(kernel.p7_unique_records(iter(args), _native=native), np.array(list(indices.values()), np.int64), native)
    packed = kernel.p7_pack_columns(iter(args), _native=native)
    _equal(packed, table, native)
    for wide in (False, True):
        dtype = np.int64 if wide else np.int32
        _equal(kernel.p7_concat([packed, packed], 2, wide, _native=native),
               np.concatenate([table, table]).astype(dtype), native)
        _equal(kernel.p7_concat(iter(args), 0, wide, _native=native), np.concatenate(cols).astype(dtype), native)
    _equal(kernel.p7_constant(n, -2**40, _native=native), np.full(n, -2**40, np.int64), native)
    _equal(kernel.p7_union_rows(*args, _native=native), np.union1d(*cols).astype(np.int64), native)


@pytest.mark.parametrize("n", [0, 1, 5])
@pytest.mark.parametrize("native", [False, True])
def test_tile_pairs_origins_neighbors_and_growth(n, native):
    a = np.array([[-2**31, -3, 2**31-1, 2], [-1, 0, 3, 2], [0, 1, 6, 5],
                  [-1, 0, 3, 2], [4, 4, 8, 9]], np.int32)[:n]
    b = a[::-1].astype(np.int64) + 2**32
    tile = np.array([-1, -1, 3, 5], np.int16)
    args = tuple(map(_pin, (a, b, tile))) if native else (a, b, tile)
    keep, near, owned = [], [], set()
    for i, (x, y, u, v) in enumerate(a.tolist()):
        if 2*tile[0] <= _wrap(x+u) < 2*tile[2] and 2*tile[1] <= _wrap(y+v) < 2*tile[3]:
            keep.append(i)
        if x <= tile[2]+1 and u >= tile[0]-1 and y <= tile[3]+1 and v >= tile[1]-1:
            near.append(i)
        if tile[0] <= x < tile[2] and tile[1] <= y < tile[3]:
            owned.add((x, y, u, v))
    got = kernel.p7_owned_pairs(*args, _native=native)
    _equal(got, (a[keep].astype(np.int64), b[keep]), native)
    for wide in (False, True):
        ref = np.column_stack([a[keep], b[keep]]).T.astype(np.int64 if wide else np.int32)
        _equal(kernel.p7_pair_result(*got, wide, _native=native), ref, native)
    rows = np.arange(n, dtype=np.int32)[::-1].repeat(2)
    _equal(kernel.p7_near_boxes(args[0], _pin(rows) if native else rows, args[2], 1, _native=native),
           rows[np.isin(rows, near)].astype(np.int64), native)
    _equal(kernel.p7_owned_box_count(args[0], args[2]), len(owned))
    _equal(kernel.p7_grown_boxes(args[0], 2, _native=native), a.astype(np.int64)+[-2, -2, 2, 2], native)


@pytest.mark.parametrize("native", [False, True])
def test_cover_table_validation_and_signed_holes(native):
    x, y, sizes = _rings([[1, 2, 7, 8], [2, 3, 4, 5]])
    x[4:] = x[4:][::-1].copy()
    y[4:] = y[4:][::-1].copy()
    t = dict(x=x.astype(np.int32), y=y, starts=np.array([0, 4]), sizes=sizes.astype(np.uint32),
             cell=np.array([0, 0]), owner=np.array([-1, 0]))
    arg = {k: _pin(v) for k, v in t.items()} if native else t
    _equal(kernel.p7_signed_areas(arg), np.array([_area(r) for r in _parts(x, y, sizes)], np.int64))
    _refusal(ValueError, "cover table column counts differ", kernel.p7_signed_areas, dict(arg, cell=[0]))
    _refusal(KeyError, "'starts'", kernel.p7_signed_areas, dict(x=[0], y=[], sizes=[-1]))


def test_refusals_keep_first_conversion_and_shape_errors():
    _refusal(ValueError, "column count must be nonnegative", kernel.p7_constant, -1, 4)
    _refusal(ValueError, "hier boxes must have four columns", kernel.P7Zone, [1], -1, 0)
    _refusal(ValueError, "painted zone: invalid count, margin or grid side", kernel.P7Zone, [[4, 4, 1, 1]], -1, 0)
    _refusal(ValueError, "painted zone: reversed box", kernel.P7Zone, [[4, 4, 1, 1]], 0, 2)
    z = kernel.P7Zone(np.empty((0, 4)), 0, 2)
    _refusal(ValueError, "ring x/y counts differ", z.select, [1], [], [-1])
    _refusal(ValueError, "hier column must be one-dimensional", kernel.p7_classified_boxes, [1], [], [[-1]])
    for fn, no_cols, different in ((kernel.p7_pack_columns, "column packing needs columns", "packed column counts differ"),
                                   (kernel.p7_unique_records, "placement records need columns", "placement record column counts differ")):
        _refusal(ValueError, no_cols, fn, [])
        _refusal(ValueError, different, fn, [[1], []])
        _refusal(ValueError, "hier column must be one-dimensional", fn, [[1], [], [[7]]])
    _refusal(ValueError, "column width must be nonnegative", kernel.p7_concat, [[["bad"]]], -1)
    _refusal(ValueError, "concatenated column dimensions differ", kernel.p7_concat, [[1], ["bad"]], 4)
    _refusal(ValueError, "pair rows or tile dimensions differ", kernel.p7_owned_pairs, [[0]*4], np.empty((0, 4)), [])
    _refusal(ValueError, "pair row counts differ", kernel.p7_pair_result, [[0]*4], np.empty((0, 4)))
    _refusal(ValueError, "tile must have four coordinates", kernel.p7_near_boxes, [[0]*4], [-1], [], 1)
    _refusal(IndexError, "near boxes: row outside table", kernel.p7_near_boxes, [[0]*4], [-1], [0]*4, 1)


def test_complete_pinned_handoff_without_array_materialization(monkeypatch):
    boxes = [[1, 2, 5, 6], [1, 2, 5, 6], [-8, 1, -3, 7]]
    audit, consumer = _audit(boxes)
    pins = [_pin(col) for col in np.asarray(boxes, np.int32).T]
    angles = {k: _pin(a) for k, a in dict(cell=[0, 1], angle=[0., -45.], mag=[1., 0.5], mirror=[0, 1]).items()}

    def unexpected(*args, **kwargs):
        raise AssertionError("intermediate column was exported")

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", unexpected)
        patch.setattr(np, "ascontiguousarray", unexpected)
        packed = kernel.p7_pack_columns(pins, _native=True)
        zone = kernel.P7Zone(packed, 0, 10)
        x, y, sizes = kernel.p7_box_rings(packed, _native=True)
        bounds = kernel.p7_ring_boxes(x, y, sizes, _native=True)
        chosen = kernel.p7_choose(consumer.clean(_native=True), zone.meets(bounds, _native=True), _native=True)
        flags = kernel.p7_constant(len(chosen), 2, _native=True)
        kept, flat = consumer.join_flags(chosen, [flags], _native=True)
        widths, heights = consumer.measures(chosen, _native=True)
        variants = kernel.p7_variants(angles, 2, _native=True)
    del audit, consumer, angles, zone, pins, packed, bounds
    _equal(kept, np.ones(3, bool), True)
    _equal(flat, np.zeros(3, bool), True)
    _equal((widths, heights), (np.array([4, 4, 5], np.int64), np.array([4, 4, 6], np.int64)), True)
    _equal(variants["angle"], np.array([-45.]), True)


def test_saved_table_uses_live_borrowed_words_and_owned_conversions():
    x = np.ndarray(4, np.int64, buffer=bytearray(33), offset=1)
    x[:] = [0, 0, 0, 0]
    y = np.array([0, 3, 3, 0], np.int16)
    coords = dict(x=x, y=y, sizes=[4], starts=[0], cell=[0], owner=[-1])
    table = kernel._P7Table(coords)
    y[:] = 0  # the original int16 field was converted when the table was admitted
    coords.clear()

    class Weights:
        def __array__(self, dtype=None, copy=None):
            x[:] = [0, 0, 4, 4]
            return np.array([1], dtype=dtype)

    assert kernel.p7_has_placed_area(table, Weights())
    _equal(kernel.p7_signed_areas(table), np.array([-24], np.int64))
    x[:] = 0
    _equal(kernel.p7_signed_areas(table), np.zeros(1, np.int64))


@pytest.mark.parametrize("command", [kernel.p7_unique_records, kernel.p7_pack_columns])
def test_later_field_converter_changes_an_earlier_buffer_shape(command):
    first = np.arange(4, dtype=np.int64)

    def fields():
        yield first
        set_header(first, shape=(2, 2))
        yield np.zeros(4, np.int64)

    _refusal(ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)", command, fields())


def test_retained_native_table_after_core_release(tmp_path):
    from test_py2cpp_full_f0 import _open

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    layout.read_layer(2)
    x, y, s = [np.array(col) for col in (layer.x, layer.y, layer.sizes)]
    fields = {k: layout._column_token(1, 0, k) for k in ("x", "y", "sizes")}
    fields.update(starts=kernel.p7_starts(fields["sizes"], _native=True),
                  cell=kernel.p7_constant(len(s), 0, _native=True), owner=kernel.p7_constant(len(s), -1, _native=True))
    table = kernel._P7Table(fields)
    assert layout._forget(1, 0, "polygon")
    del fields, layer, layout
    _equal(kernel.p7_signed_areas(table), np.asarray([_area(r) for r in _parts(x, y, s)], np.int64))
