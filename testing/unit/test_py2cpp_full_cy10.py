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
"""Outside witnesses, child contexts, ring overlap and matrix export contracts."""

import math
import pickle

import numpy as np
import pytest

from davinci import _core, _kernel
from test_py2cpp_full_cy09 import boxes, compose, hierarchy, ids, inverse, match, overlaps, placed, transform

pytestmark = pytest.mark.host


def region_columns(rows, dtype):
    data = list(zip(*rows)) if rows else [()] * 6
    return tuple(np.array(col, np.int64 if k < 3 else dtype) for k, col in enumerate(data[:5])) + (
        boxes(data[5], dtype),)


def distinct(rows):
    first = {}
    for row in rows:
        first.setdefault(row[:5], row)
    return [first[key] for key in sorted(first)]


def outside_reference(qe, hits, outlines):
    rows = []
    for qid, row, cls, dx, dy in zip(*hits):
        t = tuple(map(int, (cls, dx, dy)))
        b = [column[row] for column in outlines]
        rows.append((int(qe[qid]), int(row), *t, placed(t, b)))
    return distinct(rows)


def context_reference(h, levels, outside, qe, questions):
    children = []

    def carry(e, row, t, b):
        inv = inverse(transform(h, e))
        return (int(h["child"][e]), row, *compose(inv, t), placed(inv, b))

    for e, row, cls, x, y, b in outside:
        children.append(carry(e, row, (cls, x, y), b))
    children = distinct(children)
    for level in range(1, h["depth"]):
        fresh = []
        for e, question in zip(qe, zip(*questions)):
            if levels[h["child"][e]] == level:
                for cell, row, cls, x, y, b in children:
                    if h["parent"][e] == cell and overlaps(question, b):
                        fresh.append(carry(e, row, (cls, x, y), b))
        children.extend(distinct(fresh))
    return children


def region_match(actual, expected):
    assert type(actual) is tuple and type(actual[5]) is list
    match(actual[:5], expected[:5])
    match(actual[5], expected[5])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("n", [0, 1, 10])
def test_outside_and_propagated_contexts(dtype, n):
    h = hierarchy(dtype, [(0, 1, 3, 8, 1, 0), (0, 1, 0, 9, -7, 0), (1, 2, 7, -4, 2, 1)], 4, 3)
    qe = ids(1, 0, 1)
    rb = boxes([(0, -3, 8, 12), (-1, 4, 7, 16)], dtype)
    rows = [(2, 0, 6, -3, 0), (1, 1, 3, 5, -1), (1, 1, 3, 5, -1),
            (0, 0, 0, 2, -4), (1, 1, 3, -9, 8), (0, 0, 7, 2, -4)]
    rows = (rows * 2)[:n]
    hits = [np.array(col, dtype=np.int64 if k < 3 else dtype)
            for k, col in enumerate(zip(*rows) if rows else [()] * 5)]
    expected = outside_reference(qe, hits, rb)
    actual = _core.lift_outside(qe, *hits, rb)
    region_match(actual, region_columns(expected, dtype))
    questions = boxes([(-100, -100, 100, 100), (300, 300, 400, 400), (-100, -100, 100, 100)], dtype)
    levels, placements = ids(0, 1, 2, 0), ids(2, 1, 2)
    result = _core.lift_contexts(h, levels, *actual, placements, questions, 2)
    children = context_reference(h, levels, expected, placements, questions)
    region_match(result, region_columns(children, dtype))
    if expected:
        sibling = actual[-1][1]
        actual[-1][0][0] = 123
        del actual
        region_match(result, region_columns(children, dtype))
        np.testing.assert_array_equal(sibling, region_columns(expected, dtype)[-1][1])


def touched_reference(rings, cells, context_cells, extents):
    touched = []
    for ring, cell in zip(rings, cells):
        if ring:
            x, y = zip(*ring)
            b = (min(x), min(y), max(x), max(y))
            touched.append(any(c == cell and overlaps(b, ext) for c, ext in zip(context_cells, zip(*extents))))
        else:
            touched.append(False)
    return np.array(touched, dtype=bool)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_touched_with_holes_empty_ring_and_contact(dtype):
    limit = np.iinfo(np.int32).max
    shell = [(0, 0), (0, 10), (10, 10), (10, 0)]
    hole = [(1, 1), (8, 1), (8, 8), (1, 8)]
    far = [(limit - 3, -1), (limit, -1), (limit, 1)]
    rings = [shell, hole, [], shell, far]
    x, y = (np.array(col, dtype=dtype) for col in zip(*(p for ring in rings for p in ring)))
    sizes, cells = ids(*map(len, rings)), ids(0, 0, 0, 1, 2)
    cx = ids(0, 0, 1, 2)
    bounds = boxes([(0, 0, 1, 1), (0, 0, 1, 1), (10, 0, 11, 1), (limit - 1, 0, limit, 2)], dtype)
    expected = touched_reference(rings, cells, cx, bounds)
    match([_core.lift_touched(x, y, sizes, cells, cx, bounds, 3)], [expected])
    match([_core.lift_touched(x[:0], y[:0], ids(), ids(), ids(), boxes([], dtype), 0)], [expected[:0]])


def test_box_owner_exports_four_fresh_writable_columns():
    owner = _core._OwnedBox64()
    a, b = owner.arrays(), owner.arrays()
    assert type(a) is list and type(b) is list
    match(a, [np.empty(0, np.int64) for _ in range(4)])
    assert all(x is not y and x.flags.writeable and x.flags.owndata for x, y in zip(a, b))
    with pytest.raises(TypeError):
        pickle.dumps(owner)
    del owner
    match(pickle.loads(pickle.dumps(a)), b)


def linear_reference(angles, mags, mirrors):
    rows = []
    angle = np.ascontiguousarray(angles, dtype=np.float64)
    mag = np.ascontiguousarray(mags, dtype=np.float64)
    mirror = np.ascontiguousarray(mirrors, dtype=np.uint8)
    for degrees, m, flip in zip(angle, mag, mirror):
        rad = float(degrees) * (math.pi / 180)
        c, s = math.cos(rad) * m, math.sin(rad) * m
        sign = -1 if flip else 1
        rows.append((c, -s * sign, s, c * sign))
    return tuple(np.asarray(col, dtype=np.float64) for col in (zip(*rows) if rows else [()] * 4))


@pytest.mark.parametrize("angle,mag,mirror", [([], [], []), (0, 0.0, True),
                         (np.array([90, -7, -7, 2**31 - 1], np.int32)[::-1],
                          np.array([1, 0.75, 1.5, -0.0], dtype=">f8"), [0, 2, False, 1])])
def test_linear_entries_and_handles(angle, mag, mirror):
    expected = linear_reference(angle, mag, mirror)
    actual = _core.linear_entries(angle, mag, mirror)
    assert type(actual) is tuple
    match(actual, expected)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(actual, expected))
    pins = [_kernel.facade_column(np.ascontiguousarray(col), dtype, _native=True)
            for col, dtype in zip((angle, np.asarray(mag, dtype=np.float64), mirror),
                                  ("float64", "float64", "uint8"))]
    out = _core._linear_entry_handles(*pins)
    del pins
    match([pin.export() for pin in out], expected)


def test_variant_builder_returns_arrays_from_compact_native_entries():
    from davinci._port_p7_cmds import variant_matrix

    ct = {"cell": ids(0, 1, 0, 1), "angle": np.array([0., 27., -45., 90.]),
          "mag": np.array([1., 0.75, 1., 1.]), "mirror": np.array([False, True, True, False])}
    info, matrix = variant_matrix(ct, 2)
    selected = ids(1, 2)
    expected = linear_reference(ct["angle"][selected], ct["mag"][selected], ct["mirror"][selected])
    match([matrix[k] for k in "abcd"], expected)
    match([info["nvid"]], [selected])
    assert all(isinstance(col, np.ndarray) for col in info.values())
    assert info["nvid"] is matrix["nvid"]


@pytest.mark.parametrize("angle", [0.0, 37.0])
def test_deep_box_matrix_handoff(tmp_path, angle):
    import _gdsgen as gds
    from davinci.layout import Layout

    ring = [(-3, -1), (-3, 8), (7, 8), (7, -1)]
    leaf = gds.structure("LEAF", gds.boundary(1, 0, ring))
    root = gds.structure("TOP", gds.sref("LEAF", 12, 9, angle=angle, reflect=True))
    path = tmp_path / "matrix.gds"
    path.write_bytes(gds.library(leaf + root))
    layout = Layout(path)
    layer = layout.read_layer(1)
    ct = layout.cell_trans_columns()
    top = layout.cells.names.index("TOP")
    v = int(np.flatnonzero((ct["cell"] == top) & (ct["angle"] == 0) & ~ct["mirror"])[0])
    a, b, c, d = [col.item() for col in linear_reference([angle], [1.0], [True])]
    xx, yy = zip(*[(a * x + b * y + 12, c * x + d * y + 9) for x, y in ring])
    want = (math.floor(min(xx)), math.floor(min(yy)), math.ceil(max(xx)), math.ceil(max(yy)))
    deep = layer.deep_bbox_array
    assert deep.of(v) == want
    assert deep.x_ll.dtype == np.int32 and deep.has.dtype == np.bool_


def test_linear_refusals_in_order():
    for args, message in [
        (([1], [1, 2], [0]), "linear_entries: angle, mag and mirror differ in length"),
        (([[1]], ["bad"], [0]), "Buffer has wrong number of dimensions (expected 1, got 2)"),
        (([1], [1, 2], [[0]]), "Buffer has wrong number of dimensions (expected 1, got 2)"),
    ]:
        with pytest.raises(ValueError) as got:
            _core.linear_entries(*args)
        assert str(got.value) == message


def test_region_buffer_error_order():
    b = boxes([], np.int32)
    rank = ids().reshape(0, 1)
    invalid = object()
    for call in (lambda: _core.lift_outside(rank, invalid, invalid, invalid, invalid, invalid, b),
                 lambda: _core.lift_contexts({}, rank, invalid, invalid, invalid, invalid, invalid, b, ids(), b, 1),
                 lambda: _core.lift_touched(b[0], invalid, rank, invalid, ids(), b, 0)):
        with pytest.raises(ValueError) as got:
            call()
        assert str(got.value) == "Buffer has wrong number of dimensions (expected 1, got 2)"
    with pytest.raises(ValueError) as got:
        _core.lift_outside(ids(), ids(), ids(), ids(), np.empty(0, np.float64), invalid, b)
    assert str(got.value) == "Buffer dtype mismatch, expected 'const int32_t' but got 'double'"
