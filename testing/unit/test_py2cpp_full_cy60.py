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
"""Cover tables, cell cut ownership and whole-column relation decisions."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy57 import _equal, _pin, _refusal
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _table(boxes, cells, dtype):
    bounds = np.asarray(boxes, dtype).reshape(-1, 4)
    return dict(x=bounds[:, [0, 0, 2, 2]].ravel(), y=bounds[:, [1, 3, 3, 1]].ravel(),
                sizes=np.full(len(cells), 4, np.int64), starts=np.arange(len(cells), dtype=np.int64)*4,
                cell=np.asarray(cells, np.int64), owner=np.asarray(cells, np.int64)+17)


def _inputs(table, native):
    return {k: _pin(v) for k, v in table.items()} if native else table


def _areas(table):
    result = []
    for start, size in zip(table["starts"], table["sizes"]):
        x = table["x"][start:start+size].astype(np.int64)
        y = table["y"][start:start+size].astype(np.int64)
        result.append((x*np.roll(y, -1) - y*np.roll(x, -1)).sum(dtype=np.int64))
    return np.asarray(result, dtype=np.int64)


def _relations(columns):
    def union(row):
        if not any(row):
            return 0
        if 1 in row:
            return 1
        return 2 if all(b in (0, 2) for b in row) else 4

    return np.array([union(row) for row in zip(*columns)], dtype=np.uint8)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("n", [0, 1, 256])
def test_relation_bytes_and_stable_row_selection(n, native):
    columns = np.vstack((np.arange(n, dtype=np.uint8), np.arange(n, dtype=np.uint8) % 7))
    inputs = [_pin(c) for c in columns] if native else columns
    expected = _relations(columns)
    bits = kernel.p7_relation_union(iter(inputs), _native=native)
    _equal(bits, expected, native)
    _equal(kernel.p7_byte_column(n, 255, _native=native), np.full(n, 255, np.uint8), native)
    ids = np.array([0, n-1, 0] if n else [], np.int64)
    rows = _pin(ids) if native else ids
    _equal(kernel.p7_bit_rows(bits, 4, _native=native), np.flatnonzero(expected == 4), native)
    assert kernel.p7_all_outside(bits, rows) == np.isin(expected[ids], [0, 2]).all()
    marked = expected.copy()
    marked[ids] = 1
    _equal(kernel.p7_covered_bits(bits, rows, _native=native), marked, native)
    _equal(bits, expected, native)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_saved_area_bounds_and_share(native, dtype):
    limits = np.iinfo(np.int32)
    boxes = np.array([[limits.min, limits.min, limits.max, limits.max], [0, 0, 4, 3]], dtype)
    fields = _table(boxes, [1, 0], dtype)
    fields["y"] = fields["y"].astype(np.int64)
    fields["x"][4:] = fields["x"][4:][::-1]
    expected = _areas(fields)
    table = kernel._P7Table(_inputs(fields, native))
    _equal(kernel.p7_signed_areas(table, _native=native), expected, native)
    convert = _pin if native else np.asarray
    weights = np.array([0, 3], np.int16)
    assert kernel.p7_has_placed_area(table, convert(weights)) == np.any((weights[fields["cell"]] > 0) & (expected != 0))
    ids = np.array([1, 1, 0], np.int64)
    projected = weights[fields["cell"]]
    for share in (0., 0.5, 1.):
        assert kernel.p7_flat_share_exceeded(convert(weights), convert(fields["cell"]), convert(ids), share) == (
            projected[ids].sum() > projected.sum()*share)
    queries = boxes[ids].copy()
    for shrink in (0, 1, -1):
        queries[0, 0] = shrink
        own = boxes[ids]
        fits = np.all(queries[:, :2] >= own[:, :2]) and np.all(queries[:, 2:] <= own[:, 2:])
        assert kernel.p7_boxes_contained(convert(queries), convert(boxes), convert(ids)) == fits


@pytest.mark.parametrize("x", [[], [2**31-1], [-2**31], [-2**63], [2**32]])
def test_stream_width_matches_modular_absolute_value(x):
    x = np.array(x, np.int64)
    y = np.zeros_like(x)
    for wide in (False, True):
        assert kernel.p7_stream_needs_wide(_pin(x), _pin(y), wide) == (
            not wide and np.any(np.abs(x) > np.iinfo(np.int32).max))


def _check_rectangles(result, expected, native):
    """Compare row order, winding, attributes and every edge up to the first corner."""
    if native:
        result = {k: v.export() for k, v in result.items()}
    assert list(result) == list(expected)
    for k in ("sizes", "starts", "cell", "owner"):
        _equal(result[k], expected[k])
    assert result["x"].dtype == expected["x"].dtype and result["y"].dtype == expected["y"].dtype
    for start in expected["starts"]:
        actual = np.stack((result["x"], result["y"]), axis=1)[start:start+4]
        corners = np.stack((expected["x"], expected["y"]), axis=1)[start:start+4]
        assert any(np.array_equal(np.roll(actual, i, axis=0), corners) for i in range(4))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("op", ["and", "not"])
def test_cell_cut_groups_queries_and_resolution(native, op):
    # Cell 1 has a strictly interior cutter (a hole), 2 is covered, 3 is cut at x=5.
    cells, side = [3, 1, 2, 0], 10
    table = _table([[0, 0, side, side]]*4, cells, np.int32)
    partner = _table([[2, 2, 4, 4], [-1, -1, 11, 11], [5, -1, 11, 11]], [1, 2, 3], np.int64)
    ids = [0, 2, 1, 0, 3]
    cuts = kernel.P7CellCuts(0, _inputs(table, native), _pin(ids) if native else ids, _inputs(partner, native),
                             op, _native=native)
    assert len(cuts) == 3
    covered = [r for r in ids if cells[r] == 2]
    partial = [r for r in ids if cells[r] == 3]
    _equal(cuts.covered(), np.asarray(covered, np.int64), native)
    _equal(cuts.of_row, np.asarray(partial, np.int64), native)
    _check_rectangles(cuts.queries, _table([[0, 0, 5, side]]*len(partial), [3]*len(partial), np.int32), native)
    for flags in ([2, 0], [2, 4]):
        failed = {r for r, flag in zip(partial, flags) if flag & 5}
        done = set(partial + covered) - failed
        pieces, flat = cuts.resolve(_pin(flags) if native else flags)
        _equal(flat, np.array(sorted(set(ids)-done), np.int64), native)
        kept = covered if op == "and" else []
        boxes = [[0, 0, side, side]]*len(kept)
        piece = [5, 0, side, side] if op == "and" else [0, 0, 5, side]
        rows = kept + [r for r in partial if r in done]
        boxes += [piece]*(len(rows)-len(kept))
        _check_rectangles(pieces, _table(boxes, [cells[r] for r in rows], np.int32), native)
    saved = cuts.queries
    assert saved is cuts.queries
    del cuts
    _check_rectangles(saved, _table([[0, 0, 5, side]]*2, [3, 3], np.int32), native)


def test_empty_and_first_refusals():
    empty = _table([], [], np.int32)
    cuts = kernel.P7CellCuts(0, empty, [], empty, "and", _native=True)
    pieces, flat = cuts.resolve([])
    assert pieces is None
    _equal(flat, np.empty(0, np.int64), True)
    _check_rectangles(cuts.queries, empty, True)
    _refusal(ValueError, "cell boolean must be and or not", kernel.P7CellCuts, 0, {}, [[1]], {}, "bad")
    _refusal(KeyError, "'x'", kernel.P7CellCuts, 0, {}, [[1]], {}, "and")
    _refusal(ValueError, "cover pieces: bit count differs", cuts.resolve, [0])
    _refusal(ValueError, "cover table column counts differ", kernel._P7Table, dict(empty, cell=[0]))
    _refusal(ValueError, "cover relation needs columns", kernel.p7_relation_union, [])
    _refusal(ValueError, "cover relation column counts differ", kernel.p7_relation_union, [[1], []])
    _refusal(ValueError, "hier mask must be one-dimensional", kernel.p7_relation_union, [[1], [], [[2]]])
    _refusal(ValueError, "cover column: negative count", kernel.p7_byte_column, -1, 0)
    _refusal(ValueError, "hier boxes must have four columns", kernel.p7_boxes_contained, [[1]], [], [[1]])
    _refusal(ValueError, "ring x/y counts differ", kernel.p7_stream_needs_wide, [], [1], True)
    for call in (kernel.p7_all_outside, kernel.p7_covered_bits):
        _refusal(IndexError, "cover row outside table", call, [], [0])
    _refusal(IndexError, "cover row outside table", kernel.p7_flat_share_exceeded, [], [0], [-1], 1.)


def test_late_relation_converter_and_table_validation_order():
    first = np.array([2, 0], np.uint8)

    def columns():
        yield first
        set_header(first, shape=(1, 2))
        yield np.zeros(2, np.uint8)

    _refusal(ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)",
             kernel.p7_relation_union, columns())
    table = _table([[0, 0, 2, 2]], [2], np.int64)
    table["starts"][0] = 1
    _refusal(ValueError, "cover table: noncontiguous starts", kernel.p7_signed_areas, table)
    _refusal(IndexError, "cover row outside table", kernel.p7_has_placed_area, table, [1])


def test_cover_to_frame_handoff_without_array_exports(monkeypatch):
    source = _table([[0, 0, 10, 10]], [1], np.int32)
    partner = _table([[5, -1, 11, 11]], [1], np.int64)
    mine, other, ids = _inputs(source, True), _inputs(partner, True), _pin([0])

    def unexpected(*args, **kwargs):
        raise AssertionError("native columns were exported")

    with monkeypatch.context() as guard:
        guard.setattr(np, "asarray", unexpected)
        guard.setattr(np, "ascontiguousarray", unexpected)
        cuts = kernel.P7CellCuts(0, mine, ids, other, "not", _native=True)
        q = cuts.queries
        table = kernel._P7Table(q)
        bits = kernel.p7_byte_column(len(q["sizes"]), 2, _native=True)
        pieces, flat = cuts.resolve(kernel.p7_relation_union([bits, bits], _native=True))
        ccw = kernel.p7_counter_clockwise(*(pieces[k] for k in ("x", "y", "starts", "sizes")), _native=True)
        area = kernel.p7_signed_areas(table, _native=True)
    del cuts, q, mine, other, table
    _equal(area, np.array([-100], np.int64), True)
    _equal(flat, np.empty(0, np.int64), True)
    _equal(ccw, np.zeros(1, np.uint8), True)
