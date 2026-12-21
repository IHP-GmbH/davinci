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
"""Bulk polygon and edge report writes compared with a row model of the column contract."""

import xml.etree.ElementTree as ET
from decimal import Decimal

import numpy as np
import pytest

from davinci import _core
from davinci.settings import settings
from davinci.writer.notes import PackedNotes, pack_lists
from test_py2cpp_full_cy05 import design

pytestmark = pytest.mark.host

CLOSED = "lyrdb: cannot add a layer after save() -- the report is closed"
OUT_OF_BOUNDS = "Out of bounds on buffer access (axis 0)"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def micron(value):
    """Return a database-unit value as the shortest exact micron text (dbu 1000)."""
    return format(Decimal(int(value)).scaleb(-3).normalize(), "f")


def fixed(value):
    """Polygon vertices print with three fixed decimals (dbu 1000)."""
    return format(Decimal(int(value)).scaleb(-3), ".3f")


def polygon_text(ring_off, vert_off, xs, ys, row):
    """Model one polygon item: rings joined by '/', vertices by ';'."""
    rings = range(int(ring_off[row]), int(ring_off[row + 1]))
    parts = []
    for ring in rings:
        span = range(int(vert_off[ring]), int(vert_off[ring + 1]))
        parts.append(";".join(f"{fixed(xs[v])},{fixed(ys[v])}" for v in span))
    return "polygon: (" + "/".join(parts) + ")"


def edge_text(columns, row):
    x1, y1, x2, y2 = (micron(c[row]) for c in columns)
    return f"edge: ({x1},{y1};{x2},{y2})"


def saved_items(path):
    """Read a saved report as (category, cell, [value texts]) per item, in file order."""
    items = ET.parse(path).getroot().findall("./items/item")
    return [(i.findtext("category"), i.findtext("cell"), [v.text for v in i.findall("./values/value")])
            for i in items]


def written(tmp_path, core, call, name="out.lyrdb"):
    path = tmp_path / name
    report = _core.Report(path, core, "title", 1)
    count = call(report)
    report.save()
    return count, path


def square(x0, y0, side, dtype=np.int32):
    xs = np.array([x0, x0 + side, x0 + side, x0], dtype=dtype)
    ys = np.array([y0, y0, y0 + side, y0 + side], dtype=dtype)
    return xs, ys


def polygon_columns(count, dtype=np.int32, holes=False):
    """Squares, each with an optional inner ring, as cells, ring_off, vert_off, xs, ys."""
    xs, ys, vert, ring, cells = [], [], [0], [0], []
    for i in range(count):
        for k in range(2 if holes else 1):
            px, py = square(10 * i + k, k, 100 - 2 * k, dtype)
            xs.extend(px)
            ys.extend(py)
            vert.append(len(xs))
        ring.append(len(vert) - 1)
        cells.append(i % 2)
    return (np.array(cells, np.uint32), np.array(ring, np.uint64), np.array(vert, np.uint64),
            np.array(xs, dtype), np.array(ys, dtype))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("holes", [False, True])
def test_polygon_items_text_cells_and_order(tmp_path, dtype, holes):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(5, dtype, holes)
    names = core.cells.names
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays("AB", "d", cells, ring, vert, xs, ys))
    assert count == 5
    items = saved_items(path)
    assert [(c, n) for c, n, _ in items] == [("AB", names[int(c)]) for c in cells]
    assert [v[0] for _, _, v in items] == [polygon_text(ring, vert, xs, ys, i) for i in range(5)]


def test_wide_limits_empty_and_zero_vertex_rows(tmp_path):
    core = design(tmp_path)
    limit = np.iinfo(np.int64)
    xs = np.array([limit.min, limit.max, 0], np.int64)
    ys = np.array([limit.max, limit.min, 1], np.int64)
    args = (np.array([1], np.uint32), np.array([0, 1], np.uint64), np.array([0, 3], np.uint64), xs, ys)
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays("wide", None, *args))
    assert count == 1
    assert saved_items(path)[0][2] == [polygon_text(args[1], args[2], xs, ys, 0)]
    empty = (np.empty(0, np.uint32), np.array([0], np.uint64), np.array([0], np.uint64),
             np.empty(0, np.int32), np.empty(0, np.int32))
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays("none", "declared", *empty), "e.lyrdb")
    assert count == 0 and saved_items(path) == []
    assert "none" in path.read_text()
    # A polygon with no rings writes an empty outline.
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays(
        "norings", "", np.zeros(1, np.uint32), np.array([0, 0], np.uint64), np.array([0], np.uint64),
        np.empty(0, np.int32), np.empty(0, np.int32)), "n.lyrdb")
    assert count == 1 and saved_items(path)[0][2] == ["polygon: ()"]


def test_extra_trailing_vertices_are_ignored(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(2)
    xs, ys = np.append(xs, [7, 8]), np.append(ys, [7, 8])
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays("A", "", cells, ring, vert, xs, ys))
    assert count == 2
    assert saved_items(path)[1][2] == [polygon_text(ring, vert, xs, ys, 1)]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_edge_items_widths_and_cells(tmp_path, dtype):
    core = design(tmp_path)
    limit = np.iinfo(dtype)
    columns = tuple(np.array(v, dtype) for v in ([limit.min, 0, 5, 1010], [3, limit.max, -2, 7],
                                                 [0, 1, 2, 3], [limit.max, limit.min, 9, -1010]))
    cells = np.array([1, 0, 1, 1], np.int64)
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_arrays("E", "d", cells, *columns))
    assert count == 4
    items = saved_items(path)
    assert [(n, v) for _, n, v in items] == [(core.cells.names[int(c)], [edge_text(columns, i)])
                                             for i, c in enumerate(cells)]


def test_edge_empty_and_array_like_inputs(tmp_path):
    core = design(tmp_path)
    nothing = [np.empty(0, np.int32)] * 4
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_arrays("E", "", np.empty(0, np.uint32), *nothing))
    assert count == 0 and saved_items(path) == []
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_arrays(
        "E", "", [0, 1], [1, 2], [3, 4], [5, 6], [7, 8]), "list.lyrdb")
    assert count == 2
    assert saved_items(path)[1][2] == ["edge: (0.002,0.004;0.006,0.008)"]


def test_notes_lists_packed_and_count_error(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(3)
    notes = [["a'&", "é"], [], ["last"]]
    results = []
    for given in (notes, pack_lists(notes)):
        _, path = written(tmp_path, core, lambda r: r.add_output_arrays(
            "A", "", cells, ring, vert, xs, ys, notes=given), f"n{len(results)}.lyrdb")
        results.append(path.read_bytes())
    assert results[0] == results[1]
    assert [len(v) for _, _, v in saved_items(tmp_path / "n0.lyrdb")] == [3, 1, 2]
    columns = tuple(np.arange(3, dtype=np.int32) for _ in range(4))
    _, path = written(tmp_path, core, lambda r: r.add_output_edge_arrays(
        "E", "", cells, *columns, notes=notes), "en.lyrdb")
    assert [len(v) for _, _, v in saved_items(path)] == [3, 1, 2]
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(ValueError) as caught:
        report.add_output_arrays("A", "", cells, ring, vert, xs, ys, notes=[["x"]])
    assert str(caught.value) == "notes describe 1 items, but 3 are written"
    with pytest.raises(ValueError) as caught:
        report.add_output_edge_arrays("E", "", cells, *columns, notes=[["x"]] * 4)
    assert str(caught.value) == "notes describe 4 items, but 3 are written"


def hand_notes(kind=None, note_off=(0, 1), text=(120,)):
    return PackedNotes(np.array(text, np.uint8), np.array(note_off, np.uint64), np.array([0, 1], np.uint64),
                       None if kind is None else np.asarray(kind, np.uint8))


def test_hand_built_notes_with_empty_or_missing_columns(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(1)
    columns = tuple(np.arange(1, dtype=np.int32) for _ in range(4))
    for call, args in ((lambda r, n: r.add_output_arrays("A", "", cells, ring, vert, xs, ys, notes=n), ()),
                       (lambda r, n: r.add_output_edge_arrays("A", "", cells, *columns, notes=n), ())):
        outputs = []
        for index, kind in enumerate((None, np.empty(0, np.uint8))):
            _, path = written(tmp_path, core, lambda r: call(r, hand_notes(kind)), f"kind{index}{len(outputs)}.lyrdb")
            outputs.append(path.read_bytes())
        assert outputs[0] == outputs[1]
        report = _core.Report(tmp_path / "missing.lyrdb", core, "t", 1)
        with pytest.raises(IndexError) as caught:
            call(report, hand_notes(note_off=(), text=()))
        assert str(caught.value) == OUT_OF_BOUNDS


def test_two_dimensional_note_columns_are_refused_like_buffers(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(1)
    flat = PackedNotes(np.array([120], np.uint8), np.array([0, 1], np.uint64), np.array([0, 1], np.uint64))
    flat._text = np.array([[120]], np.uint8)
    report = _core.Report(tmp_path / "two.lyrdb", core, "t", 1)
    with pytest.raises(ValueError) as caught:
        report.add_output_arrays("A", "", cells, ring, vert, xs, ys, notes=flat)
    assert str(caught.value) == "Buffer has wrong number of dimensions (expected 1, got 2)"


def test_category_and_description_conversion(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(1)
    count, path = written(tmp_path, core, lambda r: r.add_output_arrays(12, 0, cells, ring, vert, xs, ys))
    assert count == 1
    assert "12" in saved_items(path)[0][0]


def base_polygon_refusal(cell_ids, ring_off, vert_off, xs, ys, notes=None):
    """The 67173255 body's refusals for polygon columns, in its order."""
    cells = np.ascontiguousarray(cell_ids, dtype=np.uint32)
    roff = np.ascontiguousarray(ring_off, dtype=np.uint64)
    voff = np.ascontiguousarray(vert_off, dtype=np.uint64)
    xa, ya = np.ascontiguousarray(xs), np.ascontiguousarray(ys)
    both = [xa.dtype == t and ya.dtype == t for t in (np.int32, np.int64)]
    if not any(both):
        return TypeError, "xs/ys must both be int32 or both int64"
    if roff.shape[0] != cells.shape[0] + 1:
        return ValueError, "ring_off must have n_poly + 1 entries"
    for column in (cells, roff, voff, xa, ya):
        if column.ndim != 1:
            return ValueError, f"Buffer has wrong number of dimensions (expected 1, got {column.ndim})"
    if notes is not None and len(notes) != cells.shape[0]:
        return ValueError, f"notes describe {len(notes)} items, but {cells.shape[0]} are written"
    if voff.shape[0] == 0:
        return IndexError, OUT_OF_BOUNDS
    return None


def base_edge_refusal(cell_ids, x1, y1, x2, y2, notes=None):
    """The 67173255 body's refusals for edge columns, in its order."""
    cells = np.asarray(cell_ids)
    if cells.ndim != 1 or cells.dtype.kind not in "iu":
        return TypeError, "edge cell ids must be a one-dimensional integer column"
    cols = [np.ascontiguousarray(np.asarray(c)) for c in (x1, y1, x2, y2)]
    if any(c.ndim != 1 or c.shape[0] != cells.shape[0] for c in cols):
        return ValueError, "edge report columns must be equal one-dimensional arrays"
    if not any(all(c.dtype == t for c in cols) for t in (np.int32, np.int64)):
        return TypeError, "edge coordinates must share int32 or int64 width"
    if notes is not None and len(notes) != cells.shape[0]:
        return ValueError, f"notes describe {len(notes)} items, but {cells.shape[0]} are written"
    return None


def good():
    return polygon_columns(2)


def bad_polygon_cases():
    c, r, v, x, y = good()
    big = np.array([[1, 2], [3, 4]], np.int32)
    yield "mixed", (c, r, v, x, y.astype(np.int64))
    yield "float", (c, r, v, x.astype(np.float64), y.astype(np.float64))
    yield "uint32", (c, r, v, x.astype(np.uint32), y.astype(np.uint32))
    yield "bigendian", (c, r, v, x.astype(">i4"), y.astype(">i4"))
    yield "short_ring_off", (c, r[:-1], v, x, y)
    yield "long_ring_off", (c, np.append(r, 9), v, x, y)
    yield "type_before_length", (c, r[:-1], v, x, y.astype(np.int64))
    yield "xs_2d", (c, r, v, big, big)
    yield "cells_2d", (np.zeros((2, 2), np.uint32), np.zeros(3, np.uint64), v, x, y)
    yield "ring_2d_len_ok", (c, np.zeros((3, 2), np.uint64), v, x, y)
    yield "vert_2d", (c, r, np.zeros((2, 2), np.uint64), x, y)
    yield "vert_empty", (c, r, np.empty(0, np.uint64), x, y)


@pytest.mark.parametrize("name", [name for name, _ in bad_polygon_cases()])
def test_polygon_refusals_follow_the_base_order(tmp_path, name):
    core = design(tmp_path)
    args = dict(bad_polygon_cases())[name]
    expected = base_polygon_refusal(*args)
    assert expected is not None
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(expected[0]) as caught:
        report.add_output_arrays("A", "", *args)
    assert type(caught.value) is expected[0]
    assert str(caught.value) == expected[1]


def test_notes_error_precedes_missing_vertex_offsets(tmp_path):
    core = design(tmp_path)
    c, r, _, x, y = good()
    args = (c, r, np.empty(0, np.uint64), x, y)
    expected = base_polygon_refusal(*args, notes=[["x"]])
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(ValueError) as caught:
        report.add_output_arrays("A", "", *args, notes=[["x"]])
    assert (type(caught.value), str(caught.value)) == expected


def bad_edge_cases():
    ids = np.arange(3, dtype=np.uint32)
    a = np.arange(3, dtype=np.int32)
    yield "mixed", (ids, a, a, a, a.astype(np.int64))
    yield "float", (ids, a.astype(float), a, a, a)
    yield "short", (ids, a, a[:2], a, a)
    yield "2d", (ids, a, a, np.zeros((3, 1), np.int32), a)
    yield "short_and_float", (ids, a[:2], a.astype(float), a, a)
    yield "float_ids", (ids.astype(float), a, a, a, a)
    yield "ids_2d", (np.zeros((3, 1), np.uint32), a, a, a, a)
    yield "bool", (ids, a.astype(bool), a.astype(bool), a.astype(bool), a.astype(bool))


@pytest.mark.parametrize("name", [name for name, _ in bad_edge_cases()])
def test_edge_refusals_follow_the_base_order(tmp_path, name):
    core = design(tmp_path)
    args = dict(bad_edge_cases())[name]
    expected = base_edge_refusal(*args)
    assert expected is not None
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(expected[0]) as caught:
        report.add_output_edge_arrays("E", "", *args)
    assert type(caught.value) is expected[0]
    assert str(caught.value) == expected[1]


def test_offsets_past_their_tables_are_refused_not_read(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(2)
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(ValueError, match="ring_off points past the rings"):
        report.add_output_arrays("A", "", cells, np.array([0, 1, 9], np.uint64), vert, xs, ys)
    with pytest.raises(ValueError, match="vert_off points past the xs/ys vertices"):
        report.add_output_arrays("A", "", cells, ring, vert, xs[:-1], ys)
    assert report.item_count == 0


def unread_offset_cases():
    """Offsets the writer never reads, paired with the same polygon without them."""
    sq = polygon_columns(1)
    none = np.empty(0, np.int32)

    def offsets(ring, vert, x=sq[3], y=sq[4]):
        return np.array(ring, np.uint64), np.array(vert, np.uint64), x, y

    return {
        "unread_ring_tail": (offsets([0, 1], [0, 4, 99]), offsets([0, 1], [0, 4])),
        "empty_ring_range": (offsets([3, 3], [0], none, none), offsets([0, 0], [0], none, none)),
        "descending_ring": (offsets([0, 1], [99, 0], none, none), offsets([0, 1], [0, 0], none, none)),
        "unreferenced_ring": (offsets([0, 1], [0, 4, 99, 200]), offsets([0, 1], [0, 4])),
    }


@pytest.mark.parametrize("name", ["unread_ring_tail", "empty_ring_range", "descending_ring", "unreferenced_ring"])
def test_offsets_nothing_reads_are_written_as_before(tmp_path, name):
    core = design(tmp_path)
    given, clean = unread_offset_cases()[name]
    count = len(given[0]) - 1
    cells = np.zeros(count, np.uint32)
    first, path = written(tmp_path, core, lambda r: r.add_output_arrays("AB", "d", cells, *given), "given.lyrdb")
    second, other = written(tmp_path, core, lambda r: r.add_output_arrays("AB", "d", cells, *clean), "clean.lyrdb")
    assert first == second == count
    assert path.read_bytes() == other.read_bytes()


def test_invalid_cells_and_closed_report(tmp_path):
    core = design(tmp_path)
    cells, ring, vert, xs, ys = polygon_columns(2)
    columns = tuple(np.arange(2, dtype=np.int32) for _ in range(4))
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(IndexError, match="invalid cell id 99"):
        report.add_output_edge_arrays("E", "", np.array([0, 99], np.uint32), *columns)
    done = _core.Report(tmp_path / "done.lyrdb", core, "t", 1)
    done.add_output_arrays("A", "", cells, ring, vert, xs, ys)
    done.save()
    for call, args in ((done.add_output_arrays, (cells, ring, vert, xs, ys)),
                       (done.add_output_edge_arrays, (cells, *columns))):
        with pytest.raises(RuntimeError) as caught:
            call("A", "", *args)
        assert str(caught.value) == CLOSED
    # Offsets past their tables answer with the closed state, not a column refusal.
    with pytest.raises(RuntimeError) as caught:
        done.add_output_arrays("A", "", cells, np.array([0, 1, 9], np.uint64), vert, xs, ys)
    assert str(caught.value) == CLOSED
    with pytest.raises(RuntimeError) as caught:
        done.add_output_arrays("A", "", cells, ring, vert, xs[:-1], ys)
    assert str(caught.value) == CLOSED
    with pytest.raises(IndexError) as caught:
        done.add_output_arrays("A", "", cells, ring, np.empty(0, np.uint64), xs, ys)
    assert str(caught.value) == OUT_OF_BOUNDS
    # Column refusals come before the closed state.
    with pytest.raises(ValueError, match="ring_off must have"):
        done.add_output_arrays("A", "", cells, ring[:-1], vert, xs, ys)
