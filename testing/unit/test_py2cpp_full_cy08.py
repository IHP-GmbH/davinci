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
"""Bulk edge-pair report writes and the OASIS layer writer compared with row and byte models."""


import numpy as np
import pytest

from davinci import _core
from davinci.layout import Layout
from davinci.settings import settings
from davinci.writer.notes import PackedNotes, pack_lists
from test_py2cpp_full_cy05 import design
from test_py2cpp_full_cy07 import CLOSED, micron, saved_items, written

pytestmark = pytest.mark.host

WIDTHS = (np.int32, np.int64)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


# Each row is one pair: first edge, second edge, as ((x1, y1), (x2, y2)). Every edge runs from
# its lesser point to its greater one, ordered by (y, x).
PAIRS = [
    (((0, 9000), (5000, 9000)), ((0, 0), (5000, 0))),
    (((7000, 0), (7000, 5000)), ((0, 0), (5000, 0))),
    (((-3000, -1000), (2000, -1000)), ((1, 2), (1, 2000))),
    (((10, 10), (20, 10)), ((10, 10), (20, 10))),
]


def pair_columns(rows, dtype):
    """Eight endpoint columns in call order: ax1 ay1 ax2 ay2 bx1 by1 bx2 by2."""
    def pick(edge, point, axis):
        return np.array([pair[edge][point][axis] for pair in rows], dtype)

    return [pick(edge, point, axis) for edge in (0, 1) for point in (0, 1) for axis in (0, 1)]


def edge_key(edge):
    return ((edge[0][1], edge[0][0]), (edge[1][1], edge[1][0]))


def pair_text(pair, symmetric):
    """The reference's text: (a)/(b), or (lesser)|(greater) for a symmetric pair."""
    first, second = pair
    if symmetric:
        first, second = sorted((first, second), key=edge_key)

    def edge(e):
        return f"({micron(e[0][0])},{micron(e[0][1])};{micron(e[1][0])},{micron(e[1][1])})"

    return f"edge-pair: {edge(first)}{'|' if symmetric else '/'}{edge(second)}"


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("symmetric", [None, [False, True, True, False], np.array([0, 5, 1, 0], np.int16),
                                       [True, False, False, True]])
def test_pair_items_text_cells_and_order(tmp_path, dtype, symmetric):
    core = design(tmp_path)
    cells = np.array([1, 0, 0, 1], np.int64)
    columns = pair_columns(PAIRS, dtype)
    flags = [False] * 4 if symmetric is None else [bool(v) for v in symmetric]
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_pair_arrays(
        "PA", "d", cells, *columns, symmetric=symmetric))
    assert count == 4
    items = saved_items(path)
    assert [(n, v) for _, n, v in items] == [(core.cells.names[int(c)], [pair_text(p, f)])
                                             for c, p, f in zip(cells, PAIRS, flags)]


def test_pair_wide_limits_empty_and_array_like(tmp_path):
    core = design(tmp_path)
    big = 1 << 40
    rows = [(((-big, 0), (big, 0)), ((0, -big), (0, big)))]
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_pair_arrays(
        "PA", "", [0], *pair_columns(rows, np.int64), symmetric=[1]))
    assert count == 1 and saved_items(path)[0][2] == [pair_text(rows[0], True)]
    none = [np.empty(0, np.int32)] * 8
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_pair_arrays(
        "PA", "declared", np.empty(0, np.uint32), *none), "empty.lyrdb")
    assert count == 0 and saved_items(path) == [] and "declared" in path.read_text()
    count, path = written(tmp_path, core, lambda r: r.add_output_edge_pair_arrays(
        "PA", "", [0, 1], *([1, 2],) * 8, symmetric=[1, 0]), "list.lyrdb")
    assert count == 2


def test_pair_notes_lists_packed_and_count_error(tmp_path):
    core = design(tmp_path)
    cells = np.zeros(4, np.uint32)
    columns = pair_columns(PAIRS, np.int32)
    notes = [["a'&", "é"], [], ["last"], []]
    outputs = []
    for index, given in enumerate((notes, pack_lists(notes))):
        _, path = written(tmp_path, core, lambda r: r.add_output_edge_pair_arrays(
            "PA", "", cells, *columns, notes=given), f"n{index}.lyrdb")
        outputs.append(path.read_bytes())
    assert outputs[0] == outputs[1]
    assert [len(v) for _, _, v in saved_items(tmp_path / "n0.lyrdb")] == [3, 1, 2, 1]
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(ValueError) as caught:
        report.add_output_edge_pair_arrays("PA", "", cells, *columns, notes=[["x"]])
    assert str(caught.value) == "notes describe 1 items, but 4 are written"
    broken = PackedNotes(np.empty(0, np.uint8), np.empty(0, np.uint64), np.array([0, 0, 0, 0, 0], np.uint64))
    with pytest.raises(IndexError) as caught:
        report.add_output_edge_pair_arrays("PA", "", cells, *columns, notes=broken)
    assert str(caught.value) == "Out of bounds on buffer access (axis 0)"


def base_pair_refusal(cell_ids, coordinates, symmetric=None):
    """The 67173255 body's refusals for edge-pair columns, in its order."""
    cells = np.asarray(cell_ids)
    if cells.ndim != 1 or cells.dtype.kind not in "iu":
        return TypeError, "edge-pair cell ids must be a one-dimensional integer column"
    cols = [np.ascontiguousarray(np.asarray(c)) for c in coordinates]
    if any(c.ndim != 1 or c.shape[0] != cells.shape[0] for c in cols):
        return ValueError, "edge-pair report columns must be equal one-dimensional arrays"
    if not any(all(c.dtype == t for c in cols) for t in WIDTHS):
        return TypeError, "edge-pair coordinates must share int32 or int64 width"
    if symmetric is not None:
        try:
            sym = np.ascontiguousarray(np.ascontiguousarray(np.asarray(symmetric)) != 0, dtype=np.uint8)
        except Exception as error:
            return type(error), str(error)
        if sym.ndim != 1 or sym.shape[0] != cells.shape[0]:
            return ValueError, "edge-pair symmetric flags must be one per pair"
    return None


def bad_pair_cases():
    ids = np.arange(3, dtype=np.uint32)
    a = np.arange(3, dtype=np.int32)
    cols = [a] * 8
    ragged = [[1, 2], [3]]
    yield "float_ids", (ids.astype(float), cols, None)
    yield "ids_2d", (np.zeros((3, 1), np.uint32), cols, None)
    yield "short_column", (ids, [a, a, a[:2], a, a, a, a, a], None)
    yield "column_2d", (ids, [a, a, a, a, a, a, a, np.zeros((3, 1), np.int32)], None)
    yield "mixed", (ids, [a] * 7 + [a.astype(np.int64)], None)
    yield "float_coordinates", (ids, [a.astype(float)] * 8, None)
    yield "bool_coordinates", (ids, [a.astype(bool)] * 8, None)
    yield "short_flags", (ids, cols, [1, 0])
    yield "flags_2d", (ids, cols, np.zeros((3, 1), np.uint8))
    yield "scalar_flag", (ids, cols, True)
    yield "flags_2d_and_mixed", (ids, [a] * 7 + [a.astype(np.int64)], np.zeros((3, 1)))
    yield "ragged_flags", (ids, cols, ragged)
    yield "ragged_flags_and_mixed", (ids, [a] * 7 + [a.astype(np.int64)], ragged)


@pytest.mark.parametrize("name", [name for name, _ in bad_pair_cases()])
def test_pair_refusals_follow_the_base_order(tmp_path, name):
    core = design(tmp_path)
    ids, cols, symmetric = dict(bad_pair_cases())[name]
    expected = base_pair_refusal(ids, cols, symmetric)
    assert expected is not None
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(expected[0]) as caught:
        report.add_output_edge_pair_arrays("PA", "", ids, *cols, symmetric=symmetric)
    assert type(caught.value) is expected[0]
    assert str(caught.value) == expected[1]
    assert report.item_count == 0


def test_pair_invalid_cells_and_closed_report(tmp_path):
    core = design(tmp_path)
    columns = pair_columns(PAIRS, np.int32)
    cells = np.zeros(4, np.uint32)
    report = _core.Report(tmp_path / "bad.lyrdb", core, "t", 1)
    with pytest.raises(IndexError, match="invalid cell id 99"):
        report.add_output_edge_pair_arrays("PA", "", np.array([0, 0, 99, 0], np.uint32), *columns)
    done = _core.Report(tmp_path / "done.lyrdb", core, "t", 1)
    done.add_output_edge_pair_arrays("PA", "", cells, *columns)
    done.save()
    with pytest.raises(RuntimeError) as caught:
        done.add_output_edge_pair_arrays("PA", "", cells, *columns)
    assert str(caught.value) == CLOSED
    with pytest.raises(ValueError, match="equal one-dimensional"):
        done.add_output_edge_pair_arrays("PA", "", cells, *columns[:7], columns[7][:2])


def test_report_properties_survive_the_pair_writes(tmp_path):
    core = design(tmp_path)
    report = _core.Report(tmp_path / "p.lyrdb", core, "t", 1)
    report.add_output_edge_pair_arrays("PA", "", np.zeros(4, np.uint32), *pair_columns(PAIRS, np.int32))
    assert (report.item_count, report.layer_count, report.saved) == (4, 1, False)
    assert report.threads >= 1 and report.calibration["threads"] == report.threads
    assert report.save(False) == 4 and report.saved


# ---------------------------------------------------------------------------------------- OASIS


def put_u(value):
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def put_s(value):
    return put_u((abs(value) << 1) | (1 if value < 0 else 0))


def put_g(dx, dy):
    return put_u((abs(dx) << 2) | (2 if dx < 0 else 0) | 1) + put_s(dy)


def oasis_head(name, unit):
    return (b"%SEMI-OASIS\r\n\x01" + put_u(3) + b"1.0" + put_u(0) + put_u(unit) + bytes(13)
            + b"\x0e" + put_u(len(name)) + name.encode())


def oasis_layer(layer, datatype, x, y, sizes):
    """The model of one layer's explicit POLYGON records."""
    out, first = bytearray(), 0
    for count in (int(s) for s in sizes):
        out += b"\x15\x3b" + put_u(layer) + put_u(datatype) + b"\x04" + put_u((count - 1) % (1 << 64))
        for j in range(1, count):
            out += put_g(int(x[first + j]) - int(x[first + j - 1]), int(y[first + j]) - int(y[first + j - 1]))
        out += put_s(int(x[first])) + put_s(int(y[first]))
        first += count
    return bytes(out)


def oasis_file(name, unit, layers):
    return oasis_head(name, unit) + b"".join(oasis_layer(*layer) for layer in layers) + b"\x02" + bytes(255)


def layer_columns(dtype, offset=0):
    x = np.array([0, 100, 100, 0, 5, 9, 5, -40, 7, -(1 << 20)], dtype) + offset
    y = np.array([0, 0, 80, 80, 5, 5, 9, 3, -2, 1 << 20], dtype)
    return x, y, np.array([4, 3, 3], np.int64)


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("threads", [0, 1, 3])
def test_oasis_bytes_round_trip_and_layer_order(tmp_path, dtype, threads):
    first, second = layer_columns(dtype), layer_columns(dtype, 1000)
    path = tmp_path / "a.oas"
    count = _core.write_oasis_native(str(path), "TOP", 1000, iter([(3, 7, *first), (200, 0, *second)]), threads)
    assert count == 6
    assert path.read_bytes() == oasis_file("TOP", 1000, [(3, 7, *first), (200, 0, *second)])
    layout = Layout(str(path))
    assert layout.read_layer(3, 7).size == 3 and layout.read_layer(200, 0).size == 3


def test_oasis_wide_values_beyond_int32(tmp_path):
    x = np.array([-(1 << 40), 1 << 41, 5, 7, 7, 9], np.int64)
    y = np.array([1 << 39, -(1 << 40), 3, 1, 2, 3], np.int64)
    sizes = np.array([3, 3], np.int64)
    path = tmp_path / "w.oas"
    assert _core.write_oasis_native(str(path), "WIDE", 2000, [(1, 0, x, y, sizes)]) == 2
    assert path.read_bytes() == oasis_file("WIDE", 2000, [(1, 0, x, y, sizes)])


def test_oasis_empty_layers_are_skipped_before_their_columns_are_read(tmp_path):
    path = tmp_path / "e.oas"
    none = np.empty(0, np.int64)
    # The columns of an empty layer are never touched, so even a non-array is accepted.
    assert _core.write_oasis_native(str(path), "TOP", 1000, [(1, 0, object(), "x", none)]) == 0
    assert path.read_bytes() == oasis_file("TOP", 1000, [])
    assert _core.write_oasis_native(str(path), "TOP", 1000, []) == 0
    assert path.read_bytes() == oasis_file("TOP", 1000, [])


def test_oasis_extra_vertices_and_zero_size_polygons_write_as_before(tmp_path):
    x = np.array([0, 4, 4, 0, 9, 9, 9, 100, 200], np.int32)
    y = np.array([0, 0, 4, 4, 1, 2, 3, 300, 400, 5], np.int32)
    sizes = np.array([4, 0, 3], np.int64)
    path = tmp_path / "z.oas"
    assert _core.write_oasis_native(str(path), "TOP", 1000, [(2, 3, x, y, sizes)]) == 3
    assert path.read_bytes() == oasis_file("TOP", 1000, [(2, 3, x, y, sizes)])


def test_oasis_refusals_keep_the_partial_file_and_the_base_errors(tmp_path):
    good = layer_columns(np.int32)
    path = tmp_path / "r.oas"
    sizes = np.array([4, 3, 3], np.int64)
    cases = [
        ("sizes_dtype", (1, 0, good[0], good[1], sizes.astype(np.int32)), ValueError, "Buffer dtype mismatch"),
        ("sizes_2d", (1, 0, good[0], good[1], sizes.reshape(3, 1)), ValueError, "wrong number of dimensions"),
        ("x_list", (1, 0, [0, 1, 2], good[1], sizes), AttributeError, "'list' object has no attribute 'dtype'"),
        ("x_float", (1, 0, good[0].astype(float), good[1], sizes), ValueError, "Buffer dtype mismatch"),
        ("y_dtype", (1, 0, good[0], good[1].astype(np.int64), sizes), ValueError, "Buffer dtype mismatch"),
        ("layer_negative", (-1, 0, good[0], good[1], sizes), OverflowError, "negative value"),
        ("datatype_large", (1, 1 << 33, good[0], good[1], sizes), OverflowError, "too large"),
        ("x_empty", (1, 0, good[0][:0], good[1], sizes), IndexError, "Out of bounds on buffer access (axis 0)"),
        ("y_empty", (1, 0, good[0], good[1][:0], sizes), IndexError, "Out of bounds on buffer access (axis 0)"),
        ("tuple_short", (1, 0, good[0], good[1]), ValueError, "values to unpack"),
    ]
    for name, layer, error, text in cases:
        with pytest.raises(error, match=text.replace("(", r"\(").replace(")", r"\)")) as caught:
            _core.write_oasis_native(str(path), "TOP", 1000, iter([(5, 5, *good), layer]))
        assert type(caught.value) is error, name
        # The first layer is already in the file; no END record follows.
        assert path.read_bytes() == oasis_head("TOP", 1000) + oasis_layer(5, 5, *good), name


def test_oasis_polygon_sizes_outside_the_columns_are_refused(tmp_path):
    x, y, _ = layer_columns(np.int32)
    path = tmp_path / "o.oas"
    for sizes in ([4, 3, 4], [11], [4, 3, 3, 1], [-1, 4], [4, 7, -9, 2]):
        with pytest.raises(ValueError, match="polygon sizes run outside the x/y vertex columns"):
            _core.write_oasis_native(str(path), "TOP", 1000, [(1, 0, x, y, np.array(sizes, np.int64))])
    with pytest.raises(ValueError, match="polygon sizes run outside"):
        _core.write_oasis_native(str(path), "TOP", 1000, [(1, 0, x, y[:6], np.array([4, 3], np.int64))])


def test_oasis_net_negative_sizes_keep_the_base_outcomes(tmp_path):
    x, y, _ = layer_columns(np.int32)
    x, y = x[:4], y[:4]
    path = tmp_path / "n.oas"
    # The chunk's reserve wraps before any vertex is read, as it did in the base.
    for sizes in ([-20, 4], [-10, 3]):
        with pytest.raises(RuntimeError, match="vector::reserve") as caught:
            _core.write_oasis_native(str(path), "TOP", 1000, [(1, 0, x, y, np.array(sizes, np.int64))])
        assert type(caught.value) is RuntimeError
    # A negative size that stays inside the columns writes as before.
    sizes = np.array([3, -1, 0], np.int64)
    assert _core.write_oasis_native(str(path), "TOP", 1000, [(1, 0, x, y, sizes)]) == 3
    assert path.read_bytes() == oasis_file("TOP", 1000, [(1, 0, x, y, sizes)])
