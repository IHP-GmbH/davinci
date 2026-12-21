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
"""Density windows, polygon offsets and the writer's local note grid."""

from fractions import Fraction

import numpy as np
import pytest

from davinci import _kernel
from davinci.props import Props
from davinci.settings import settings
from davinci.writer import density_notes, notes
from test_py2cpp_full_cy46 import assert_result


@pytest.fixture(autouse=True)
def cpu_route():
    old = settings.device
    settings.device = "cpu"
    try:
        yield
    finally:
        settings.device = old


def rectangle(box):
    if box is None:
        x, y, sizes = [], [], []
    else:
        a, b, c, d = box
        x, y, sizes = [a, a, c, c], [b, d, d, b], [4]
    return _kernel.Region.from_rings(0, np.array(x, np.int64), np.array(y, np.int64),
                                     np.array(sizes, np.int64), merge=False)


def intersection(window, box):
    if box is None:
        return 0
    return max(0, min(window[2], box[2]) - max(window[0], box[0])) * max(
        0, min(window[3], box[3]) - max(window[1], box[1]))


def scan(source, boundary, count, lo, hi, inverse, ignore):
    result = []
    if count != (1, 1):
        for col in range(count[0]):
            for row in range(count[1]):
                box = (4*col, 4*row, 4*col + 4, 4*row + 4)
                num = 2*intersection(box, source)
                den = 2*intersection(box, boundary) if ignore else 32
                if den and ((lo <= Fraction(num, den) <= hi) != inverse):
                    result.append((box, num, den))
    return result


@pytest.mark.parametrize("source,count", [(None, (1, 1)), (None, (2, 1)), ((2, 0, 8, 5), (3, 2))])
@pytest.mark.parametrize("inverse,ignore", [(False, False), (True, False), (True, True)])
def test_density_parity_and_native_properties(source, count, inverse, ignore):
    boundary = (1, 0, 6, 7)
    args = (rectangle(source), rectangle(boundary), (4, 4), (4, 4), (0, 0), count,
            Fraction(1, 2), 1, ignore, inverse, 32)
    expected = scan(source, boundary, count, Fraction(1, 2), 1, inverse, ignore)
    region, num, den = _kernel.port_p6_density(*args)
    _, props = _kernel.port_p6_density(*args, _properties=True)
    assert region.count() == len(expected)
    xs, ys, sizes = region.rings()[:3]
    off = 0
    for (box, _, _), size in zip(expected, sizes):
        x, y = xs[off:off+size], ys[off:off+size]
        assert (min(x), min(y), max(x), max(y)) == box
        off += size
    for index, name, answer in [(1, "density_num2", num), (2, "density_den2", den)]:
        want = np.array([entry[index] for entry in expected], np.int64)
        assert_result(answer, want)
        assert_result(props.column(name), want.astype(float))


def bounds(arrays):
    _, rings, vertices, xs, ys = arrays
    boxes = []
    for first, last in zip(rings, rings[1:]):
        lo, hi = vertices[first], vertices[last]
        x, y = xs[lo:hi], ys[lo:hi]
        boxes.append((min(x), min(y), max(x), max(y)) if len(x) else (0, 0, 0, 0))
    return np.asarray(boxes, dtype=np.int64).reshape(-1, 4).T


@pytest.mark.parametrize("ends", [[0], [0, 0], [0, 2, 2, 3]])
def test_polygon_bounds_include_holes_and_empty_rows(ends):
    x = np.array([-2**31, 0, 1, 1, 0, 1, 2**31-1, 1, 0], np.int32)
    y = np.array([2**35, 2, 0, 3, 1, 4, 0, 2, 3], np.int64)
    data = (None, np.array(ends, np.int32), np.array([0, 3, 6, 9]), x, y)
    expected = bounds(data)
    for got, want in zip(density_notes.polygon_boxes(data), expected):
        assert_result(got, want)
    handles = density_notes.polygon_boxes(data, _native=True)
    for column, want in zip(handles, expected):
        assert isinstance(column, _kernel._PinnedColumn)
        assert_result(column.export(), want)


def fixed(number):
    n = round(number * 1000)
    return f"{'-' if n < 0 else ''}{abs(n)//1000}.{abs(n) % 1000:03d}"


def note_lines(columns, boxes, dbu):
    lines = []
    for values, box in zip(zip(*columns), zip(*boxes)):
        num, den, lo, hi, inverse = (Fraction(str(float(value))) for value in values)
        lo, hi = lo/1000000, hi/1000000
        ratio = num/den if den else Fraction(0)
        minimum = (ratio < lo if inverse == 1 else
                   lo == 0 or (hi != 1 and ratio-lo <= hi-ratio))
        if inverse != 1 and lo == 0 and hi != 1:
            limit = hi
        elif inverse != 1 and hi == 1 and lo != 0:
            limit = lo
        else:
            limit = lo if minimum else hi
        gap = max(0, limit-ratio if minimum else ratio-limit)
        mode, side = ("min", "below") if minimum else ("max", "above")
        x, y, u, v = [fixed(Fraction(int(z), dbu)) for z in box]
        area = den/(2*dbu**2)
        lines.append(["Local Density Window Violation", f"window_bbox_um    : ({x},{y}) - ({u},{v})",
                      "window_area_um2   : " + fixed(area), "layer_area_um2    : " + fixed(num/(2*dbu**2)),
                      "ratio_percent     : " + fixed(100*ratio), f"limit_percent     : {fixed(100*limit)} ({mode})",
                      f"gap_percent       : {fixed(100*gap)} ({side} limit)", "area_gap_um2      : " + fixed(gap*area)])
    return np.asarray(lines, dtype=str).reshape(-1, 8)


@pytest.mark.parametrize("n", [0, 1, 5])
def test_local_grid_and_packed_columns(n):
    columns = [np.array(values, dtype=dtype)[:n] for values, dtype in [
        ([0, 6, 6, 3, 5], ">i4"), ([0, 8, 8, 4, 3], np.uint32),
        ([0, 500000, 500000, 900000, 100000], np.float32),
        ([1000000, 750000, 750000, 1000000, 800000], float), ([0, 1, 1, 1, 0], bool)]]
    boxes = [np.array([2**31-1, -2**31, -2**31, 3, 4], dtype=t)[:n]
             for t in (np.int32, np.int64, ">i8", np.int32)]
    props = Props(n)
    for key, col in zip(("density_num2", "density_den2", "density_lo_ppm", "density_hi_ppm", "density_mode"), columns):
        props.put(key, col.astype(float))
    expected = note_lines(columns, boxes, 2000)
    assert_result(_kernel.port_p6_local_notes(columns, boxes, 2000), expected)
    assert_result(density_notes.local_density_notes(props, boxes, 2000), expected)
    fields = density_notes._local_density_notes(props, boxes, 2000, packed=True)
    assert all(isinstance(field, _kernel._PinnedColumn) for field in fields)
    result = notes.PackedNotes._from_columns(*fields)
    words = [s.encode() for s in expected.flat]
    assert result.count == n and result.text.tobytes() == b"".join(words)
    assert_result(result.item_off, np.arange(0, 8*n+1, 8, dtype=np.uint64))
    assert_result(result.note_off, np.array([0] + list(np.cumsum([len(s) for s in words])), dtype=np.uint64))
    assert_result(result.kind, np.zeros(n*8, dtype=np.uint8))


def test_note_first_error_and_readonly_admission():
    data = np.zeros(2)
    data.setflags(write=False)
    boxes = [np.zeros(2, np.int64)]*4
    with pytest.raises(ValueError) as caught:
        _kernel.port_p6_local_notes([data, np.zeros((2, 2)), [], [], []], boxes, 0)
    assert type(caught.value) is ValueError
    assert str(caught.value) == "Buffer has wrong number of dimensions (expected 1, got 2)"
    with pytest.raises(ValueError) as caught:
        _kernel.port_p6_local_notes([data, [], data, data, data], boxes, 0)
    assert type(caught.value) is ValueError and str(caught.value) == "density note columns have different lengths"
    with pytest.raises(ValueError) as caught:
        _kernel.port_p6_local_notes([data]*5, boxes, 0)
    assert type(caught.value) is ValueError and str(caught.value) == "density notes need positive dbu"


def test_density_bounds_and_first_error():
    common = (rectangle(None), None)
    with pytest.raises(ValueError) as caught:
        _kernel.port_p6_density(*common, (0, 4), (0, 8), (0, 0), (2, 1), "bad", 1)
    assert type(caught.value) is ValueError and str(caught.value) == "with_density needs a positive tile_size"
    with pytest.raises(OverflowError) as caught:
        _kernel.port_p6_density(*common, (4, 4), (4, 4), (2**31-5, 0), (2, 1), "bad", 1, bits=32)
    assert type(caught.value) is OverflowError and str(caught.value) == "density window leaves the run's coordinate width"


def test_first_refused_formatter_row():
    boxes = [np.zeros(2, np.int64)]*4
    for bad, error, message in [([np.nan, 1e100], ValueError, "density notes need finite numbers"),
                                ([1e100, np.nan], OverflowError, "density note decimal exceeds integer range")]:
        columns = [np.array(bad)] + [np.ones(2)]*4
        with pytest.raises(error) as caught:
            _kernel.port_p6_local_notes(columns, boxes, 1000)
        assert type(caught.value) is error and str(caught.value) == message


def test_hole_and_empty_offsets_have_defined_bounds():
    for ring, vert, message in [([0, 2], [0, 1], "density polygon offset out of range"),
                                ([0, 1], [0, 3], "density polygon offset out of range")]:
        with pytest.raises(IndexError) as err:
            _kernel.port_p6_boxes((None, ring, vert, [1], [2]))
        assert type(err.value) is IndexError and str(err.value) == message
    np.testing.assert_equal(_kernel.port_p6_boxes((None, [0, 0], [], [], [])), np.zeros((4, 1), np.int64))


def test_default_notes_reach_saved_report_through_pins(tmp_path, monkeypatch):
    from klayout import rdb
    import davinci.report as report_module
    from test_py2cpp_full_f0 import _open

    layout = _open(tmp_path)
    monkeypatch.setattr(report_module, "_current_report", report_module.current())
    props = Props(1)
    names = ("density_num2", "density_den2", "density_lo_ppm", "density_hi_ppm", "density_mode")
    columns = [[2], [8], [0], [500000], [0]]
    for key, column in zip(names, columns):
        props.put(key, column[0])
    arrays = (np.array([0], np.uint32), np.array([0, 1]), np.array([0, 4]),
              np.array([0, 0, 2, 2], np.int32), np.array([0, 2, 2, 0], np.int32))
    boxes = density_notes.polygon_boxes(arrays, _native=True)
    fields = density_notes._local_density_notes(props, boxes, 1000, packed=True)
    packed = notes.PackedNotes._from_columns(*fields)
    path = str(tmp_path / "density.lyrdb")
    report = report_module.report(path, layout)
    assert report.add_output_arrays("density", "", *arrays, notes=packed) == 1
    report.save()
    saved = rdb.ReportDatabase()
    saved.load(path)
    text = [v.string() for item in saved.each_item() for v in item.each_value() if v.is_string()]
    assert text == note_lines(columns, bounds(arrays), 1000).ravel().tolist()
    assert packed._writer_fields().text is fields[0]
