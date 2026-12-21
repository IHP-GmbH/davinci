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
"""Layout table exports compared with their GDS records and Python projections."""

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel

pytestmark = pytest.mark.host

SINGLE = ("instance_id", "ref_cell_trans_id", "parent_cell_trans_id", "x", "y")
ARRAY = (*SINGLE[:3], "columns", "rows", "x", "y", "col_step_x", "col_step_y", "row_step_x", "row_step_y")
EDGE = ("parent_cell_trans_id", "ref_cell_trans_id")
VARIANT = ("cell", "mag", "angle", "mirror")
IDENTITY = (1., 0., False)
ROTATED = (2., 90., True)
LIMIT = (1 << 31) - 1
HOLE = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
        (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]


def _layout(tmp_path, structures):
    path = tmp_path / "tables.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(name, records) for name, records in structures)))
    return _core.Layout(str(path))


def _column(array, values, dtype):
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(array, np.asarray(values, dtype=dtype))


def _table(actual, keys, rows, coord_dtype):
    assert tuple(actual) == keys
    types = dict(instance_id=np.uint64, cell=np.uint32, mag=np.float64, angle=np.float64, mirror=np.bool_)
    for i, key in enumerate(keys):
        dtype = types.get(key, coord_dtype if key.endswith(("_x", "_y")) or key in ("x", "y") else np.uint32)
        _column(actual[key], [r[i] for r in rows], dtype)


def _placement_reference(placements):
    variants, singles, arrays, edges = [], [], [], []

    def intern(cell, transform):
        row = (cell, *transform)
        if row not in variants:
            variants.append(row)
        return variants.index(row)

    for i, (x, y, grid, transform) in enumerate(placements):
        parent, ref = intern(2, IDENTITY), intern(0, transform)
        if (parent, ref) not in edges:
            edges.append((parent, ref))
        if grid:
            cols, rows, dx, dy = grid
            arrays.append((i, ref, parent, cols, rows, x, y, dx, 0, 0, dy))
        else:
            singles.append((i, ref, parent, x, y))
    return singles, arrays, edges, variants


def _placement_record(row):
    x, y, grid, (mag, angle, mirror) = row
    kwargs = dict(mag=mag, angle=angle, reflect=mirror)
    return (gds.aref("LEAF", x, y, *grid, **kwargs) if grid else gds.sref("LEAF", x, y, **kwargs))


@pytest.mark.parametrize("repeats", [0, 1, 3])
@pytest.mark.parametrize("origin", [0, -(1 << 31), LIMIT])
def test_placement_tables(tmp_path, repeats, origin):
    records = [(origin, 8, None, ROTATED), (12, -25, (2, 3, 70, -33), IDENTITY),
               (origin, 8, None, ROTATED)] * repeats
    layout = _layout(tmp_path, [("LEAF", gds.boundary(8, 2, HOLE)), ("EMPTY", b""),
                                ("TOP", b"".join(map(_placement_record, records)))])
    singles, arrays, edges, variants = _placement_reference(records)
    dtype = np.int64 if repeats and abs(origin) > 1 << 29 else np.int32
    tables = layout.instance_columns(), layout.array_instance_columns(), layout.variant_edges()
    for got, keys, rows in zip(tables, (SINGLE, ARRAY, EDGE), (singles, arrays, edges)):
        _table(got, keys, rows, dtype)
        if not repeats:
            for name, col in got.items():
                assert col.flags.owndata and col.base is None
                col.resize((1,), refcheck=False)
                col.resize((0,), refcheck=False)
    snapshot = layout.cell_trans_columns()
    _table(snapshot, VARIANT, variants, dtype)
    layout.read_layer(8, 2)
    assert tuple(snapshot) == VARIANT
    _table(snapshot, VARIANT, variants, dtype)
    identity = (0, *IDENTITY)
    grown = variants if identity in variants else [*variants, identity]
    _table(layout.cell_trans_columns(), VARIANT, grown, dtype)
    if repeats:
        tables[0]["x"][0] = 42
        assert layout.instance_columns()["x"][0] == 42
        singles[0] = (*singles[0][:3], 42, 8)
        snapshot["mag"][0] = -5.
        assert layout.cell_trans_columns()["mag"][0] == 1.
    del layout
    for got, keys, rows in zip(tables, (SINGLE, ARRAY, EDGE), (singles, arrays, edges)):
        _table(got, keys, rows, dtype)


def test_placement_handles_pin_both_coordinate_widths(tmp_path):
    body = _text(LIMIT, b"widens")
    records = gds.sref("A", 3, 8) + gds.aref("A", 10, -3, 2, 1, 15, 1)
    layout = _layout(tmp_path, [("A", body), ("TOP", records)])
    held = []
    for dtype in (np.int32, np.int64):
        for kind, export in (("instances", layout.instance_columns), ("arrays", layout.array_instance_columns),
                             ("edges", layout.variant_edges)):
            public = export()
            handles = layout._design_column_tokens(kind)
            assert tuple(handles) == tuple(public)
            for name, view in public.items():
                _column(handles[name].export(), view, view.dtype)
                assert handles[name]._view(view.dtype.name, view.itemsize, 0, len(view)) == (
                    view.ctypes.data, len(view), 1, True)
                held.append((handles[name], view.copy()))
            if kind != "edges":
                assert public["x"].dtype == dtype
        if dtype is np.int32:
            layout.read_labels(7, 1)
    del export, layout
    for handle, expected in held:
        _column(handle.export(), expected, expected.dtype)


def _box(points):
    return (min(x for x, y in points), min(y for x, y in points),
            max(x for x, y in points), max(y for x, y in points)) if points else None


def _extent(boxes, tops):
    chosen = [boxes[i] for i in tops if boxes[i] is not None]
    return tuple(reduce(row[j] for row in chosen)
                 for j, reduce in enumerate((min, min, max, max))) if chosen else None


def test_layer_keys_and_extent(tmp_path):
    cells = [("POLYS", gds.boundary(8, 1, HOLE) * 2 + gds.boundary(8, 3, HOLE)),
             ("EMPTY", b""), ("LABEL", gds.text(8, 1, -5, 2, "abc") + gds.text(6, 7, 0, 8, "abc"))]
    layout = _layout(tmp_path, cells)
    assert layout.layers == sorted(set([(8, 1), (8, 3), (8, 1)]))
    assert layout.label_layers == sorted(set([(8, 1), (6, 7)]))
    boxes = [_box(HOLE), None, _box([(-5, 2), (0, 8)])]
    for scope in (None, [0, 1, 1]):
        layout.set_read_scope(scope)
        local = [b if scope is None or scope[i] else None for i, b in enumerate(boxes)]
        has, *coords = layout.cell_geometry_boxes()
        _column(has, [b is not None for b in local], bool)
        for j, col in enumerate(coords):
            _column(col, [b[j] if b else 0 for b in local], np.int64)
    # The GDS structural probe leaves every total_bbox at its empty sentinel.
    totals = [None] * len(cells)
    assert layout.placed_extent() == _extent(totals, range(len(cells)))
    for ids in ([], [1], [2, 0, 1, 0]):
        assert layout.placed_extent(iter(ids)) == _extent(totals, ids)
    with pytest.raises(IndexError) as refusal:
        layout.placed_extent([layout.cell_count])
    assert str(refusal.value) == "cell id outside layout"
    with pytest.raises(ValueError) as conversion:
        int("bad")
    with pytest.raises(ValueError) as actual:
        layout.placed_extent([layout.cell_count, "bad"])
    assert type(actual.value) is type(conversion.value) and str(actual.value) == str(conversion.value)


def _text(x, raw, layer=7):
    marker = "Z" * len(raw)
    return gds.text(layer, 1, x, -2, marker).replace(marker.encode(), raw)


WORDS = (b"same", b"same", b"\x80!", b"\xe2\x82", b"\xe2(", b"\xf0\x9f\x87!",
         b"\xed\xa0\x80!", b"\xc0\x80", b"\xf4\x90\x80\x80", "雪€".encode(), "😀".encode())


@pytest.mark.parametrize("n", [0, 1, len(WORDS)])
def test_label_handles_and_strings(tmp_path, n):
    words = WORDS[:n]
    payload = b"".join(_text(i, word) for i, word in enumerate(words))
    layout = _layout(tmp_path, [("TOP", payload + _text(LIMIT, b"wide", 9))])
    original = layout.read_labels(7, 1).text_array
    old_x = original.x
    _column(old_x, range(n), np.int32)
    if not n:
        assert not old_x.flags.owndata
        assert not hasattr(old_x.base.obj, "owner")
    _column(original.cell_trans_id, [0] * n, np.uint32)
    _column(original.y, [-2] * n, np.int32)
    wide = layout.read_labels(9, 1)
    _column(wide.text_array.x, [LIMIT], np.int64)
    assert layout._forget(7, 1, "text")
    fresh = layout.read_labels(7, 1).text_array
    _column(fresh.x, range(n), np.int64)
    assert not np.shares_memory(fresh.x, old_x)
    del layout, wide, fresh
    _column(old_x, range(n), np.int32)
    expected = [word.decode("utf-8", "replace") for word in words]
    for key in dict.fromkeys(expected):
        _column(_kernel._p3_matching_array(original, key, False, False),
                [i for i, word in enumerate(expected) if word == key], np.int64)
    assert original.text == expected and original.text is original.text
    original.text[:] = ["edited"]
    _column(_kernel._p3_matching_array(original, "edited", False, False), [0], np.int64)
