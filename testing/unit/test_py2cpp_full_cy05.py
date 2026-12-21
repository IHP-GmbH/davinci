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
"""Report input columns, cell attribution, projection and text compared with row models."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel
from davinci.arrays import EdgeArray, EdgePairArray, PolygonArray
from davinci.layer import Layer
from davinci.settings import settings

pytestmark = pytest.mark.host

HULL = [(0, 0), (0, 48), (48, 48), (48, 0), (0, 0)]
HOLE = [(8, 8), (24, 8), (24, 24), (8, 24), (8, 8)]
OUTLINES = [HULL + HOLE + HULL[:1], [(-9, 0), (-9, 12), (3, 0)], HULL[:-1]]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def design(tmp_path, copies=1):
    path = tmp_path / "input.gds"
    leaf = gds.structure("LEAF", gds.boundary(7, 1, HULL[:-1]))
    top = gds.structure("TOP", gds.aref("LEAF", 100, 30, copies, 1, 60, 0))
    path.write_bytes(gds.library(leaf + top))
    return _core.Layout(str(path))


def polygon(core, outlines, dtype=np.int32, variants=None, deep=False):
    sizes = np.array(list(map(len, outlines)), np.int64)
    points = np.asarray([p for ring in outlines for p in ring], dtype=dtype).reshape(-1, 2)
    ids = np.zeros(len(sizes), np.uint32) if variants is None else np.array(variants, np.uint32)
    layer = Layer.from_vertices(7, 1, points[:, 0], points[:, 1], sizes,
                                polygon_array=PolygonArray(ids, sizes.astype(np.uint32)))
    layer._layout, layer._deep_rows = core, deep
    layer._register(core.store, is_original=False)
    return layer


def edges(core, fields, owner, variants=None):
    layer = Layer("edge", 7, 1, layout=core, edge_array=EdgeArray(*fields))
    layer._edge_owner_id = owner
    layer._edge_variants = variants
    layer._register(core.store, is_original=False)
    return layer


def rows_reference(rows, count):
    if rows is None:
        return np.arange(count, dtype=np.int64)
    if isinstance(rows, (tuple, list)) and not rows:
        return np.empty(0, np.int64)
    arr = np.asarray(rows)
    if arr.ndim != 1:
        raise ValueError("output: rows must be a 1-D index array")
    if arr.dtype.kind not in "iu":
        raise TypeError("output: rows must use an integer dtype (integer index positions)")
    if np.any(arr > np.iinfo(np.int64).max):
        raise ValueError("rows must lie inside the layer")
    for i, value in enumerate(arr):
        if not 0 <= int(value) < count:
            raise ValueError("rows must lie inside the layer")
        if i and value <= arr[i - 1]:
            raise ValueError("rows must be strictly ascending and unique")
    return arr.astype(np.int64)


def top_reference(core):
    chosen = core.chosen_top_cells
    return int(chosen[0]) if chosen else core.cells.names.index(core.top_cell)


def polygon_reference(core, outlines, rows, dtype):
    chosen = [outlines[i] for i in rows_reference(rows, len(outlines))]
    points = np.asarray([point for ring in chosen for point in ring], dtype=dtype).reshape(-1, 2)
    return (np.full(len(chosen), top_reference(core), np.uint32), np.arange(len(chosen) + 1, dtype=np.uint64),
            np.cumsum([0, *map(len, chosen)], dtype=np.uint64), points[:, 0], points[:, 1])


def same_columns(actual, expected):
    assert len(actual) == len(expected)
    for got, wanted in zip(actual, expected):
        assert got.dtype == wanted.dtype
        np.testing.assert_array_equal(got, wanted)


def byte_oracle(tmp_path, core, layer, rows, reference, arrays_method, notes=None, expected_notes=None):
    out, expected = tmp_path / "output.lyrdb", tmp_path / "oracle.lyrdb"
    writer = _core.Report(out, core, "same document", 1)
    assert writer.add_output(layer, "A.B", "<rule>", rows=rows, notes=notes) == len(reference[0])
    writer.save()
    model = _core.Report(expected, core, "same document", 1)
    getattr(model, arrays_method)("A.B", "<rule>", *reference, notes=expected_notes)
    model.save()
    assert out.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("rows", [None, [], [1], [0, 2]])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_generated_polygon_columns_and_notes(tmp_path, rows, dtype):
    core = design(tmp_path)
    layer = polygon(core, OUTLINES, dtype)
    expected = polygon_reference(core, OUTLINES, rows, dtype)
    same_columns(_core._generated_polygon_report_arrays(layer, rows), expected)
    notes = [["quote'&", "é"], [], ["", "last"]]
    selected = [notes[i] for i in rows_reference(rows, 3)]
    byte_oracle(tmp_path, core, layer, rows, expected, "add_output_arrays", notes, selected)


def test_mutable_top_choice_and_reference_rows(tmp_path):
    core = design(tmp_path)
    layer = polygon(core, OUTLINES)
    core.chosen_top_cells = [1, 0, 1]
    top = core.chosen_top_cells
    ref = layer.select([0, 2])
    for chosen in (0, 1):
        top[0] = chosen
        expected = polygon_reference(core, [OUTLINES[0], OUTLINES[2]], [1], np.int32)
        same_columns(_core._generated_polygon_report_arrays(ref, [1]), expected)
        byte_oracle(tmp_path, core, ref, [1], expected, "add_output_arrays")


@pytest.mark.parametrize("rows", [None, [], [0], [1, 2]])
def test_edge_and_pair_preparation(tmp_path, rows):
    core = design(tmp_path)
    owner = polygon(core, OUTLINES)
    x = np.array([-(1 << 31), 17, (1 << 31) - 2], np.int32)
    y = np.array([9, 9, -11], np.int32)
    coords = (x, y, x + 1, y)
    layer = edges(core, (np.array([2, 2, 0], np.int64), *coords), owner.lay_id)
    chosen = rows_reference(rows, 3)
    cells = np.full(len(chosen), top_reference(core), np.uint32)
    expected = (cells, *(col[chosen] for col in coords))
    same_columns(_core._generated_edge_report_arrays(layer, rows), expected)
    byte_oracle(tmp_path, core, layer, rows, expected, "add_output_edge_arrays")
    flags = np.array([True, False, True])
    endpoints = (*coords, x + 1, y, x, y)
    pairs = Layer("edge_pair", 7, 1, layout=core, edge_pair_array=EdgePairArray(*endpoints, symmetric=flags))
    expected = (cells, *(col[chosen] for col in endpoints), flags[chosen].astype(np.uint8))
    same_columns(_core._generated_edge_pair_report_arrays(pairs, rows), expected)
    byte_oracle(tmp_path, core, pairs, rows, expected, "add_output_edge_pair_arrays")


@pytest.mark.parametrize("rows", [np.array([[0.5]]), [0.1], [0, 0, 9], [0, 9, 0], [-1],
                                  np.array([1 << 63], dtype=np.uint64)])
def test_row_error_before_notes(tmp_path, rows):
    core = design(tmp_path)
    layer = polygon(core, OUTLINES)
    report = _core.Report(tmp_path / "bad.lyrdb", core)
    with pytest.raises((TypeError, ValueError)) as expected:
        rows_reference(rows, 3)
    with pytest.raises(type(expected.value)) as actual:
        report.add_output(layer, rows=rows, notes=b"also invalid")
    assert str(actual.value) == str(expected.value)
    assert (report.item_count, report.layer_count) == (0, 0)


def test_host_and_uint32_admission(tmp_path):
    core = design(tmp_path)
    writer = _core.Report(tmp_path / "ids.lyrdb", core)
    for raw in [np.arange(18, dtype=">i2")[::-3], np.array([0, (1 << 32) - 1], np.uint64)]:
        same_columns((_core._host_column(raw), _core._uint32_ids(raw, "ids")),
                     (np.ascontiguousarray(raw), raw.astype(np.uint32)))
    failures = [(np.array([[0]]), TypeError, "edge cell ids must be a one-dimensional integer column"),
                (np.array([0.5]), TypeError, "edge cell ids must be a one-dimensional integer column"),
                ([-1], OverflowError, "integer does not fit uint32"),
                (np.array([1 << 63], np.uint64), OverflowError, "integer exceeds int64")]
    for raw, cls, text in failures:
        with pytest.raises(cls) as error:
            writer.add_output_edge_arrays("ids", "", raw, [], [], [], [], notes=b"bad")
        assert str(error.value) == text


def test_deep_sources_and_identity_attribution(tmp_path):
    core = design(tmp_path, 2)
    original = core.read_layer(7, 1)
    variant = int(original.polygon_array.cell_trans_id[0])
    ring = [(0, 0), (0, 12), (7, 0)]
    deep = polygon(core, [ring], variants=[variant], deep=True)
    assert _core._in_identity_frames(deep, np.array([variant], np.uint32))
    assert not _core._owns_generated(original)
    assert _core._owns_generated(deep) and not _core._flat_generated_rows(deep)
    assert _core._deep_report_source(polygon(core, [ring]), None) is None
    projected = [[(x + dx, y + 30) for x, y in ring] for dx in (100, 160)]
    expected = polygon_reference(core, projected, None, np.int32)
    byte_oracle(tmp_path, core, deep, None, expected, "add_output_arrays")
    deep._in_cells = True
    core.store.base(deep.lay_id).in_cells = True
    expected_in_cell = list(polygon_reference(core, [ring], None, np.int32))
    expected_in_cell[0][:] = core.cells.names.index("LEAF")
    byte_oracle(tmp_path, core, deep, None, expected_in_cell, "add_output_arrays")
    xy = tuple(np.array([v], np.int32) for v in (0, 0, 7, 0))
    edge = edges(core, (np.zeros(1, np.int64), *xy), original.lay_id, np.array([variant], np.uint32))
    expected_edges = (expected[0], *(np.array(c, np.int32) for c in ([100, 160], [30, 30], [107, 167], [30, 30])))
    byte_oracle(tmp_path, core, edge, None, expected_edges, "add_output_edge_arrays")
    assert [item.findtext("cell") for item in ET.parse(tmp_path / "output.lyrdb").iter("item")] == ["TOP"] * 2


def packed_pairs(core, count, wide):
    first = _kernel.port_p3_constant(4 * count, -13, _owned=True)
    second = _kernel.port_p3_constant(4 * count, 41, _owned=True)
    array = EdgePairArray._from_native(_kernel._p3_marker_pairs(first, second, wide))
    return Layer("edge_pair", 7, 1, layout=core, edge_pair_array=array)


@pytest.mark.parametrize("wide", [False, True])
def test_packed_pair_input(tmp_path, wide):
    core = design(tmp_path)
    layer = packed_pairs(core, 5, wide)
    dtype = np.int64 if wide else np.int32
    chosen = [1, 4]
    fields = (np.full(2, top_reference(core), np.uint32), *([np.full(2, -13, dtype)] * 4),
              *([np.full(2, 41, dtype)] * 4), np.zeros(2, np.uint8))
    byte_oracle(tmp_path, core, layer, chosen, fields, "add_output_edge_pair_arrays")
    assert layer.edge_pair_array._native_pairs is not None


def test_packed_notes_offsets_and_refusals(tmp_path):
    from davinci.writer.notes import PackedNotes

    core = design(tmp_path)
    cells, rings, verts, xs, ys = polygon_reference(core, OUTLINES, None, np.int32)
    notes = [["é", "", "a"], [], ["quote'", "é"]]
    lines = [text.encode("utf-8") for group in notes for text in group]
    expected = (np.frombuffer(b"".join(lines), np.uint8), np.cumsum([0, *map(len, lines)], dtype=np.uint64),
                np.cumsum([0, *map(len, notes)], dtype=np.uint64))
    packed = _core._packed_notes(notes, len(notes))
    same_columns((packed.text, packed.note_off, packed.item_off), expected)
    assert isinstance(packed, PackedNotes) and _core._packed_notes(packed, 3) is packed
    assert _core._packed_notes(None, 3) is None
    report = _core.Report(tmp_path / "packed.lyrdb", core)
    for bad, kind, message in [([["one"]], ValueError, "notes describe 1 items, but 3 are written"),
                               (["one"], TypeError, "notes take one SEQUENCE of str per item"),
                               ([[1]], TypeError, "every note is a str")]:
        with pytest.raises(kind) as error:
            report.add_output_arrays("rows", "", cells, rings, verts, xs, ys, notes=bad)
        assert str(error.value) == message
    assert report.add_output_arrays("rows", "", cells, rings, verts, xs, ys, notes=packed) == 3


def test_projected_notes_refused_after_row_admission(tmp_path):
    core = design(tmp_path, 2)
    original = core.read_layer(7, 1)
    variant = int(original.polygon_array.cell_trans_id[0])
    layer = polygon(core, OUTLINES[1:2], variants=[variant], deep=True)
    report = _core.Report(tmp_path / "notes.lyrdb", core)
    for rows, text in [([1], "rows must lie inside the layer"),
                       ([0], "notes need rows in the top frame; a deep-generated polygon layer is "
                        "projected through its placements before it is written, and its rows "
                        "do not map to markers one to one")]:
        error_type = ValueError if rows == [1] else TypeError
        with pytest.raises(error_type) as error:
            report.add_output(layer, rows=rows, notes=[["explicit"]])
        assert str(error.value) == text


def test_wrong_edge_owner_wins_before_notes(tmp_path):
    core = design(tmp_path)
    owner = polygon(core, OUTLINES)
    xy = tuple(np.zeros(1, np.int32) for _ in range(4))
    layer = edges(core, (np.array([3], np.int64), *xy), owner.lay_id)
    report = _core.Report(tmp_path / "owner.lyrdb", core)
    with pytest.raises(ValueError) as error:
        report.add_output(layer, notes=b"invalid")
    assert str(error.value) == "edge poly_id lies outside its polygon owner"


def test_default_density_notes_follow_selected_polygon_bounds(tmp_path):
    from davinci.props import Props
    from davinci.writer.notes import DEFAULT

    core = design(tmp_path)
    layer = polygon(core, OUTLINES)
    layer._props = Props(layer.size)
    values = dict(density_num2=500_000, density_den2=2_000_000, density_lo_ppm=0,
                  density_hi_ppm=500_000, density_mode=0)
    for key, value in values.items():
        layer._props.put(key, value)
    row = 1
    points = np.array(OUTLINES[row]) / core.dbu
    low, high = points.min(axis=0), points.max(axis=0)
    unit = 2 * core.dbu ** 2
    window = values["density_den2"] / unit
    notes = ["Local Density Window Violation",
             f"window_bbox_um    : ({low[0]:.3f},{low[1]:.3f}) - ({high[0]:.3f},{high[1]:.3f})",
             f"window_area_um2   : {window:.3f}", f"layer_area_um2    : {values['density_num2'] / unit:.3f}",
             "ratio_percent     : 25.000", "limit_percent     : 50.000 (min)",
             "gap_percent       : 25.000 (below limit)", f"area_gap_um2      : {0.25 * window:.3f}"]
    expected = polygon_reference(core, OUTLINES, [row], np.int32)
    byte_oracle(tmp_path, core, layer, [row], expected, "add_output_arrays", DEFAULT, [notes])


def test_deep_edges_keep_source_order_across_placements(tmp_path):
    core = design(tmp_path, 2)
    original = core.read_layer(7, 1)
    variant = original.polygon_array.cell_trans_id[0]
    segments = [(1, 7, 4, 9), (10, -2, 14, -1), (1, 7, 4, 9)]
    fields = tuple(np.asarray(column, np.int32) for column in zip(*segments))
    layer = edges(core, (np.zeros(3, np.int64), *fields), original.lay_id, np.full(3, variant, np.uint32))
    expected = [(x1 + dx, y1 + 30, x2 + dx, y2 + 30) for x1, y1, x2, y2 in segments for dx in (100, 160)]
    columns = tuple(np.asarray(column, np.int32) for column in zip(*expected))
    cells = np.full(len(expected), top_reference(core), np.uint32)
    byte_oracle(tmp_path, core, layer, None, (cells, *columns), "add_output_edge_arrays")
