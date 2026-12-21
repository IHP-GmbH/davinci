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
"""Layout column exports compared with the structural records of small GDS files."""

import math

import numpy as np
import pytest

import _gdsgen as G
from davinci import _core
from davinci.cells import Cells
from davinci.layout import Layout
from davinci.placement import layout_tree


NAMES = ["Léaf", "VACANT", "ROOT"]
RECT = [(-7, -3), (9, -3), (9, 5), (-7, 5)]
KEY = (2 << 16) | 3


@pytest.fixture
def layout_path(tmp_path):
    leaf = G.boundary(2, 3, RECT) + G.text(7, 2, 12, 8, "label")
    places = G.sref(NAMES[0], 30, -10, angle=45, reflect=True)
    places += G.sref(NAMES[1], 100, 200)
    path = tmp_path / "columns.gds"
    path.write_bytes(G.library(G.structure(NAMES[0], leaf) + G.structure(NAMES[1], b"")
                               + G.structure(NAMES[2], places)))
    return path


def _column(actual, values, dtype):
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual, np.asarray(values, dtype=dtype))


def test_cell_snapshot(layout_path):
    db = _core.Layout(layout_path)
    cells = db.cells
    assert isinstance(cells, Cells)
    assert cells.size == len(cells) == len(NAMES)
    for index in (-3, -1, 1, True, np.int64(0), slice(None, None, -1)):
        assert cells.name(index) == NAMES[index]
    for index in (3, -4, 2**100, "bad"):
        with pytest.raises((IndexError, TypeError)) as ref:
            NAMES[index]
        with pytest.raises(type(ref.value)) as got:
            cells.name(index)
        assert str(got.value) == str(ref.value)
    first = cells.name(0)
    names = cells.names
    assert names == NAMES and names is cells.names and names[0] is first
    names[:] = ["edited", "shorter"]
    assert cells.size == len(cells) == 2 and cells.name(-1) == names[-1]
    polygons, vertices = cells.local_polygons, cells.local_vertices
    assert polygons is cells.local_polygons and vertices is cells.local_vertices
    _column(polygons, [1, 0, 0], "uint64")
    _column(vertices, [len(RECT) + 1, 0, 0], "uint64")
    assert db.totals() == (int(polygons.sum()), int(vertices.sum()))
    polygons[0] = vertices[0] = 0
    assert db.cells.names == NAMES
    assert db.cells.local_polygons[0] == 1 and db.cells.local_vertices[0] == 5


@pytest.mark.parametrize("count", [10, 100])
def test_open_avoids_bulk_cell_exports(tmp_path, count, monkeypatch):
    """Candidate work counter for both explicit and inferred tops."""
    path = tmp_path / "star.gds"
    names = [f"C{i}" for i in range(count)]
    leaves = b"".join(G.structure(name, b"") for name in names)
    root = G.structure("ROOT", b"".join(G.sref(name, 0, 0) for name in names))
    path.write_bytes(G.library(leaves + root))

    def unexpected(*args):
        pytest.fail("full cell table requested while choosing one top")

    original_init = Cells.__init__

    def check_args(self, layout, names, polygons, vertices):
        assert not isinstance(names, list)
        assert not isinstance(polygons, np.ndarray) and not isinstance(vertices, np.ndarray)
        original_init(self, layout, names, polygons, vertices)

    monkeypatch.setattr(Cells, "__init__", check_args)
    for prop in ("names", "local_vertices", "local_polygons"):
        monkeypatch.setattr(Cells, prop, property(unexpected))
    assert Layout(path).top_cell == "ROOT"
    assert Layout(path, top_cell=names[-1]).top_cell == names[-1]


def test_duplicate_gds_refusal_and_missing_name(tmp_path, layout_path):
    path = tmp_path / "duplicate.gds"
    path.write_bytes(G.duplicate_names_gds())
    with pytest.raises(RuntimeError, match="defines structure 'TWICE' twice"):
        Layout(path, top_cell="TWICE")
    with pytest.raises(ValueError) as got:
        Layout(layout_path, top_cell="ABSENT")
    assert str(got.value) == f"{layout_path}: top_cell 'ABSENT' is not a cell of this layout"


@pytest.mark.parametrize("bad", [b"X\xff", b"\xed\xa0\x80A", b"\xe2\x82", b"\xf4\x90\x80\x80"])
def test_invalid_unused_name_fails_at_cells_access(tmp_path, bad):
    path = tmp_path / "invalid.gds"
    marker = "Z" * len(bad)
    cells = G.structure("GOOD", b"") + G.structure(marker, b"") + G.structure("B!", b"")
    path.write_bytes(G.library(cells).replace(marker.encode(), bad).replace(b"B!", b"\x80!"))
    core = _core.Layout(path)
    assert core.cell_count == 3
    with pytest.raises(UnicodeDecodeError) as ref:
        bad.decode("utf-8")

    class Choice:
        def __str__(self):
            raise AssertionError("top name converted before checking cell text")

    for get in (lambda: core.cells, lambda: Layout(path, top_cell="GOOD"),
                lambda: Layout(path, top_cell=Choice()), lambda: Layout(path)):
        with pytest.raises(UnicodeDecodeError) as got:
            get()
        assert got.value.args == ref.value.args


def test_probe_csr_and_independent_exports(layout_path):
    db = _core.Layout(layout_path)
    # Sequential CSR packing of the fixture's per-cell tallies.
    geom = [[(KEY, 1, 4, 0, (-7, -3, 9, 5), 16 * 8)], [], []]
    labels = [[((7 << 16) | 2, 1)], [], []]
    rows = [row for cell in geom for row in cell]
    text = [row for cell in labels for row in cell]
    counts = db.probe_counts()
    _column(counts["cell_offsets"], np.cumsum([0] + [len(cell) for cell in geom]), "uint64")
    _column(counts["label_offsets"], np.cumsum([0] + [len(cell) for cell in labels]), "uint64")
    for i, (key, dtype) in enumerate((("keys", "uint32"), ("polygons", "uint64"), ("points", "uint64"),
                                      ("estimated_points", "uint64"), ("box", "int64"),
                                      ("shape_box_area", "float64"))):
        _column(counts[key], [row[i] for row in rows], dtype)
    _column(counts["label_keys"], [r[0] for r in text], "uint32")
    _column(counts["texts"], [r[1] for r in text], "uint64")
    for key in ("placements", "sites"):
        _column(counts[key], [0, 0, 2], "uint64")
    counts["points"][0] = 100
    assert db.probe_counts()["points"][0] == 4
    assert Layout(layout_path).placed_points() == 4


@pytest.mark.parametrize("counts", [np.array([2, 0, 1], dtype=t) for t in
                                    (np.int32, np.int64, np.uint64, np.float64, ">i8", object)]
                         + [np.array([1, 0, 3], dtype=np.int64)[::-1],
                            [0, 0, 0], [1, 1, 1], np.array([2**64 - 1, 0, 1], dtype=np.uint64)])
def test_layer_totals(layout_path, counts):
    # Coercion follows the public adapter, including NumPy's inferred list dtype.
    with np.errstate(invalid="ignore"):
        mult = int(np.ascontiguousarray(counts).astype(np.uint64)[0])
        result = _core.Layout(layout_path).layer_totals(counts)
    mod = 2**64
    _column(result["keys"], [KEY], "uint32")
    for key, value in dict(stored_polygons=1, stored_points=4, flat_polygons=mult,
                           flat_points=(4 * mult) % mod, estimated_flat_points=0,
                           single_flat_polygons=int(mult == 1), cells=1).items():
        _column(result[key], [value], "uint64")
    assert result["overflow"] == (4 * mult > 2**63 - 1)


@pytest.mark.parametrize("counts,diagnostic", [
    (np.array([-1, 1]), "multiplicity must be one non-negative count per cell"),
    (np.array([[0]]), "multiplicity must be one non-negative count per cell"),
    (np.array([], dtype=np.int64), "0 multiplicities for 3 cells"),
    ([2.75, 1.0], "2 multiplicities for 3 cells")])
def test_layer_totals_error_order(layout_path, counts, diagnostic):
    with pytest.raises(ValueError) as got:
        _core.Layout(layout_path).layer_totals(counts)
    assert str(got.value) == "layer totals: " + diagnostic


def test_box_columns_and_selected_tops(layout_path):
    db = _core.Layout(layout_path)
    points = RECT + [(12, 8)]
    local = (min(x for x, y in points), min(y for x, y in points),
             max(x for x, y in points), max(y for x, y in points))
    has, *coords = db.cell_geometry_boxes()
    _column(has, [True, False, False], bool)
    for col, value in zip(coords, local):
        _column(col, [value, 0, 0], "int64")
    assert db.placed_extent([]) is None and db.placed_extent([1]) is None
    assert db.placed_extent() == db.placed_extent([2])
    order = [2, 0, 1, 0]
    boxes = [b for i in order if (b := db.placed_extent([i])) is not None]
    expected = tuple(f(row[i] for row in boxes) for i, f in enumerate((min, min, max, max))) if boxes else None
    assert db.placed_extent(iter(order)) == expected


def test_placement_columns_and_snapshot_lifetime(layout_path):
    design = Layout(layout_path)
    tree = layout_tree(design.core)
    _column(tree.levels(), [1, 1, 0], "int64")
    parts = tree.nonorthogonal_parts()
    _column(parts["angle"], [45], "float64")
    _column(parts["mag"], [1], "float64")
    _column(parts["mirror"], [True], bool)
    variants = design.core.cell_trans_columns()
    saved = {key: value.copy() for key, value in variants.items()}
    matrix = design.variant_matrix
    ids = np.flatnonzero((variants["angle"] % 90 != 0) | (variants["mag"] != 1))
    _column(matrix["nvid"], ids, "int64")
    for i, index in enumerate(ids):
        rad = variants["angle"][index] * (math.pi / 180)
        mag = variants["mag"][index]
        sign = -1 if variants["mirror"][index] else 1
        want = (math.cos(rad) * mag, -math.sin(rad) * mag * sign,
                math.sin(rad) * mag, math.cos(rad) * mag * sign)
        assert tuple(matrix[k][i] for k in "abcd") == want
    design.read_layer(2, 3)
    for key, dtype in (("cell", "uint32"), ("angle", "float64"), ("mag", "float64"), ("mirror", bool)):
        _column(variants[key], saved[key], dtype)
        variants[key][:] = 0
        _column(design.core.cell_trans_columns()[key][:len(saved[key])], saved[key], dtype)
    flat = Layout(layout_path, top_cell=NAMES[0])
    for key, dtype in (("angle", "float64"), ("mag", "float64"), ("mirror", bool)):
        _column(layout_tree(flat.core).nonorthogonal_parts()[key], [], dtype)


def test_classifier_strided_inputs_and_metrics():
    keys = np.array([11, 7, 3], dtype=np.uint32)[::-1]
    flat = np.array([8, 2, 0], dtype=np.uint64)[::-1]
    totals = dict(keys=keys, stored_polygons=[1, 1, 1], stored_points=[4, 4, 4],
                  flat_polygons=flat, flat_points=4 * flat, single_flat_polygons=[0, 1, 0])
    result = _core.classify_layers(totals, {"r_min": 3, "r_strong": 6, "bytes_per_point": 2,
                                            "bytes_per_polygon": 1})
    _column(result["keys"], keys, "uint32")
    assert result["form"] == ["flat", "flat", "hier"]
    assert result["reason"] == ["empty", "low reuse", "strong reuse"]
    _column(result["reuse"], flat, "float64")
    _column(result["top_share"], [0, 0.5, 0], "float64")
    _column(result["flat_bytes"], flat * 9, "float64")


def test_readonly_multiplicity_preserves_input_conversion(layout_path):
    db = _core.Layout(layout_path)
    counts = np.array([1, 0, 1], dtype=np.int64)
    counts.flags.writeable = False
    _column(db.layer_totals(counts)["flat_points"], [4], "uint64")
    same_storage = counts.view(np.uint64)
    with pytest.raises(ValueError) as got:
        db.layer_totals(same_storage)
    assert str(got.value) == "buffer source array is read-only"


def test_single_top_encoding_and_live_indexing(layout_path):
    with pytest.raises(UnicodeEncodeError) as ref:
        "\ud800".encode("utf-8")
    with pytest.raises(UnicodeEncodeError) as got:
        Layout(layout_path, top_cell="\ud800")
    assert got.value.args == ref.value.args
    cells = _core.Layout(layout_path).cells
    first = cells.name(-len(NAMES))
    assert cells.name(0) is first and cells.names[0] is first
    cells.names.clear()
    assert len(cells) == cells.size == 0
    with pytest.raises(IndexError, match="list index out of range"):
        cells.name(-1)
    _column(cells.local_vertices, [5, 0, 0], "uint64")


def test_eager_cells_constructor_preserves_caller_objects():
    names = ["first", "second"]
    polygons = np.array([7, 0], dtype=np.uint64)
    vertices = np.array([35, 0], dtype=np.uint64)
    cells = Cells(None, names, polygons, vertices)
    assert cells.names is names and cells.local_polygons is polygons and cells.local_vertices is vertices
    names.reverse()
    assert cells.name(-1) == "first" and cells.name(slice(None)) == names


def test_cell_and_variant_indices_at_table_end(layout_path):
    db = _core.Layout(layout_path)
    with pytest.raises(IndexError, match="cell id outside layout"):
        db.placed_extent([db.cell_count])
    ids = np.ndarray(1, np.int64, buffer=bytearray(9), offset=1)
    ids[:] = 0
    for got, want in zip(db._variant_linear_entries(ids), db._variant_linear_entries(ids.copy())):
        np.testing.assert_array_equal(got, want)
