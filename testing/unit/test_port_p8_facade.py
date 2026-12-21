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
"""Native facade columns and IO on small synthetic layouts."""

import gc
import importlib
import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _gdsgen as G
from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.layer import Layer
from davinci.layout import Layout
from davinci.settings import settings


@pytest.fixture
def native_mode():
    """Use eager native dispatch for a test.

    Yields
    ------
    None
        Settings restored after the test.
    """
    previous = settings.threads
    settings.threads = 1
    yield
    settings.threads = previous


@pytest.fixture
def small_layout(tmp_path):
    """Write three nested placement levels without an external layout tool.

    Returns
    -------
    pathlib.Path
        A small GDS file.
    """
    shape = G.boundary(1, 0, [(0, 0), (10, 0), (10, 20), (0, 20)])
    cells = G.structure("LEAF", shape + G.text(9, 0, 1, 2, "leaf label"))
    cells += G.structure("MID", G.sref("LEAF", 30, 40, angle=90))
    cells += G.structure("INNER", G.sref("MID", 50, 60, reflect=True))
    cells += G.structure("TOP", G.aref("INNER", 100, 200, 2, 2, 1000, 2000))
    path = tmp_path / "small.gds"
    path.write_bytes(G.library(cells))
    return path


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_facts_and_offsets(dtype):
    x = np.array([0, 0, 10, 10, 0, 10, 5, 0, 0, 5, 0], dtype=dtype)
    y = np.array([0, 10, 10, 0, 0, 0, 10, 0, 0, 5, 0], dtype=dtype)
    sizes = np.array([4, 3, 4], dtype=np.int64)
    ortho, ring = _kernel.facade_polygon_facts(x, y, sizes)
    assert ortho.tolist() == [True, False, False]
    assert ring.tolist() == [False, False, True]
    assert ortho.dtype == ring.dtype == np.dtype(bool)
    assert ortho.base is not None and not ortho.flags.owndata
    assert _kernel.facade_offsets(sizes).tolist() == [0, 4, 7, 11]


def test_native_buffer_lifetime_and_strides():
    source = np.arange(20, dtype=np.int64)[::-2]
    out = _kernel.facade_column(source, "int32", [0, 3, 7])
    del source
    gc.collect()
    assert out.tolist() == [19, 13, 5]
    assert out.base is not None and not out.flags.owndata
    with pytest.raises(OverflowError):
        _kernel.facade_column(np.array([2**31], dtype=np.int64), "int32")


def test_external_buffer_is_moved_to_native_storage():
    from davinci.arrays.edge import native_column

    memory = bytearray(np.arange(4, dtype=np.int64).tobytes())
    external = np.frombuffer(memory, dtype=np.int64)
    native = native_column(external)
    external[0] = 99
    assert native.tolist() == [0, 1, 2, 3]
    assert native_column(native) is native
    assert native_column(native[::2]).tolist() == [0, 2]


def test_unsigned_numeric_column_conversion():
    values = np.array([2**63, 2**64 - 1], dtype=np.uint64)
    result = _kernel.facade_column(values, "float64")
    assert result.tolist() == values.astype(np.float64).tolist()
    assert not result.flags.owndata


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 3])
def test_native_edge_answer_materialises(width, count):
    from davinci.cpproute import _owner_over

    rows = np.arange(count * 8, dtype=np.int64).reshape(count, 8)[:, ::2]
    layer = _owner_over("edge", 1, 0, width, None, rows)
    array = layer.edge_array
    for i, name in enumerate(("x1", "y1", "x2", "y2")):
        column = getattr(array, name)
        np.testing.assert_array_equal(column, rows[:, i])
        assert column.dtype == np.dtype(width)
        assert not column.flags.owndata
    if width is np.int32:
        with pytest.raises(OverflowError, match="does not fit"):
            _owner_over("edge", 1, 0, width, None,
                        np.array([[0, 0, 2**31, 0]], dtype=np.int64))


@pytest.mark.parametrize("deep", [False, True])
def test_selected_payload_matches_preserved_body(small_layout, native_mode, deep):
    """A selection of a selection names the owner's row and carries its payload, as views."""
    from davinci.props import Props

    layer = Layout(str(small_layout)).read_layer(1)
    layer = layer if deep else layer.flatten()
    layer._props = Props(layer.size)
    layer._props.put("value", np.arange(layer.size, dtype=np.int64) + 7)
    layer._net = np.arange(layer.size, dtype=np.int64)
    rows = np.array([0] if deep else [1, 3], dtype=np.int64)
    first = int(rows[0])
    actual = layer.select(rows=rows).select(rows=[0])
    np.testing.assert_array_equal(actual.index_ref, [first])
    np.testing.assert_array_equal(actual.net_ids, [first])
    np.testing.assert_array_equal(actual._props.column("value"), [first + 7])
    x, y, sizes, _offsets = layer._host_row_vertices()
    start = int(np.asarray(sizes, dtype=np.int64)[:first].sum())
    n = int(np.asarray(sizes)[first])
    got_x, got_y = actual.row_vertices()[:2]
    np.testing.assert_array_equal(got_x, np.asarray(x)[start:start + n])
    np.testing.assert_array_equal(got_y, np.asarray(y)[start:start + n])
    for got in actual.row_vertices():
        assert not got.flags.owndata


def test_native_graph_and_cycle_members():
    child = np.array([1, 2, 3, 3], dtype=np.int64)
    parent = np.array([0, 1, 2, 0], dtype=np.int64)
    top, cycle, depth, clipped, reach, height = _kernel.facade_graph_info(
        child, parent, 5, [0])
    assert top.tolist() == [0, 4]
    assert cycle.size == 0
    assert depth.tolist() == [0, 1, 2, 1, -1]
    assert clipped.tolist() == [0, 1, 2, 1, 0]
    assert reach.tolist() == [True, True, True, True, False]
    assert height.tolist() == [3, 2, 1, 0, 0]
    cycle = _kernel.facade_graph_info(np.array([1, 0, 2]), np.array([0, 1, 1]), 3)[1]
    assert cycle.tolist() == [0, 1, 2]


def test_flatten_raw_and_bbox_are_native(small_layout, native_mode, monkeypatch):
    from davinci._command_bodies.layer import LayerBodies

    def refused(*args, **kwargs):
        raise AssertionError("preserved body executed")

    monkeypatch.setattr(LayerBodies, "flatten", refused)
    layout = Layout(str(small_layout))
    layer = layout.read_layer(1)
    assert layer.multiplicity.tolist() == [4, 4, 4, 1]
    assert isinstance(layer.polygon_array.ortho, np.ndarray)
    assert isinstance(layer.polygon_array.ring, np.ndarray)
    local = layer.local_bbox_array
    deep = layer.deep_bbox_array
    assert isinstance(local.has, np.ndarray) and isinstance(deep.has, np.ndarray)
    flat = layer.flatten()
    assert flat.size == 4
    expected = {(160, 210), (160, 220), (180, 210), (180, 220)}
    x, y, sizes, offsets = flat.row_vertices()
    assert all(isinstance(c, np.ndarray) for c in (x, y, sizes, offsets))
    assert set(zip(x[:4].tolist(), y[:4].tolist())) == expected
    ref = flat.select(np.array([1, 3], dtype=np.int64))
    assert ref.row_vertices()[2].tolist() == [4, 4]
    raw = flat.raw()
    assert raw.is_raw()
    assert raw.size == flat.size
    assert raw.forget() is False
    assert flat.forget() is True


@pytest.mark.parametrize("rotation", [0, 90, 180, 270, 45])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("magnification", [1.0, 1.25])
def test_global_transform_native(small_layout, native_mode, rotation, mirror, magnification):
    plain = Layout(str(small_layout)).read_layer(1).flatten()
    layout = Layout(str(small_layout))
    layout.global_transform(rotation=rotation, magnification=magnification,
                            mirror=mirror, dx=0.013, dy=-0.021)
    mapped = layout.read_layer(1)
    x, y = _kernel.facade_transform(plain.x, plain.y, rotation, magnification, mirror, 13, -21)
    assert sorted(zip(mapped.x.tolist(), mapped.y.tolist())) == sorted(zip(x.tolist(), y.tolist()))
    assert layout.netter() is not layout.netter()


def test_pair_conversion_and_report(small_layout, native_mode, tmp_path, monkeypatch):
    layout = Layout(str(small_layout))
    source = layout.read_layer(1)
    columns = [np.array([v], dtype=np.int32) for v in (10, 20, 0, 20, 0, 0, 10, 0)]
    pair = Layer.from_edge_pairs(source, EdgePairArray(*columns, symmetric=np.array([True])))
    # the pair's own order, symmetric or not (decision 349): (10, 20)-(0, 20) is first
    assert pair.first_edges().edge_array.y1.tolist() == [20]
    assert pair.second_edges().edge_array.y1.tolist() == [0]
    assert pair._both_edges().size == 2
    raw_edges = pair.first_edges().raw()
    assert raw_edges.is_raw() and raw_edges.edge_array.size == 1
    assert isinstance(raw_edges.edge_array.x1, np.ndarray)
    assert pair.is_edge_pairs()
    with pytest.raises(TypeError):
        pair.raw()
    poly = pair.polygons(0)
    assert poly.size == 1
    assert all(isinstance(c, np.ndarray) for c in poly.row_vertices())
    path = tmp_path / "report.lyrdb"
    report_module = importlib.import_module("davinci.report")
    report = report_module.report(str(path), layout, threads=1)
    assert report.add_output(pair, "pair", notes=None) == 1
    assert report.add_output(poly, "poly", notes=None) == 1
    assert report.save() == 2
    tree = ET.parse(path)
    assert len(tree.findall(".//item")) == 2


def test_notes_native_packing():
    from davinci.writer.notes import pack_lists, tagged_values
    from davinci.props import Props

    packed = pack_lists([["one", "é"], [], ["three"]])
    assert packed.text.tobytes() == "oneéthree".encode()
    assert packed.note_off.tolist() == [0, 3, 5, 10]
    assert packed.item_off.tolist() == [0, 2, 2, 3]
    assert not packed.text.flags.owndata
    props = Props(2)
    props.put("ratio", np.array([2.5, np.nan]))
    tagged = tagged_values(props, None)
    assert tagged.item_off.tolist() == [0, 1, 1]
    assert tagged.text.tobytes() == b"[#ratio] float: 2.5"


def test_native_interaction_under_a_runtime_thread_limit():
    """A smaller admitted team leaves no uninitialized bins to merge."""
    script = textwrap.dedent("""
        import numpy as np
        from davinci import _kernel as core
        core.set_threads(3)
        x = np.array([0, 0, 100, 100, 300, 300, 400, 400], dtype=np.int64)
        y = np.array([0, 100, 100, 0, 0, 100, 100, 0], dtype=np.int64)
        a = core.Region.from_rings(1 << 16, x, y, np.array([4, 4]), merge=True)
        b = core.Region.from_rings(
            1 << 16, np.array([-10, -10, 110, 110]),
            np.array([-10, 110, 110, -10]), np.array([4]), merge=True)
        got = a.interacting(b, 1, 9223372036854775807, False)
        assert got.count() == 1 and got.exact_area() == 10000
    """)
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1")
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_facade_blocks_old_compute_and_tensor_import(small_layout, tmp_path):
    script = textwrap.dedent("""
        import sys
        sys.modules["torch"] = None
        import davinci
        from davinci.layout import Layout
        from davinci.settings import settings
        from davinci.report import report
        from davinci.arrays import EdgeArray
        from davinci.layer import Layer
        from davinci import _kernel
        import numpy as np
        settings.threads = 1
        settings.gpu = "off"
        def refuse(frame, event, arg):
            module = frame.f_globals.get("__name__", "") or ""
            if event == "call" and module.startswith("davinci._command_bodies."):
                raise AssertionError("old compute executed: " + module)
        sys.setprofile(refuse)
        layout = Layout(sys.argv[1])
        variants = len(layout.core.cell_trans_columns()["cell"])
        import klayout.db as kdb
        reference = kdb.Layout()
        reference.read(sys.argv[1])
        top_box = reference.top_cell().bbox()
        want = (top_box.left, top_box.bottom, top_box.right, top_box.top)
        assert layout.extent.coords_dbu == want
        assert len(layout.core.cell_trans_columns()["cell"]) == variants
        assert layout.core.store.id_of(1, 0, "polygon") is None
        layer = layout.read_layer(1)
        assert layout.extent.coords_dbu == want
        assert layer.count() == 4
        assert layer.hier_count() == 1
        assert layer.select(rows=[0]).count() == 4
        assert layer.multiplicity_totals() == (4, 1600)
        assert layer.bbox.coords_dbu == (160, 210, 1180, 2220)
        assert layer._flatten_plan()["cell_of"].dtype.name == "int64"
        assert layer.deep_bbox_array.has.dtype.name == "bool"
        assert layout.cell_graph.nnz == 3
        assert layer.flatness_ratio == 0.25
        settings.flat_ratio_force_flattening = 0.1
        try:
            layer.select(rows=[0]).as_flat()
        except NotImplementedError:
            pass
        else:
            raise AssertionError("deep reference flat view was accepted")
        try:
            layer.count(1)
        except TypeError:
            pass
        else:
            raise AssertionError("count accepted an unexpected argument")
        cached = layer.as_flat()
        assert cached.count() == 4
        assert layer.as_flat() is cached
        settings.flat_ratio_force_flattening = 0.9
        flat = layer.flatten()
        assert flat.raw().is_raw()
        assert flat.as_flat() is flat
        assert flat.select([]).size == 0
        assert flat.vertices_of(0).shape == (4, 2)
        assert flat.multiplicity_totals() == (4, 1600)
        declared = report(sys.argv[2], layout, threads=1)
        assert declared.add_output(flat, "flat", notes=None) == 4
        assert int(flat.output("sink", notes=None)) == 4
        assert declared.add_output(layer.select([0]), "stored", rows=[0], notes=None) == 1
        columns = tuple(np.array(c, dtype=np.int32) for c in ([0], [0], [10], [0]))
        edge = Layer("edge", 1, 0, layout=layer.layout,
                     edge_array=EdgeArray(np.array([0], dtype=np.int64), *columns))
        edge._edge_variants = layer.polygon_array.cell_trans_id
        edge._edge_owner_id = layer.lay_id
        edge._register(layer.layout.store, is_original=False)
        assert declared.add_output(edge, "deep-edge", notes=None) == 4
        labels = layout.read_labels(9)
        assert labels.count() == 4
        assert labels.text_array.text == ["leaf label"]
        assert declared.save() == 13
        sys.setprofile(None)
    """)
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1",
               DAVINCI_MACHINE_CACHE="")
    result = subprocess.run([sys.executable, "-c", script, str(small_layout),
                             str(tmp_path / "strict.lyrdb")], env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_transform_refuses_integer_extremes():
    low = np.array([-(1 << 63)], dtype=np.int64)
    zero = np.array([0], dtype=np.int64)
    with pytest.raises(OverflowError):
        _kernel.facade_transform(low, zero, 180)
    x, y = _kernel.facade_transform(low, zero)
    assert x[0] == -(1 << 63) and y[0] == 0


def test_native_note_subsets_and_forms(small_layout, native_mode, tmp_path):
    from davinci.props import Props
    from davinci.writer.notes import output_notes

    layer = Layout(str(small_layout)).read_layer(1).flatten()
    layer._props = Props(layer.size)
    layer._props.put("label", np.array(["first", None, "third", "fourth"], dtype=object))
    rows = np.array([0, 2], dtype=np.int64)
    notes = output_notes(layer, rows, "label", 1000)
    assert notes.text.tobytes() == b"firstthird"
    assert notes.item_off.tolist() == [0, 1, 2]
    notes = output_notes(layer, rows, [["a"], [], ["c", "d"], []], 1000)
    assert notes.text.tobytes() == b"acd"
    assert notes.item_off.tolist() == [0, 1, 3]
    # A per-row line is a notes_format now; a callable is refused (rulings 5 and 21).
    from davinci.writer.notes import NoteFormat
    notes = output_notes(layer, rows, NoteFormat("%(row)d"), 1000)
    assert notes.text.tobytes() == b"02"
    assert notes.item_off.tolist() == [0, 1, 2]


def test_invalid_native_column_arguments_are_refused():
    with pytest.raises(ValueError):
        _kernel.facade_polygon_facts(np.array([0.0]), np.array([0.0]), [1])
    with pytest.raises(IndexError):
        _kernel.facade_graph_info(np.array([], dtype=np.int64),
                                  np.array([], dtype=np.int64), 1, [2])


def test_empty_native_layers(small_layout, native_mode, tmp_path):
    layout = Layout(str(small_layout))
    empty = layout.read_layer(900)
    assert empty.size == empty.count() == 0
    assert empty.polygon_array.ortho.dtype == np.dtype(bool)
    assert empty.polygon_array.ring.size == 0
    flat = empty.flatten()
    assert flat.offsets.tolist() == [0]
    assert flat.bbox.empty
    ref = flat.select([])
    assert ref.row_vertices()[0].size == 0
    assert ref.raw().is_raw()
    report_module = importlib.import_module("davinci.report")
    report = report_module.report(str(tmp_path / "empty.lyrdb"), layout, threads=1)
    assert report.add_output(flat, "empty", notes=None) == 0
    assert report.save() == 0


def test_text_reference_native_gather(small_layout, native_mode, monkeypatch):
    layout = Layout(str(small_layout))
    labels = layout.read_labels(9)
    ref = labels.select([0]).select([0])
    assert ref.count() == 4
    assert ref.text_array.text == ["leaf label"]
    assert ref.text_array.x.tolist() == [1]
    assert isinstance(ref.text_array.cell_trans_id, np.ndarray)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_extreme_native_bbox_and_flags(dtype):
    info = np.iinfo(dtype)
    x = np.array([info.min, info.min, info.max, info.max], dtype=dtype)
    y = np.array([-1, 1, 1, -1], dtype=dtype)
    sizes = np.array([4], dtype=np.int64)
    ortho, ring = _kernel.facade_polygon_facts(x, y, sizes)
    assert ortho.tolist() == [True] and ring.tolist() == [False]
    boxes = _kernel.facade_local_boxes(x, y, sizes, np.array([0], dtype=np.uint32), 1)
    assert tuple(int(c[0]) for c in boxes[:4]) == (info.min, -1, info.max, 1)


def test_repeated_vertex_flags_match_preserved_kernel():
    x = np.array([0, 0, 20, 20, 0, 5, 5, 15, 15, 5, 0], dtype=np.int64)
    y = np.array([0, 20, 20, 0, 0, 5, 15, 15, 5, 5, 0], dtype=np.int64)
    sizes = np.array([x.size], dtype=np.int64)
    _, flags = _kernel.facade_polygon_facts(x, y, sizes)
    assert flags.tolist() == [True]


def test_symbolic_count_overflow_is_refused(tmp_path, native_mode):
    cells = G.structure("LEAF", G.boundary(1, 0, [(0, 0), (1, 0), (1, 1), (0, 1)]))
    cells += G.structure("MID", G.aref("LEAF", 0, 0, 32767, 32767, 1, 1))
    cells += G.structure("INNER", G.aref("MID", 0, 0, 32767, 32767, 1, 1))
    cells += G.structure("TOP", G.aref("INNER", 0, 0, 32767, 32767, 1, 1))
    path = tmp_path / "symbolic-count.gds"
    path.write_bytes(G.library(cells))
    layer = Layout(str(path)).read_layer(1)
    with pytest.raises(OverflowError, match="multiplicity"):
        layer.count()
    with pytest.raises(OverflowError, match="multiplicity"):
        _ = layer.multiplicity


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int16, np.uint16,
                                   np.int32, np.uint32, np.int64])
def test_small_integer_row_arguments(small_layout, native_mode, tmp_path, dtype):
    layout = Layout(str(small_layout))
    flat = layout.read_layer(1).flatten()
    rows = np.array([0, 2], dtype=dtype)
    selected = flat.select(rows)
    assert selected.index_ref.dtype == np.dtype("int64")
    assert selected.size == 2 and selected.row_vertices()[2].tolist() == [4, 4]
    report_module = importlib.import_module("davinci.report")
    report = report_module.report(str(tmp_path / "indices.lyrdb"), layout, threads=1)
    assert report.add_output(flat, "indices", rows=rows, notes=None) == 2
    assert report.save() == 2


@pytest.mark.parametrize("rows,error", [([True], TypeError), ([[0]], ValueError),
                                        ([0.5], TypeError), ([-1], ValueError),
                                        ([0, 0], ValueError)])
def test_invalid_row_forms(small_layout, native_mode, rows, error):
    flat = Layout(str(small_layout)).read_layer(1).flatten()
    with pytest.raises(error):
        flat.select(rows)


@pytest.mark.parametrize("magnification", [1.0, 2.0, 1.25])
@pytest.mark.parametrize("width", [32, 64])
def test_totals_match_rounded_deep_images(tmp_path, native_mode, magnification, width):
    import klayout.db as db

    cells = G.structure("LEAF", G.boundary(1, 0, [(0, 0), (7, 0), (0, 9)]))
    cells += G.structure("MID", G.sref("LEAF", 3, 4, angle=45, mag=magnification))
    cells += G.structure("INNER", G.sref("MID", 30, 40, reflect=True))
    cells += G.structure("TOP", G.aref("INNER", 100, 200, 2, 2, 1000, 2000))
    path = tmp_path / "weighted.gds"
    path.write_bytes(G.library(cells))
    layout = Layout(str(path))
    layer = layout.read_layer(1)
    if width == 64:
        layer = Layer.from_vertices(1, 0, layer.x.astype(np.int64),
                                    layer.y.astype(np.int64), layer.sizes,
                                    polygon_array=layer.polygon_array, layout=layer.layout)
        layer._deep_rows = True
        layer._register(layer.layout.store, is_original=False)
    assert layer.coord_dtype.name == f"int{width}"
    reference = db.Layout()
    reference.read(str(path))
    store = db.DeepShapeStore()
    images = list(db.Region(reference.top_cell().begin_shapes_rec(reference.layer(1, 0)), store).each())
    area2 = 0
    for polygon in images:
        points = list(polygon.each_point_hull())
        area2 += abs(sum(a.x * b.y - b.x * a.y for a, b in zip(points, points[1:] + points[:1])))
    expected = len(images), area2
    assert layer.multiplicity_totals() == expected
    assert layer.select([0]).multiplicity_totals() == expected
    flat = layer.flatten()
    assert flat.multiplicity_totals()[0] == 4
    assert layer.select([]).multiplicity_totals() == (0, 0)


def test_deep_edge_report_uses_native_expansion(small_layout, native_mode, tmp_path, monkeypatch):
    from davinci.arrays import EdgeArray
    from davinci._core import _deep_edge_report_source as deep_edge_report_source

    layout = Layout(str(small_layout))
    polygons = layout.read_layer(1)
    ids = np.array([0, 0], dtype=np.int64)
    x1, y1 = np.array([0, 10], dtype=np.int32), np.array([0, 0], dtype=np.int32)
    x2, y2 = np.array([10, 10], dtype=np.int32), np.array([0, 20], dtype=np.int32)
    layer = Layer("edge", 1, 0, edge_array=EdgeArray(ids, x1, y1, x2, y2),
                  layout=polygons.layout)
    identity = int(polygons.polygon_array.cell_trans_id[0])
    layer._edge_variants = _kernel.facade_sequence(2, "uint32", identity)
    layer._edge_owner_id = polygons.lay_id
    layer._register(polygons.layout.store, is_original=False)
    projected = deep_edge_report_source(layer, [0])
    array = projected.edge_array
    rows = list(zip(array.x1, array.y1, array.x2, array.y2))
    expected = [(180 + dx, 210 + dy, 180 + dx, 220 + dy)
                for dx in (0, 1000) for dy in (0, 2000)]
    assert sorted(rows) == sorted(expected)
    assert projected.multiplicity_totals() == (4, None)
    report_module = importlib.import_module("davinci.report")
    path = tmp_path / "deep-edges.lyrdb"
    report = report_module.report(str(path), layout, threads=1)
    assert report.add_output(layer, "whole", notes=None) == 8
    assert report.add_output(layer.select([0]), "subset", rows=[0], notes=None) == 4
    assert report.save() == 12
    assert len(ET.parse(path).findall(".//item")) == 12


def test_native_report_validation_contract(small_layout, native_mode, tmp_path):
    from davinci.arrays import EdgeArray
    from davinci._kernel import _report_cells

    layout = Layout(str(small_layout))
    flat = layout.read_layer(1).flatten()
    cols = tuple(np.array([0], dtype=np.int32) for _ in range(4))
    edges = Layer("edge", 1, 0, layout=flat.layout,
                  edge_array=EdgeArray(np.array([0], dtype=np.int64), *cols))
    edges._edge_owner_id = flat.lay_id
    edges._register(flat.layout.store, is_original=False)
    report_module = importlib.import_module("davinci.report")
    report = report_module.report(str(tmp_path / "validation.lyrdb"), layout, threads=1)
    with pytest.raises(ValueError, match="1-D"):
        report.add_output(edges, rows=np.array([[0]], dtype=np.int64), notes=None)
    edges.edge_array.poly_id[0] = flat.size
    with pytest.raises(ValueError, match="poly_id lies outside"):
        report.add_output(edges, notes=None)
    limit = len(flat.layout.cell_trans_columns()["cell"])
    with pytest.raises(ValueError, match="variant id lies outside"):
        _report_cells(flat.layout, np.array([limit], dtype=np.uint32))
    assert report.save() == 0


def test_public_numeric_metadata_is_native(small_layout, native_mode):
    layer = Layout(str(small_layout)).read_layer(1).flatten()
    assigned = np.arange(layer.size, dtype=np.int64)
    layer._net = assigned
    ids = layer.net_ids
    assigned[0] = 99
    assert ids.tolist() == [0, 1, 2, 3]
    assert not ids.flags.owndata and layer.net_ids is ids
    ref = layer.select([0, 2])
    ref._index_ref = np.array([0, 2], dtype=np.int64)
    assert ref.index_ref.tolist() == [0, 2]
    assert not ref.index_ref.flags.owndata


def test_deep_reference_flat_view_preserves_refusal(small_layout, native_mode):
    layer = Layout(str(small_layout)).read_layer(1)
    previous = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.1
    try:
        with pytest.raises(NotImplementedError, match="REFERENCE cannot be flattened"):
            layer.select([0]).as_flat()
    finally:
        settings.flat_ratio_force_flattening = previous


@pytest.mark.parametrize("deep", [False, True])
def test_native_note_interfaces(tmp_path, native_mode, deep):
    from davinci.writer import notes

    path = tmp_path / "notes.gds"
    shapes = G.boundary(1, 0, [(0, 0), (10, 0), (10, 20), (0, 20)])
    shapes += G.boundary(1, 0, [(30, 0), (40, 0), (40, 20), (30, 20)])
    cells = G.structure("LEAF", shapes)
    cells += G.structure("MID", G.sref("LEAF", 30, 40, angle=90))
    cells += G.structure("INNER", G.sref("MID", 50, 60, reflect=True))
    cells += G.structure("TOP", G.aref("INNER", 100, 200, 2, 2, 1000, 2000))
    path.write_bytes(G.library(cells))
    layout = Layout(path)
    layer = layout.read_layer(1)
    if not deep:
        layer = layer.flatten()
    size = layer.size
    values = [["a", "é\\'&<", ""], []] if size == 2 else [["a"]] * size
    if size != 2:
        values[0] = ["a", "é\\'&<", ""]
        values[-1] = []
    selected = np.array([0, size - 1], dtype=np.int64)
    got = notes.output_notes(layer, selected, values, 1000)
    assert got.text.tobytes() == "aé\\'&<".encode()
    assert got.item_off.tolist() == [0, 3, 3]
    assert got.note_off.tolist() == [0, 1, 7, 7]
    assert got.kind.tolist() == [0] * 3
    for column in (got.text, got.note_off, got.item_off, got.kind):
        assert not column.flags.owndata
    # Container conversion and numeric scans must stay inside the native call.

    class Grid(np.ndarray):
        def tolist(self):
            raise AssertionError("Python grid materialization")
    grid = np.array([["first", ""], ["é", "last"]]).view(Grid)
    got = notes.pack_grid(grid)
    assert got.text.tobytes() == "firstélast".encode()
    assert got.note_off.tolist() == [0, 5, 5, 7, 11]
    assert got.item_off.tolist() == [0, 2, 4]
    assert notes._escape_text("é\x00\t\n\r\\'&<>") == (
        b"\\303\\251\\000\\t\\n\\r\\\\\\'&amp;&lt;&gt;")


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64,
                                   np.uint16, np.uint32, np.uint64, np.float64])
def test_native_packed_note_buffers(dtype):
    from davinci.writer.notes import PackedNotes

    text = np.array([97, 98, 99, 100], dtype=dtype)[::-1]
    note = np.array([0, 2, 4], dtype=dtype)
    item = np.array([0, 1, 2], dtype=dtype)
    kind = np.array([0, 1], dtype=dtype)
    result = PackedNotes(text, note, item, kind)
    for source, actual, target in ((text, result.text, np.uint8),
                                   (note, result.note_off, np.uint64),
                                   (item, result.item_off, np.uint64),
                                   (kind, result.kind, np.uint8)):
        np.testing.assert_array_equal(actual, np.ascontiguousarray(source, dtype=target))
        assert not actual.flags.owndata
        assert actual.flags.c_contiguous
    assert result.count == 2
    again = PackedNotes(result.text, result.note_off, result.item_off, result.kind)
    assert again.text is result.text
    assert again.note_off is result.note_off
    result.text[0] = 90
    assert again.text[0] == 90


def test_native_packed_note_unsigned_wraps():
    from davinci.writer.notes import PackedNotes

    result = PackedNotes([-1, 256, 257], [-1, 0], [0, 1])
    assert result.text.tolist() == [255, 0, 1]
    assert result.note_off.tolist() == [2**64 - 1, 0]
    assert result.kind is None


def test_native_note_sequence_errors():
    from davinci.writer.notes import _from_sequence, pack_lists

    with pytest.raises(ValueError, match="one row's lines"):
        _from_sequence(["a", "b"], 2, None, 2)
    with pytest.raises(ValueError, match="notes name 3 rows"):
        _from_sequence([["a"], [], []], 2, None, 2)
    with pytest.raises(TypeError, match="every note is a str"):
        pack_lists([[1]])
    with pytest.raises(TypeError, match="one SEQUENCE"):
        pack_lists(["one"])
    empty = pack_lists([])
    assert empty.count == 0
    assert empty.text.size == 0
    assert empty.note_off.tolist() == empty.item_off.tolist() == [0]
    one = _from_sequence((line for line in ["one", "é"]), 1, None, 1)
    assert one.text.tobytes() == "oneé".encode()
    assert one.item_off.tolist() == [0, 2]


@pytest.mark.parametrize("boxes, expected", [
    ([], None), ([None, None], None),
    ([None, (2**63 - 1, 2, 2**63 - 1, 2)], (2**63 - 1, 2, 2**63 - 1, 2)),
    ([(1, 2, 3, 4), (-5, 7, 9, 10), None], (-5, 2, 9, 10)),
    ([(0, 0, 0, 0), (-2**63, -2**63, 0, 1)], (-2**63, -2**63, 0, 1)),
])
def test_native_optional_box_union(boxes, expected):
    assert _kernel.facade_union_boxes(boxes) == expected


def test_polygon_repr_reduces_natively(monkeypatch):
    from davinci.arrays import PolygonArray

    class NoSum(np.ndarray):
        def sum(self, *args, **kwargs):
            raise AssertionError("Python column reduction")
    table = PolygonArray(np.zeros(3, dtype=np.uint32), np.full(3, 4, dtype=np.uint32))
    table._ring = np.array([True, False, True]).view(NoSum)
    assert repr(table) == "<PolygonArray polygons=3 derived=no with_holes=2>"
    table.defer_facts(lambda: (_ for _ in ()).throw(AssertionError("forced facts")))
    assert "derived=pending" in repr(table)


@pytest.mark.parametrize("deep", [False, True])
def test_string_property_selection_and_flatten_are_native(small_layout, native_mode, monkeypatch, deep):
    from davinci.props import Props

    layer = Layout(small_layout).read_layer(1)
    if not deep:
        layer = layer.flatten()
    count = layer.size
    layer._props = Props(count)
    text = np.array(["é", None, "", "last"][:count], dtype=object)
    numbers = np.array([float("nan"), 1.5, -2, float("inf")][:count])
    layer._props.put("text", text)
    layer._props.put("number", numbers)
    rows = np.array([0] if count == 1 else [0, count - 1], dtype=np.int64)
    expected = layer._props.select(rows)
    expected_flat = np.repeat(text, 4) if deep else text
    expected_numbers = np.repeat(numbers, 4) if deep else numbers
    calls = []
    original = _kernel.facade_props

    def traced(props, rows=None):
        calls.append(rows is not None)
        return original(props, rows)

    monkeypatch.setattr(_kernel, "facade_props", traced)
    assert isinstance(layer._props, _kernel.NumericProps)
    selected = layer.select(rows)
    assert isinstance(selected._props, _kernel.NumericProps)
    np.testing.assert_array_equal(selected._props.column("text"), expected.column("text"))
    np.testing.assert_array_equal(selected._props.column("number"), expected.column("number"))
    flat = layer.flatten()
    assert isinstance(flat._props, _kernel.NumericProps)
    np.testing.assert_array_equal(flat._props.column("text"), expected_flat)
    np.testing.assert_array_equal(flat._props.column("number"), expected_numbers)
    assert calls == [True, deep]
    # A chained selection must also use the native carrier and gather.
    chained = selected.select([0])
    assert chained._props.column("text").tolist() == ["é"]
    layer._props.put("text", "changed")
    assert flat._props.column("text")[0] == "é"


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble,
                                   np.dtype(">i8"), np.dtype(">u8"), np.dtype(">f8")])
def test_native_note_numeric_normalization_matches_array_cast(dtype):
    from davinci.writer.notes import PackedNotes

    values = np.array([[-257, -1, 1], [255, 256, 100]], dtype=np.int64)
    if np.dtype(dtype).kind == "u":
        values = np.abs(values)
    source = values.astype(dtype).T[::-1]
    packed = PackedNotes(source, source, source)
    np.testing.assert_array_equal(packed.text, np.ascontiguousarray(source, dtype=np.uint8))
    np.testing.assert_array_equal(packed.note_off, np.ascontiguousarray(source, dtype=np.uint64))
    assert not packed.text.flags.owndata
    assert not packed.note_off.flags.owndata


def test_note_paths_avoid_array_computation(monkeypatch):
    from davinci.writer.notes import _from_sequence, pack_lists, PackedNotes

    def refuse(*args, **kwargs):
        raise AssertionError("array computation in the note interface")

    monkeypatch.setattr(np, "ascontiguousarray", refuse)
    monkeypatch.setattr(np, "cumsum", refuse)
    packed = pack_lists([["a", "é"], [], ["last"]])
    assert packed.text.tobytes() == "aélast".encode()
    assert packed.item_off.tolist() == [0, 2, 2, 3]
    selected = _from_sequence([["a"], [], ["last"]], 3, np.array([0, 2]), 2)
    assert selected.text.tobytes() == b"alast"
    external = PackedNotes([97, 98], [0, 1, 2], [0, 1, 2])
    assert external.text.tobytes() == b"ab"


@pytest.mark.parametrize("transform", [{}, {"rotation": 45},
                                       {"rotation": 90}, {"magnification": 1.25}])
def test_extent_avoids_python_reductions(small_layout, native_mode, monkeypatch, transform):
    """The extent is the reference's top box (carried by a global transform as the reference carries it), built
    natively: no Python box union, and a read does not move it."""
    import klayout.db as kdb
    import davinci.layout as layout_module

    reference = kdb.Layout()
    reference.read(small_layout)
    top = reference.top_cell().bbox()
    unit = reference.dbu
    t = kdb.DCplxTrans(transform.get("magnification", 1.0), transform.get("rotation", 0.0), False, 0.0, 0.0)
    carried = kdb.DBox(top.left * unit, top.bottom * unit, top.right * unit, top.top * unit).transformed(t)
    want = carried.to_itype(unit)
    layout = Layout(small_layout)
    layout.global_transform(**transform)

    def refuse(*args, **kwargs):
        raise AssertionError("Python box union")

    monkeypatch.setattr(layout_module, "min", refuse, raising=False)
    monkeypatch.setattr(layout_module, "max", refuse, raising=False)
    assert layout.extent.coords_dbu == (want.left, want.bottom, want.right, want.top)
    layout.read_layer(1)
    assert layout.extent.coords_dbu == (want.left, want.bottom, want.right, want.top)


@pytest.mark.parametrize("deep", [False, True])
def test_empty_interaction_getters_use_native_columns(small_layout, native_mode, monkeypatch, deep):
    from davinci.arrays import InteractionArray, LatticeInteractionArray

    layer = Layout(small_layout).read_layer(1)
    if not deep:
        layer = layer.flatten()
    expected = np.zeros(0, dtype=np.int64)
    pairs = layer.polygon_interactions_array
    lattice = layer.lattice_interactions_array
    for table, names in ((pairs, ("pid_1", "pid_2")),
                         (lattice, ("pid_1", "pid_2", "aref", "dcol", "drow", "cell"))):
        assert table.size == 0
        for name in names:
            column = getattr(table, name)
            np.testing.assert_array_equal(column, expected)
            assert column.dtype == np.dtype("int64")
            assert isinstance(column.base.obj, _kernel._P8Owner)
    layer._interactions = InteractionArray([0], [1])
    layer._lattice = LatticeInteractionArray([0], [1], [2], [3], [-1], [0])
    assert layer.polygon_interactions_array is layer._interactions
    assert layer.lattice_interactions_array is layer._lattice
    assert layer._pair_frames is None and layer.interaction_groups_csr is None


@pytest.mark.parametrize("rows", [None, [], [0], [1], [0, 1]])
def test_deep_edge_report_property_gathers_are_native(small_layout, native_mode, monkeypatch, rows):
    from davinci.arrays import EdgeArray
    from davinci.props import Props
    from davinci._core import _deep_edge_report_source as deep_edge_report_source

    polygons = Layout(small_layout).read_layer(1)
    layer = Layer("edge", 1, 0, edge_array=EdgeArray(
        np.array([0, 0], dtype=np.int64),
        np.array([0, 10], dtype=np.int32), np.array([0, 0], dtype=np.int32),
        np.array([10, 10], dtype=np.int32), np.array([0, 20], dtype=np.int32)),
        layout=polygons.layout)
    identity = int(polygons.polygon_array.cell_trans_id[0])
    layer._edge_variants = _kernel.facade_sequence(2, "uint32", identity)
    layer._edge_owner_id = polygons.lay_id
    layer._register(polygons.layout.store, is_original=False)
    layer._props = Props(2)
    layer._props.put("text", np.array(["é<&", None], dtype=object))
    layer._props.put("value", np.array([1.25, float("nan")]))
    sources = np.repeat([0, 1] if rows is None else rows, 4).astype(np.int64)
    expected = layer._props.select(sources)
    calls = []
    original = _kernel.facade_props

    def traced(props, selected=None):
        calls.append(selected)
        return original(props, selected)

    # the property store is the native type (immutable, cannot be patched):
    # its select() is compiled, so no Python property selector can run
    assert isinstance(layer._props, _kernel.NumericProps)
    monkeypatch.setattr(_kernel, "facade_props", traced)
    actual = deep_edge_report_source(layer, rows)
    assert isinstance(actual._props, _kernel.NumericProps)
    assert actual.size == len(sources)
    assert calls
    for name in expected.names():
        np.testing.assert_array_equal(actual._props.column(name), expected.column(name))
    layer._props.put("text", "changed")
    np.testing.assert_array_equal(actual._props.column("text"), expected.column("text"))


@pytest.mark.parametrize("byte_count", [0, 1, 255, 256, 257, (1 << 20) + 17])
def test_native_probe_writes_preserved_pattern(tmp_path, monkeypatch, byte_count):
    from davinci.writer import lyrdb_calibration as calibration

    path = tmp_path / "pattern.bin"
    pattern = bytes(range(256))
    expected = (pattern * ((byte_count + 255) // 256))[:byte_count]
    calls = []
    original = _kernel._sp11_write_probe

    def traced(fd, count, block_size):
        calls.append((count, block_size))
        return original(fd, count, block_size)

    def refuse(*args, **kwargs):
        raise AssertionError("Python byte write loop executed")

    monkeypatch.setattr(_kernel, "_sp11_write_probe", traced)
    monkeypatch.setattr(os, "write", refuse)
    with path.open("wb", buffering=0) as stream:
        write_ns, sync_ns = calibration._write_probe(stream.fileno(), byte_count)
    assert path.read_bytes() == expected
    assert write_ns >= 0 and sync_ns >= 0
    assert calls == [(byte_count, 1 << 20)]


def test_native_probe_reports_syscall_errors():
    import errno

    with pytest.raises(OSError) as caught:
        _kernel.facade_write_probe(-1, 1, 256)
    assert caught.value.errno == errno.EBADF
    with pytest.raises(ValueError, match="probe"):
        _kernel.facade_write_probe(-1, -1, 256)
    with pytest.raises(ValueError, match="probe"):
        _kernel.facade_write_probe(-1, 1, 0)


@pytest.mark.parametrize("deep", [False, True])
def test_default_density_note_subset_gathers_native_properties(
        small_layout, native_mode, monkeypatch, deep):
    from davinci.props import Props
    from davinci.writer import density_notes, notes

    layer = Layout(small_layout).read_layer(1)
    if not deep:
        layer = layer.flatten()
    layer._props = Props(layer.size)
    for name, value in (("density_num2", 100), ("density_den2", 400),
                        ("density_lo_ppm", 500000), ("density_hi_ppm", 1000000),
                        ("density_mode", 0)):
        layer._props.put(name, value)
    selected = np.array([layer.size - 1], dtype=np.int64)
    arrays = (None, np.array([0, 1]), np.array([0, 4]),
              np.array([0, 10, 10, 0]), np.array([0, 0, 20, 20]))
    boxes = density_notes.polygon_boxes(arrays)
    expected = notes.pack_grid(density_notes.local_density_notes(
        layer._props.select(selected), boxes, 1000))
    called = []
    original = density_notes._local_density_notes

    def traced(props, selected_boxes, dbu, packed):
        called.append((isinstance(props, _kernel.NumericProps), packed))
        return original(props, selected_boxes, dbu, packed)

    # the property store is the native type (immutable, cannot be patched):
    # its select() is compiled, so no Python property selection can run
    assert isinstance(layer._props, _kernel.NumericProps)
    monkeypatch.setattr(density_notes, "_local_density_notes", traced)
    actual = notes.output_notes(layer, selected, notes.DEFAULT, 1000, arrays)
    assert called == [(True, True)]
    assert actual.text.tobytes() == expected.text.tobytes()
    np.testing.assert_array_equal(actual.note_off, expected.note_off)
    np.testing.assert_array_equal(actual.item_off, expected.item_off)
