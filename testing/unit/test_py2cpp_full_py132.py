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
"""The report's rows, input columns, attribution and deep projection against their 67173255 bodies (PY132).

The report writer's input preparation went native before this run (CY05/CY06): the writer's
``_core._report_rows``, ``_generated_*_report_arrays`` and ``_deep_report_source`` no longer call
the ``_port_p8_cmds`` bodies, and those bodies became one native call each. ``report_owner`` (two
store lookups and the base's RuntimeError) is unchanged and interface. ``polygon_report_arrays``,
``pair_report_arrays``, ``edge_report_arrays``, ``report_edge_ids``, ``report_variant_cells`` and
``deep_report_source`` had no product caller since: removed (the tests that imported three of them
call the native entry points instead).

The eight 67173255 bodies, copied below under their own names (so their calls to each other
resolve as in the base module), are compared with the writer's native entry points (and the
native functions the removed wrappers called) on CY05's layouts: generated polygons (int32, int64, a deep owner, an in-cell
owner, a reference, an original read, an unknown variant), edges (generated, original, deep,
edge and edge-pair owners, a stale owner id, no owner, ids past the owner), edge pairs (with and
without symmetry flags, packed), and every row form (None, empty, subsets, other widths; 2-D,
float, duplicate, descending, negative, past the end, past int64): the same columns (dtype and
values), projections, or error class and text. A report written by the native writer equals,
byte for byte, one written from the reference columns through the base's routing.
"""
import numpy as np
import pytest

from davinci import _core, _kernel, _port_p8_cmds as P8
from davinci._port_p8_cmds import checked_rows, flatten_layer, select_rows
from davinci.arrays import EdgeArray, EdgePairArray
from davinci.layer import Layer
from davinci.settings import settings

from test_py2cpp_full_cy05 import OUTLINES, design, edges, packed_pairs, polygon

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


# ----------------------------------------------------- the 67173255 bodies, verbatim (docstrings cut)

def report_rows(rows, size):
    """``report_rows`` at 67173255."""
    return None if rows is None else checked_rows(rows, size, "output")


def polygon_report_arrays(layer, rows):
    """``polygon_report_arrays`` at 67173255."""
    from davinci._core import _flat_generated_rows, _top_cell_index

    x, y, sizes, offsets = layer._host_row_vertices()
    chosen = report_rows(rows, sizes.size)
    if chosen is not None:
        x, y, sizes, offsets = _kernel.facade_gather_rings(x, y, sizes, chosen)
    if _flat_generated_rows(layer):
        cells = _kernel.facade_sequence(
            sizes.size, "uint32", _top_cell_index(layer.layout))
    else:
        variants = layer.polygon_array.cell_trans_id
        if chosen is not None:
            variants = _kernel.facade_column(variants, rows=chosen)
        cells = report_variant_cells(layer.layout, variants)
    return (cells, _kernel.facade_sequence(sizes.size + 1, "uint64", increment=True),
            _kernel.facade_column(offsets, "uint64"), x, y)


def pair_report_arrays(layer, rows):
    """``pair_report_arrays`` at 67173255."""
    from davinci._core import _top_cell_index

    array = layer.edge_pair_array
    chosen = report_rows(rows, array.size)
    cols = tuple(_kernel.facade_column(getattr(array, name), rows=chosen)
                 for name in ("a_x1", "a_y1", "a_x2", "a_y2",  # loop-ok: endpoint columns
                              "b_x1", "b_y1", "b_x2", "b_y2"))
    sym = (_kernel.facade_sequence(cols[0].size, "uint8")
           if array.symmetric is None else
           _kernel.facade_column(array.symmetric, "uint8", chosen))
    cells = _kernel.facade_sequence(
        cols[0].size, "uint32", _top_cell_index(layer.layout))
    return (cells, *cols, sym)


def edge_report_arrays(layer, rows):
    """``edge_report_arrays`` at 67173255."""
    from davinci._core import _top_cell_index

    array = layer.edge_array
    chosen = report_rows(rows, array.size)
    ids, *cols = (_kernel.facade_column(getattr(array, name), rows=chosen)
                  for name in ("poly_id", "x1", "y1", "x2", "y2"))  # loop-ok: edge columns
    source = report_owner(layer)
    # An edge owner can retain ids from several earlier carriers after joins
    # and clipping. They are provenance labels, not positions in this owner's
    # current edge column; only polygon and pair owners supply an index space.
    if source.lay_type != "edge":
        report_edge_ids(ids, source.size, source.lay_type)
    if (source.lay_type in ("edge", "edge_pair")
            or (not source.is_original and not source.deep_rows)):
        cells = _kernel.facade_sequence(
            ids.size, "uint32", _top_cell_index(layer.layout))
    else:
        owner_cells = report_variant_cells(layer.layout, source.polygon_array.cell_trans_id)
        cells = _kernel.facade_column(owner_cells, rows=ids)
    return (cells, *cols)


def report_edge_ids(ids, size, kind="polygon"):
    """``report_edge_ids`` at 67173255."""
    # A gather validates every id; its values are otherwise unused.
    try:
        _kernel.facade_column(_kernel.facade_sequence(size, "bool"), rows=ids)
    except (IndexError, OverflowError) as exc:
        raise ValueError(f"edge poly_id lies outside its {kind} owner") from exc


def report_owner(layer):
    """``report_owner`` at 67173255."""
    store = layer.layout.store
    if layer.edge_owner_id is not None:
        try:
            return store.base(layer.edge_owner_id)
        except KeyError:
            pass
    owner = store.id_of(layer.layer, layer.datatype, "polygon")
    if owner is None:
        raise RuntimeError("generated edges have no live polygon owner")
    return store.base(owner)


def report_variant_cells(core, variants):
    """``report_variant_cells`` at 67173255."""
    try:
        return _kernel.facade_column(core.cell_trans_columns()["cell"], "uint32", variants)
    except (IndexError, OverflowError) as exc:
        raise ValueError("polygon variant id lies outside the layout registry") from exc


def deep_report_source(layer, rows):
    """``deep_report_source`` at 67173255."""
    from davinci._core import _in_identity_frames

    if layer.layout is None:
        return None
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    rec = layer.layout.store.base(owner) if owner is not None else None
    deep = rec.deep_rows if rec is not None else layer._deep_rows
    if not deep:
        return None
    if (not layer.is_ref and rec is not None and rec.in_cells
            and _in_identity_frames(layer, rec.polygon_array.cell_trans_id)):
        return None
    chosen = report_rows(rows, layer.size)
    src = layer if chosen is None else select_rows(layer, chosen)
    return flatten_layer(src)


# ----------------------------------------------------- scenes, data and the comparison

ROWS = [None, [], [0], [0, 2], np.array([1], np.uint8), (2,), np.array([0, 1, 2], np.uint64),
        np.array([[0]]), [0.5], [1, 1], [2, 0], [-1], [99], np.array([1 << 63], np.uint64)]
RING = [(0, 0), (0, 12), (7, 0)]


def scene(tmp_path):
    """CY05's design with every receiver kind of this package on it, by name."""
    core = design(tmp_path, 2)
    original = core.read_layer(7, 1)
    variant = int(original.polygon_array.cell_trans_id[0])
    out = {"original": original, "flat32": polygon(core, OUTLINES), "flat64": polygon(core, OUTLINES, np.int64),
           "deep": polygon(core, [RING, RING[::-1], RING], variants=[variant] * 3, deep=True),
           "unknown variant": polygon(core, [RING], variants=[1 << 20], deep=True)}
    in_cell = out["in cell"] = polygon(core, [RING], variants=[variant], deep=True)
    in_cell._in_cells = True
    core.store.base(in_cell.lay_id).in_cells = True
    out["deep ref"] = out["deep"].select([0, 2])
    x, y = np.array([-(1 << 31), 17, (1 << 31) - 2], np.int32), np.array([9, 9, -11], np.int32)
    coords = (x, y, x + 1, y)
    flags = np.array([True, False, True])
    pairs = out["pairs"] = Layer("edge_pair", 7, 1, layout=core, edge_pair_array=EdgePairArray(
        *coords, x + 1, y, x, y, symmetric=flags))
    pairs._register(core.store, is_original=False)
    out["pairs plain"] = Layer("edge_pair", 7, 1, layout=core, edge_pair_array=EdgePairArray(*coords, *coords))
    out["pairs packed"] = packed_pairs(core, 5, True)

    def edge(ids, owner):
        return edges(core, (np.array(ids, np.int64), *coords), owner)
    out.update({"edges generated": edge([2, 2, 0], out["flat32"].lay_id),
                "edges original": edge([0, 0, 0], original.lay_id),
                "edges deep": edge([2, 0, 1], out["deep"].lay_id),
                "edges past owner": edge([0, 9, 0], out["flat32"].lay_id),
                "edges negative id": edge([0, -1, 0], out["flat32"].lay_id),
                "edges of pairs": edge([1, 2, 0], pairs.lay_id),
                "edges stale owner": edge([0, 0, 0], 1 << 40)})
    out["edges of edges"] = edge([7, 8, 9], out["edges generated"].lay_id)
    orphan = out["edges no owner"] = Layer("edge", 8, 3, layout=core, edge_array=EdgeArray(
        np.zeros(3, np.int64), *coords))
    orphan._register(core.store, is_original=False)
    return core, out


def data(value):
    """An answer as comparable data: columns by (dtype, values), a projection by its rows, a record by its kind."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, tuple):
        return tuple(data(item) for item in value)  # loop-ok: a few columns
    if isinstance(value, Layer):
        x, y, sizes, _offsets = value._host_row_vertices()
        return (value.lay_type, value.size, _core._flat_generated_rows(value), data((x, y, sizes)))
    if hasattr(value, "lay_type") and hasattr(value, "is_original"):
        return ("record", value.lay_type, value.size, value.is_original, bool(value.deep_rows))
    array = np.asarray(value)
    return (array.dtype.str, array.tolist())


def outcome(call):
    """``("value", data)`` or ``("raised", class, text)``."""
    try:
        return ("value", data(call()))
    except Exception as error:  # the outcome IS the class and the text
        return ("raised", type(error).__name__, str(error))


def same(reference, *bodies):
    """Every body's outcome equals the reference's; that outcome."""
    want = outcome(reference)
    for body in bodies:  # loop-ok: the entry points
        assert outcome(body) == want
    return want


@pytest.mark.parametrize("size", [0, 3])
@pytest.mark.parametrize("rows", ROWS, ids=[f"{k}" for k in range(len(ROWS))])  # loop-ok: stable ids
def test_the_row_selection_checks_as_the_reference(rows, size):
    same(lambda: report_rows(rows, size), lambda: _core._report_rows(rows, size), lambda: P8.report_rows(rows, size))


@pytest.mark.parametrize("name", ["original", "flat32", "flat64", "deep", "unknown variant", "in cell", "deep ref"])
def test_the_polygon_columns_and_projections_answer_as_the_reference(tmp_path, name):
    _core_layout, layers = scene(tmp_path)
    layer = layers[name]
    answers = {}
    for rows in ROWS:  # loop-ok: row forms
        answers[repr(rows)] = (
            same(lambda: polygon_report_arrays(layer, rows), lambda: _core._generated_polygon_report_arrays(layer, rows)),
            same(lambda: deep_report_source(layer, rows), lambda: _core._deep_report_source(layer, rows)))
    columns, projection = answers["None"]
    if name == "unknown variant":
        assert columns == ("raised", "ValueError", "polygon variant id lies outside the layout registry")
    elif name != "original":  # an original read takes the writer's stored path, not this one
        assert columns[0] == "value", columns
    if name in ("deep", "deep ref"):
        assert projection[0] == "value" and projection[1] is not None, projection
    elif name in ("flat32", "flat64", "in cell"):
        assert projection == ("value", None), projection
    assert answers["[0.5]"][0][0] == "raised" and answers["[-1]"][0][0] == "raised"


@pytest.mark.parametrize("name", ["pairs", "pairs plain", "pairs packed", "edges generated", "edges original",
                                  "edges deep", "edges past owner", "edges negative id", "edges of pairs",
                                  "edges stale owner", "edges of edges", "edges no owner"])
def test_the_edge_and_pair_columns_answer_as_the_reference(tmp_path, name):
    _core_layout, layers = scene(tmp_path)
    layer = layers[name]
    if name.startswith("pairs"):
        def bodies(rows):
            return (lambda: pair_report_arrays(layer, rows), lambda: _core._generated_edge_pair_report_arrays(layer, rows))
    else:
        def bodies(rows):
            return (lambda: edge_report_arrays(layer, rows), lambda: _core._generated_edge_report_arrays(layer, rows))
    answers = {repr(rows): same(*bodies(rows)) for rows in ROWS}  # loop-ok: row forms
    refused = {"edges past owner": ("ValueError", "edge poly_id lies outside its polygon owner"),
               "edges negative id": ("ValueError", "edge poly_id lies outside its polygon owner"),
               "edges no owner": ("RuntimeError", "generated edges have no live polygon owner")}
    if name in refused:
        assert answers["None"] == ("raised", *refused[name])
    else:
        assert answers["None"][0] == "value", answers["None"]
    if not name.startswith("pairs"):
        same(lambda: report_owner(layer), lambda: P8.report_owner(layer))


IDS = [[], [0], [2, 0, 2], [3], [-1], np.array([2], np.uint8), np.array([1 << 63], np.uint64), np.array([[0]])]


@pytest.mark.parametrize("kind", ["polygon", "edge_pair"])
@pytest.mark.parametrize("size", [0, 3])
def test_the_provenance_check_answers_as_the_reference(size, kind):
    for ids in IDS:  # loop-ok: id forms
        same(lambda: report_edge_ids(ids, size, kind), lambda: _kernel._report_validate_provenance(ids, size, kind))


def test_the_variant_cells_answer_as_the_reference(tmp_path):
    core, _layers = scene(tmp_path)
    count = len(core.cell_trans_columns()["cell"])
    forms = [np.zeros(0, np.uint32), np.arange(count, dtype=np.uint32), np.array([count], np.uint32),
             np.array([-1], np.int64), np.array([1 << 63], np.uint64), [0, 0], np.array([0], np.int8)]
    for variants in forms:  # loop-ok: variant forms
        same(lambda: report_variant_cells(core, variants), lambda: _kernel._report_cells(core, variants).export())


def reference_report(model, layer, rows):
    """The base writer's routing of a generated layer, over the reference bodies."""
    if layer.lay_type.removesuffix("_ref") == "edge":
        return model.add_output_edge_arrays("A.B", "<rule>", *edge_report_arrays(layer, rows))
    if layer.lay_type.removesuffix("_ref") == "edge_pair":
        return model.add_output_edge_pair_arrays("A.B", "<rule>", *pair_report_arrays(layer, rows))
    deep = deep_report_source(layer, rows)
    if deep is not None:
        layer, rows = deep, None
    return model.add_output_arrays("A.B", "<rule>", *polygon_report_arrays(layer, rows))


@pytest.mark.parametrize("name", ["flat32", "flat64", "deep", "in cell", "deep ref", "pairs", "pairs packed",
                                  "edges generated", "edges original", "edges of pairs", "edges of edges"])
def test_the_report_bytes_equal_the_reference_routing(tmp_path, name):
    core, layers = scene(tmp_path)
    layer = layers[name]
    for k, rows in enumerate([None, [0], [0, 2]]):  # loop-ok: three selections
        out, expected = tmp_path / f"out{k}.lyrdb", tmp_path / f"ref{k}.lyrdb"
        writer, model = _core.Report(out, core, "same document", 1), _core.Report(expected, core, "same document", 1)
        mine = outcome(lambda: writer.add_output(layer, "A.B", "<rule>", rows=rows, notes=None))
        theirs = outcome(lambda: reference_report(model, layer, rows))
        assert mine == theirs
        if mine[0] == "value":
            writer.save()
            model.save()
            assert out.read_bytes() == expected.read_bytes()
        assert k or mine[0] == "value", mine


def test_the_live_wrappers_remain_and_the_uncalled_ones_are_gone(monkeypatch):
    calls = []
    real = _kernel._report_rows_handle

    def spied(*args):
        calls.append(args)
        return real(*args)
    monkeypatch.setattr(_kernel, "_report_rows_handle", spied)
    assert P8.report_rows([0], 3).tolist() == [0] and len(calls) == 1  # the notes writer's one native call
    assert callable(P8.report_owner)  # the report input's owner lookup
    gone = ("polygon_report_arrays", "pair_report_arrays", "edge_report_arrays", "report_edge_ids",
            "report_variant_cells", "deep_report_source", "deep_edge_report_source")
    assert not any(hasattr(P8, name) for name in gone)  # loop-ok: seven names
