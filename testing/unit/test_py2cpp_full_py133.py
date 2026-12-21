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
"""Deep edge rows projected for a report, against the 67173255 body (PY133).

``deep_edge_report_source`` went native before this run (CY05/CY06): the writer's
``_core._deep_edge_report_source`` is one call to ``_kernel._report_project_source(layer, rows,
True)``. The ``_port_p8_cmds`` wrapper had no product caller since: removed (its two tests call
the native entry point).

The 67173255 body, copied below, runs with one stand-in: ``_kernel.facade_stable_order`` (the
stable order of an integer key column, removed with its last caller) is patched in as NumPy's
stable argsort, the same order. It is compared with the writer's native entry point on CY05's
layout: edge rows carrying variants (int32, int64, with properties, a
reference, no owner, a variant outside the registry), rows attributed through a deep flag and
their polygon owner, and receivers that project nothing (flat generated edges, edge pairs,
polygons), over 14 row forms: the same projected columns, owner and properties, None, or error
class and text. A report written by the native writer equals, byte for byte, one written from
the reference projection through the base writer's routing.
"""
import numpy as np
import pytest

from davinci import _core, _kernel
from davinci._port_p8_cmds import is_flat_rows, row_variants, select_rows
from davinci.arrays import EdgeArray as Edges, EdgePairArray
from davinci.layer import Layer as LayerClass
from davinci.props import Props
from davinci.settings import settings as run_settings

from test_py2cpp_full_cy05 import OUTLINES, design, edges, polygon
from test_py2cpp_full_py132 import ROWS, edge_report_arrays, report_rows

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu_and_stand_in(monkeypatch):
    """The CPU route, and the removed stable-order kernel as NumPy's stable argsort."""
    monkeypatch.setattr(run_settings, "device", "cpu")
    monkeypatch.setattr(_kernel, "facade_stable_order", stable_order, raising=False)


def stable_order(keys):
    """Positions ordering ``keys`` ascending, ties in row order: what ``facade_stable_order`` gave."""
    return np.argsort(np.asarray(keys), kind="stable")


def deep_edge_report_source(layer, rows):
    """``deep_edge_report_source`` at 67173255, verbatim (its docstring cut)."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    if layer._lay_type.removesuffix("_ref") != "edge" or is_flat_rows(layer):
        return None
    chosen = report_rows(rows, layer.size)
    src = layer if chosen is None else select_rows(layer, chosen)
    variants = row_variants(src)
    if variants is None:
        return None
    array = src.edge_array
    x = _kernel.facade_points(array.x1, array.x2).reshape(-1)
    y = _kernel.facade_points(array.y1, array.y2).reshape(-1)
    sizes = _kernel.facade_sequence(array.size, value=2)
    offsets = _kernel.facade_offsets(sizes)
    projected = layout_tree(src._layout).expand(
        x, y, offsets[:-1], sizes, variants, host=True, edge_rows=True,
        threads=settings.threads or 1, with_source=True, budget=_memory_box_bytes())
    order = _kernel.facade_stable_order(projected[3])
    sizes = projected[0]
    x, y = (_kernel.facade_column(c) for c in projected[1:3])  # loop-ok: columns
    ids = _kernel.facade_sequence(sizes.size, increment=True)
    out = Layer("edge", src.layer, src.datatype,
                edge_array=EdgeArray(ids, *(
                    _kernel.facade_column(c, rows=order)
                    for c in (x[::2], y[::2], x[1::2], y[1::2]))),  # loop-ok: columns
                layout=src._layout)
    out._register(src._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    if src._props is not None:
        out._props = _kernel.facade_props(
            src._props, _kernel.facade_column(projected[3], rows=order))
    return out


def scene(tmp_path):
    """CY05's design (a LEAF box placed twice) with every receiver kind of this package, by name."""
    core = design(tmp_path, 2)
    original = core.read_layer(7, 1)
    variant = int(original.polygon_array.cell_trans_id[0])
    coords = (np.array([0, 7, 3], np.int32), np.array([0, 0, 12], np.int32),
              np.array([7, 0, 0], np.int32), np.array([0, 12, 0], np.int32))
    ids, variants = np.zeros(3, np.int64), np.full(3, variant, np.uint32)
    out = {"variants": edges(core, (ids, *coords), original.lay_id, variants),
           "variants int64": edges(core, (ids, *(c.astype(np.int64) for c in coords)), original.lay_id, variants),
           "variants no owner": edges(core, (ids, *coords), None, variants),
           "unknown variant": edges(core, (ids, *coords), original.lay_id, np.full(3, 1 << 20, np.uint32)),
           "flat generated": edges(core, (ids, *coords), polygon(core, OUTLINES).lay_id),
           "polygons": original,
           "pairs": LayerClass("edge_pair", 7, 1, layout=core, edge_pair_array=EdgePairArray(*coords, *coords))}
    out["variants ref"] = out["variants"].select([0, 2])
    props = Props(3)
    props.put("text", np.array(["é<&", None, "z"], dtype=object))
    props.put("value", np.array([1.25, float("nan"), -3.0]))
    out["variants props"] = edges(core, (ids, *coords), original.lay_id, variants)
    out["variants props"]._props = props
    deep = out["deep flag"] = LayerClass("edge", 7, 1, layout=core, edge_array=Edges(ids, *coords))
    deep._edge_owner_id, deep._deep_rows = original.lay_id, True
    deep._register(core.store, is_original=False)
    return core, out


def data(value):
    """A projection as comparable data: its kind, size, own-owner flag, edge columns and properties."""
    if not isinstance(value, LayerClass):
        return value
    array = value.edge_array
    columns = [np.asarray(getattr(array, name)) for name in ("poly_id", "x1", "y1", "x2", "y2")]  # loop-ok
    props = None if value._props is None else {
        name: [repr(v) for v in np.asarray(value._props.column(name)).tolist()]  # loop-ok: a few rows
        for name in value._props.names()}  # loop-ok: two columns
    return (value.lay_type, value.size, value.edge_owner_id == value.lay_id,
            [(c.dtype.str, c.tolist()) for c in columns], props)  # loop-ok: five columns


def outcome(call):
    """``("value", data)`` or ``("raised", class, text)``."""
    try:
        return ("value", data(call()))
    except Exception as error:  # the outcome IS the class and the text
        return ("raised", type(error).__name__, str(error))


PROJECTING = ("variants", "variants int64", "variants no owner", "variants ref", "variants props", "deep flag")


@pytest.mark.parametrize("name", [*PROJECTING, "unknown variant", "flat generated", "polygons", "pairs"])
def test_the_projection_answers_as_the_reference(tmp_path, monkeypatch, name):
    _core_layout, layers = scene(tmp_path)
    layer = layers[name]
    native = []
    real = _kernel._report_project_source

    def spied(*args):
        native.append(args[2])
        return real(*args)
    monkeypatch.setattr(_kernel, "_report_project_source", spied)
    answers = {}
    for rows in ROWS:  # loop-ok: row forms
        want = outcome(lambda: deep_edge_report_source(layer, rows))
        assert outcome(lambda: _core._deep_edge_report_source(layer, rows)) == want, rows
        answers[repr(rows)] = want
    assert native and set(native) == {True}
    if name in PROJECTING:
        assert answers["None"][0] == "value" and answers["None"][1] is not None, answers["None"]
        assert answers["[0.5]"][0] == "raised" and answers["[99]"][0] == "raised"
    elif name != "unknown variant":
        assert all(answer == ("value", None) for answer in answers.values())  # loop-ok: row forms
    if name == "variants props":
        assert answers["None"][1][4] is not None


def reference_report(model, layer, rows):
    """The base writer's routing of an edge layer: the deep projection first, then the edge columns."""
    projected = deep_edge_report_source(layer, rows)
    if projected is not None:
        layer, rows = projected, None
    return model.add_output_edge_arrays("A.B", "<rule>", *edge_report_arrays(layer, rows))


@pytest.mark.parametrize("name", [*PROJECTING, "flat generated"])
def test_the_report_bytes_equal_the_reference_projection(tmp_path, name):
    core, layers = scene(tmp_path)
    layer = layers[name]
    for k, rows in enumerate([None, [0], [0, 1]]):  # loop-ok: three selections (the reference holds two rows)
        out, expected = tmp_path / f"out{k}.lyrdb", tmp_path / f"ref{k}.lyrdb"
        writer, model = _core.Report(out, core, "same document", 1), _core.Report(expected, core, "same document", 1)
        mine = outcome(lambda: writer.add_output(layer, "A.B", "<rule>", rows=rows, notes=None))
        assert mine == outcome(lambda: reference_report(model, layer, rows))
        assert mine[0] == "value", mine
        writer.save()
        model.save()
        assert out.read_bytes() == expected.read_bytes()
