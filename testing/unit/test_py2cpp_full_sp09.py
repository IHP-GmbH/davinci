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
"""An output's notes against the reference body (67173255), and ``notes_format=``.

``output_notes`` keeps every form of its 67173255 body -- None, NOTES_DEFAULT, a property name,
a sequence -- with the same answers and refusals, and refuses a callable before calling it
(rulings 5 and 21). ``notes_format=`` fills a printf-style line per written row in C++
(``facade_format_notes``); each case is compared with Python's own ``%`` over the same named
values, the oracle: polygons, edges and edge pairs, owners and references, whole layers and
subsets, absent values, every conversion with flags, widths and precisions, non-ASCII text; and
every refusal with its class, text and order, before anything is written.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from davinci import _core, _kernel
from davinci.arrays import EdgePairArray
from davinci.layer import Layer
from davinci.props import Props
from davinci.settings import settings
from davinci.writer import notes as notes_module
from test_py2cpp_full_cy05 import design, edges, polygon

pytestmark = pytest.mark.host

RINGS = [[(0, 0), (0, 10), (10, 10), (10, 0)],
         [(-30, 5), (-30, 45), (40, 45), (40, 5), (20, 5), (20, 25), (0, 25), (0, 5)],
         [(7, -3), (9, 4), (2, 11)]]
EDGES = [(0, 0, 10, 0), (-5, 3, 4, 15), (2, 2, 2, 2)]
PAIRS = [(0, 0, 10, 0, 0, 7, 10, 7), (0, 0, 10, 10, 0, 10, 10, 0), (0, 0, 3, 0, 8, 4, 20, 9)]
NUMBERS = "%(ratio)d|%(ratio)i|%(ratio)+.2f|%(ratio)e|%(ratio)E|%(ratio)g|%(ratio)G|%(ratio)F|" \
          "%(ratio)#g|%(ratio)08.3f|%(ratio)-8.1f|%(ratio) d|%(ratio)#.0f|%(ratio).3d|%(ratio)ld|%%"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


@pytest.fixture()
def calls(monkeypatch):
    """Count the native fills: every format answer must come from one."""
    seen = []
    native = _kernel.facade_format_notes

    def counted(*args):
        seen.append(args[0])
        return native(*args)

    monkeypatch.setattr(_kernel, "facade_format_notes", counted)
    return seen


def base_output_notes(layer, rows, notes, dbu, arrays=None):
    """``output_notes`` at 67173255, verbatim (its helpers are the module's; never given a callable)."""
    m = notes_module
    if notes is None:
        return None
    size = int(layer.size)
    sel = m._positions(rows, size)
    n_written = size if sel is None else int(sel.size)
    if notes is m.DEFAULT:
        return m._default(layer, sel, dbu, arrays)
    if isinstance(notes, str):
        return m._from_column(layer, notes, sel)
    if isinstance(notes, (bytes, bytearray)):
        raise TypeError("notes are str, not bytes")
    try:
        seq = list(notes)
    except TypeError:
        raise TypeError(f"notes take None, a property name, a callable or "
                        f"a sequence, not {type(notes).__name__}") from None
    return m._from_sequence(seq, size, sel, n_written)


def unpacked(packed):
    """Per item, its notes as str (None stays None)."""
    if packed is None:
        return None
    text, note_off, item_off = packed.text.tobytes(), packed.note_off, packed.item_off
    kind = None if packed.kind is None else packed.kind.tolist()
    return kind, [[text[note_off[j]:note_off[j + 1]].decode("utf-8") for j in range(item_off[i], item_off[i + 1])]
                  for i in range(packed.count)]


def outcome(call):
    try:
        return "ok", unpacked(call())
    except Exception as error:  # noqa: BLE001 -- the outcome IS the error
        return type(error), str(error)


def with_props(layer):
    props = Props(layer.size)
    props.put("why", np.array(["narrow", None, "héllo wörld"][:layer.size], dtype=object))
    props.put("ratio", np.array([3.75, math.nan, -2.5][:layer.size]))
    props.put("big", np.array([1.5e300, math.inf, 2.0][:layer.size]))
    layer._props = props
    return layer


def polygons(tmp_path):
    core = design(tmp_path)
    return core, with_props(polygon(core, RINGS))


def edge_layer(core):
    columns = [np.array(c, np.int32) for c in zip(*EDGES)]
    return with_props(edges(core, (np.zeros(len(EDGES), np.int64), *columns), None))


def pair_layer(core):
    columns = [np.array(c, np.int32) for c in zip(*PAIRS)]
    return with_props(Layer("edge_pair", 2, 0, layout=core, edge_pair_array=EdgePairArray(*columns)))


def twice_area(ring):
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]))


def point_to_edge(p, a, b):
    dx, dy, qx, qy = b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0 or qx * dx + qy * dy <= 0:
        return math.sqrt(float(qx * qx + qy * qy))
    if qx * dx + qy * dy >= length2:
        return math.sqrt(float((p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2))
    return float(abs(dx * qy - dy * qx)) / math.sqrt(float(length2))


def touch(a1, a2, b1, b2):
    def turn(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)

    def within(a, p, b):
        return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])

    o1, o2, o3, o4 = turn(a1, a2, b1), turn(a1, a2, b2), turn(b1, b2, a1), turn(b1, b2, a2)
    return ((o1 != o2 and o3 != o4) or (o1 == 0 and within(a1, b1, a2)) or (o2 == 0 and within(a1, b2, a2))
            or (o3 == 0 and within(b1, a1, b2)) or (o4 == 0 and within(b1, a2, b2)))


def measures(kind, shape, dbu):
    """A row's measures in microns, computed as the C++ computes them."""
    points = shape if kind == "polygon" else [shape[k:k + 2] for k in range(0, len(shape), 2)]
    xs, ys, unit = [p[0] for p in points], [p[1] for p in points], float(dbu)
    out = {"left": float(min(xs)) / unit, "bottom": float(min(ys)) / unit,
           "right": float(max(xs)) / unit, "top": float(max(ys)) / unit}
    if kind == "polygon":
        out["area"] = float(abs(twice_area(shape))) / 2.0 / (unit * unit)
    elif kind == "edge":
        out["length"] = math.sqrt(float((xs[1] - xs[0]) ** 2 + (ys[1] - ys[0]) ** 2)) / unit
    else:
        a1, a2, b1, b2 = points
        nearest = min(point_to_edge(a1, b1, b2), point_to_edge(a2, b1, b2),
                      point_to_edge(b1, a1, a2), point_to_edge(b2, a1, a2))
        out["distance"] = (0.0 if touch(a1, a2, b1, b2) else nearest) / unit
    return out


def oracle(spec, layer, kind, shapes, rows, dbu, numbering=None):
    """Python's ``%`` over each written row's named values; no note where a property is absent.

    ``numbering`` gives each written row's ``row`` when it is not the owner's position (a reference).
    """
    names = notes_module.NoteFormat(spec).names
    props = layer._props
    written = range(layer.size) if rows is None else rows
    items = []
    for k, row in enumerate(written):
        values = measures(kind, shapes[row], dbu)
        values["row"] = row if numbering is None else numbering[k]
        for name in props.names():
            values[name] = props.column(name)[row]
        used = {name: values[name] for name in names}
        absent = any(v is None or (isinstance(v, float) and math.isnan(v)) for v in used.values())
        items.append([] if absent else [spec % used])
    return [0] * sum(map(len, items)), items


@pytest.mark.parametrize("notes", [None, notes_module.DEFAULT, "why", "ratio", "missing",
                                   [["a"], ["b", "c"], []], [["a"], ["b"]], ["one", "line"], ("x",), b"x",
                                   bytearray(b"x"), [[1], ["b"], []], []])
@pytest.mark.parametrize("rows", [None, [0, 2], [1]])
def test_the_kept_forms_answer_as_the_base(tmp_path, notes, rows):
    core, layer = polygons(tmp_path)
    got = outcome(lambda: notes_module.output_notes(layer, rows, notes, int(core.dbu)))
    assert got == outcome(lambda: base_output_notes(layer, rows, notes, int(core.dbu)))


def test_a_form_the_module_does_not_take_names_the_kept_forms(tmp_path):
    core, layer = polygons(tmp_path)
    with pytest.raises(TypeError) as caught:
        notes_module.output_notes(layer, None, 5, int(core.dbu))
    assert str(caught.value) == "notes take None, a property name or a sequence, not int"


def test_a_callable_is_refused_before_it_is_called(tmp_path):
    core, layer = polygons(tmp_path)
    seen = []
    with pytest.raises(TypeError) as caught:
        notes_module.output_notes(layer, None, lambda row: seen.append(row) or ["x"], int(core.dbu))
    assert str(caught.value) == ("notes take None, a property name or a sequence; a callable is not taken -- "
                                 "write the line with notes_format=")
    assert seen == []


@pytest.mark.parametrize("rows", [None, [0, 2], [2], []])
@pytest.mark.parametrize("spec", [
    NUMBERS, "%(why)s|%(why)-12s|%(why)12s|%(why).3s|%(why)-4.2s|%(why)05s", "plain text, no value",
    "row %(row)d at (%(left).3f, %(bottom).3f)-(%(right).3f, %(top).3f) area %(area).6f",
    "%(ratio).1f %(why)s %(row)03d", "%(big)g %(row)d", ""])
def test_polygon_formats_match_python(tmp_path, calls, spec, rows):
    core, layer = polygons(tmp_path)
    dbu = int(core.dbu)
    got = unpacked(notes_module.output_notes(layer, rows, notes_module.NoteFormat(spec), dbu))
    assert got == oracle(spec, layer, "polygon", RINGS, rows, dbu)
    assert len(calls) == 1 and calls[0] is layer


@pytest.mark.parametrize("rows", [None, [1, 2]])
def test_edge_and_pair_measures_match_python(tmp_path, calls, rows):
    core = design(tmp_path)
    dbu = int(core.dbu)
    for kind, layer, shapes, spec in (
            ("edge", edge_layer(core), EDGES, "%(length).9g [%(left)g %(bottom)g %(right)g %(top)g] %(row)d"),
            ("edge_pair", pair_layer(core), PAIRS, "%(distance).12g at %(left).3f,%(top).3f %(why)s")):
        got = unpacked(notes_module.output_notes(layer, rows, notes_module.NoteFormat(spec), dbu))
        assert got == oracle(spec, layer, kind, shapes, rows, dbu)
    assert len(calls) == 2


def test_a_reference_formats_its_own_rows(tmp_path, calls):
    core, layer = polygons(tmp_path)
    ref = layer.select(np.array([0, 2], dtype=np.int64))
    spec = "%(row)d %(area).4f %(left)g %(ratio).2f"
    got = unpacked(notes_module.output_notes(ref, None, notes_module.NoteFormat(spec), int(core.dbu)))
    assert got == oracle(spec, layer, "polygon", RINGS, [0, 2], int(core.dbu), numbering=[0, 1])
    assert len(calls) == 1 and calls[0] is ref


@pytest.mark.parametrize("spec,error,text", [
    ("%d", ValueError, "notes_format: the placeholder at character 0 names no value -- every placeholder is "
                       "%(name) and a conversion, e.g. %(ratio).3f"),
    ("x %(a", ValueError, "notes_format: the placeholder at character 2 has no closing ')'"),
    ("%()d", ValueError, "notes_format: the placeholder at character 0 names no value"),
    ("%(a(b))s", ValueError, "notes_format: the placeholder at character 0: a value's name holds no '('"),
    ("%(a)*d", ValueError, "notes_format: the placeholder at character 0: a width is a number, not '*'"),
    ("%(a).*f", ValueError, "notes_format: the placeholder at character 0: a precision is a number, not '*'"),
    ("%(a)", ValueError, "notes_format: %(a): the placeholder ends before its conversion"),
    ("%(a)q", ValueError, "notes_format: %(a)q: the conversion is one of d, i, f, F, e, E, g, G and s"),
    ("%(a)x", ValueError, "notes_format: %(a)x: the conversion is one of d, i, f, F, e, E, g, G and s"),
    ("%(a)1000d", ValueError, "notes_format: %(a)1000d: a width or a precision is at most 999"),
    ("%(a).1000f", ValueError, "notes_format: %(a).1000f: a width or a precision is at most 999"),
    (b"%(a)d", TypeError, "notes_format takes a str, not bytes"),
])
def test_a_malformed_format_is_refused_by_its_placeholder(spec, error, text):
    with pytest.raises(error) as caught:
        notes_module.NoteFormat(spec)
    assert type(caught.value) is error and str(caught.value) == text


@pytest.mark.parametrize("spec,error,text", [
    ("%(nope)d", ValueError, "notes_format: %(nope)d names 'nope', which is neither a property of the layer "
                             "nor one of row, left, bottom, right, top, area"),
    ("%(length)f", ValueError, "notes_format: %(length)f names 'length', which is neither a property of the "
                               "layer nor one of row, left, bottom, right, top, area"),
    ("%(why)d", TypeError, "notes_format: %(why)d: 'why' is text; write it with s"),
    ("%(ratio)s", TypeError, "notes_format: %(ratio)s: 'ratio' is a number; write it with d, i, f, F, e, E, g or G"),
    ("%(row)s", TypeError, "notes_format: %(row)s: 'row' is a number; write it with d, i, f, F, e, E, g or G"),
    ("%(why)d %(nope)d", TypeError, "notes_format: %(why)d: 'why' is text; write it with s"),
    ("%(nope)d %(why)d", ValueError, "notes_format: %(nope)d names 'nope', which is neither a property of the "
                                     "layer nor one of row, left, bottom, right, top, area"),
    ("%(big)d", OverflowError, "notes_format: %(big)d: row 0 holds " + "%.17g" % 1.5e300
                               + ", which no 64-bit integer holds"),
    ("%(ratio)f %(big)i", OverflowError, "notes_format: %(big)i: row 0 holds " + "%.17g" % 1.5e300
                                         + ", which no 64-bit integer holds"),
])
def test_a_name_or_value_that_does_not_fit_is_refused_in_order(tmp_path, spec, error, text):
    core, layer = polygons(tmp_path)
    with pytest.raises(error) as caught:
        notes_module.output_notes(layer, None, notes_module.NoteFormat(spec), int(core.dbu))
    assert type(caught.value) is error and str(caught.value) == text


def test_an_integer_of_a_row_without_a_note_is_not_refused(tmp_path):
    """Row 1's big is inf, but its ratio is absent: the row gets no note, so nothing refuses it."""
    core, layer = polygons(tmp_path)
    got = unpacked(notes_module.output_notes(layer, [1, 2], notes_module.NoteFormat("%(big)d %(ratio)f"),
                                             int(core.dbu)))
    assert got == ([0], [[], ["2 -2.500000"]])


def test_the_report_writes_the_format_and_refuses_both_keywords(tmp_path):
    core, layer = polygons(tmp_path)
    path = tmp_path / "format.lyrdb"
    report = _core.Report(path, core)
    with pytest.raises(TypeError) as caught:
        report.add_output(layer, "B", notes=None, notes_format="%(row)d")
    assert str(caught.value) == "notes= and notes_format= both give a marker's text; pass one of them"
    with pytest.raises(TypeError) as caught:
        report.add_output(layer, "B", notes_format=3)
    assert str(caught.value) == "notes_format takes a str, not int"
    assert report.layer_count == report.item_count == 0
    assert report.add_output(layer, "F", rows=[0, 2], notes_format="w=%(why)s & <%(area).1f>") == 2
    report.save()
    root = ET.parse(path).getroot()
    values = [[v.text for v in item.iterfind("values/value")][1:] for item in root.iterfind(".//item")]
    area = ["%.1f" % measures("polygon", RINGS[k], int(core.dbu))["area"] for k in (0, 2)]
    assert values == [[f"text: 'w=narrow & <{area[0]}>'"],
                      [f"text: 'w=h\\303\\251llo w\\303\\266rld & <{area[1]}>'"]]
