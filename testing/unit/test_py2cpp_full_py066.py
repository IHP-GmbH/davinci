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
"""Relation selections, edge clips and sizing against the reference bodies (67173255).

``Mixin._p2_relation``, ``Mixin._p2_clip`` and ``Mixin.sized`` stay interface: argument checks, the
operands' merged-or-raw choice, then one compiled whole-column call each. The relation body is the
one that changed since the reference (its row positions and property rows are now native-owned),
so it is compared with the 67173255 body, copied verbatim, over every relation, count window,
operand kind, raw receivers, property rows and the refusals.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
from davinci.props import Props
from davinci.settings import settings

import _gdsgen as g

pytestmark = pytest.mark.host

POLYGON_RELATIONS = ("inside", "not_inside", "outside", "not_outside", "interacting", "not_interacting",
                     "overlapping", "not_overlapping", "covering", "not_covering")
EDGE_RELATIONS = ("inside", "not_inside", "outside", "not_outside", "interacting", "not_interacting")
WINDOWS = ((), (1,), (2,), (1, 1), (2, 5), (3, 1))


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def base_relation(self, other, name, counts=()):
    """``Mixin._p2_relation`` at 67173255, verbatim."""
    from davinci._cppops import _kind
    from davinci.cpproute import CppLayer

    p2._relation_argument(self, other, name)
    window = p2._counts(counts, name)
    kind, partner = _kind(self), _kind(other)
    right = CppLayer.adopt(other)
    receiver, right = p2._relation_operands(self, right, kind, partner, name, counts)
    props = receiver._props
    if kind == partner == "polygon":
        mine, props = receiver._p2_rows_props() if receiver._raw else (receiver._p2_operand(), props)
        theirs = right._p2_operand()
        picked = _kernel.port_p2_polygons(mine, theirs, name, *window)
    elif kind == "polygon" and partner == "edge" and name in ("interacting", "not_interacting"):
        mine, props = receiver._p2_rows_props() if receiver._raw else (receiver._p2_operand(), props)
        picked = _kernel.port_p2_polygons(mine, right._cpp_edges(), name, *window)
    elif kind == "edge" and partner in ("edge", "polygon"):
        mine = receiver._cpp_edges()
        theirs = right._cpp_edges() if partner == "edge" else right._p2_operand()
        picked = _kernel.port_p2_edge_relation(mine, theirs, name, *window)
        props = p2._edge_properties(receiver)
    else:
        raise TypeError(f"{name} requires compatible polygon or edge layers")
    rows = _kernel.port_p2_selected_rows(mine, picked) if kind == "polygon" else mine.rows_of(picked)
    out = receiver._p2_reference(name, mine, rows, picked)
    if props is not None:
        out._props = props.select(rows)
    return out


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _write(tmp_path, deep):
    body = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
            + g.boundary(1, 0, _rect(2500, 0, 3000, 500)) + g.boundary(1, 0, _rect(6000, 0, 6400, 400))
            + g.boundary(1, 0, [(7000, 0), (7600, 0), (7000, 600)])
            + g.boundary(2, 0, _rect(200, -100, 1200, 1000)) + g.boundary(2, 0, _rect(2600, 100, 2900, 400))
            + g.boundary(2, 0, _rect(4000, 0, 5000, 1000)) + g.boundary(2, 0, _rect(6400, 0, 6800, 400))
            + g.boundary(2, 0, _rect(7100, 50, 7300, 250)))
    if deep:
        leaf = g.structure("LEAF", body)
        placed = b"".join(g.sref("LEAF", i * 10000, 0, reflect=i >= 2, angle=(i % 4) * 90) for i in range(4))
        blob = g.library(leaf + g.structure("TOP", placed + g.sref("LEAF", 100, 0)))
    else:
        blob = g.library(g.structure("TOP", body))
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(blob)
    return str(path)


def observe(call):
    """What a selection answered: kind, rows in their order, reference rows and properties; or the error."""
    try:
        out = call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)
    if out.lay_type.removesuffix("_ref") == "edge":
        ea = out.edge_array
        rows = tuple(tuple(np.asarray(getattr(ea, n)).tolist()) for n in ("x1", "y1", "x2", "y2"))
    else:
        from davinci._cppcmds import _flat_rows

        rows = tuple(tuple(np.asarray(c).tolist()) for c in _flat_rows(out)[:3])
    refs = tuple(np.asarray(out.index_ref).tolist()) if out.is_ref else None
    props = None if out._props is None else {k: list(v) for k, v in sorted(out.props.items())}
    return out.lay_type, out.size, rows, refs, props


def operands(tmp_path, deep, raw=False, props=False):
    layout = davinci.Layout(_write(tmp_path, deep))
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    if raw:
        a = a.join(a).raw()
    if props:
        a._props = Props(a.size)
        a._props.put("id", np.arange(a.size, dtype=np.float64))
        a._props.put("tag", np.array([f"r{i}" for i in range(a.size)], dtype=object))
    return a, b


def compare(receiver, other, name, window):
    from davinci.cpproute import CppLayer

    want = observe(lambda: base_relation(CppLayer.adopt(receiver), other, name, window))
    got = observe(lambda: CppLayer.adopt(receiver)._p2_relation(other, name, window))
    assert got == want


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("variant", ["merged", "raw", "props", "raw+props"])
@pytest.mark.parametrize("name", POLYGON_RELATIONS)
def test_polygon_relations_match_the_reference(tmp_path, deep, variant, name):
    a, b = operands(tmp_path, deep, raw="raw" in variant, props="props" in variant)
    for window in WINDOWS:  # loop-ok: count windows
        compare(a, b, name, window)
    compare(b, a, name, ())


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("name", ["interacting", "not_interacting"])
def test_polygons_against_edges_match_the_reference(tmp_path, deep, name):
    a, b = operands(tmp_path, deep, props=True)
    for window in WINDOWS:  # loop-ok: count windows
        compare(a, b.to_edges(), name, window)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("name", EDGE_RELATIONS)
def test_edge_relations_match_the_reference(tmp_path, deep, name):
    a, b = operands(tmp_path, deep)
    edges = a.to_edges()
    for window in WINDOWS:  # loop-ok: count windows
        compare(edges, b.to_edges(), name, window)
        compare(edges, b, name, window)


@pytest.mark.parametrize("name", ["inside", "interacting", "covering"])
def test_refusals_keep_their_class_text_and_order(tmp_path, name):
    a, b = operands(tmp_path, False)
    for other, window in ((None, ()), (3, ()), (b, (-1,)), (b, (1.5,)), (b, ("2",)), (b, (1, 2, 3)),
                          (b, (True,))):  # loop-ok: refused arguments
        compare(a, other, name, window)
    compare(a.to_edges(), b, "overlapping", ())
    compare(a, b.to_edges(), "inside", ())


def test_an_empty_subject_clips_to_nothing_without_reading_the_argument(tmp_path, monkeypatch):
    layout = davinci.Layout(_write(tmp_path, False))
    b, empty = layout.read_layer(2, 0), layout.read_layer(3, 0).to_edges()
    assert empty.size == 0
    before = dict(p2.CUTTING_PROJECTIONS)
    monkeypatch.setattr(p2, "_held_material", lambda argument: pytest.fail("the argument was read"))
    for name in ("inside_part", "outside_part"):  # loop-ok: two clips
        out = getattr(empty, name)(b)
        assert out.lay_type == "edge" and out.size == 0
    assert p2.CUTTING_PROJECTIONS["none"] == before.get("none", 0) + 2


@pytest.mark.parametrize("args,error", [
    ((), (TypeError, "sized takes one distance, two distances, or a distance and a mode, got 0 arguments")),
    ((1, 2, 3), (TypeError, "sized takes one distance, two distances, or a distance and a mode, got 3 arguments")),
    ((True,), (TypeError, "sized needs a distance in microns, got bool")),
    ((None,), (TypeError, "sized needs a distance in microns, got NoneType")),
    ((0.1, None), (TypeError, "sized needs a distance in microns, got NoneType")),
])
def test_sized_refusals_keep_their_class_and_text(tmp_path, args, error):
    a, _ = operands(tmp_path, False)
    with pytest.raises(error[0]) as raised:
        a.sized(*args)
    assert str(raised.value) == error[1]


def test_sized_unknown_mode_is_refused_by_name(tmp_path):
    from davinci._cppops import SIZE_MODES

    a, _ = operands(tmp_path, False)
    with pytest.raises(ValueError) as raised:
        a.sized(0.1, "round")
    assert str(raised.value) == f"sizing mode must be one of {list(SIZE_MODES)}, got 'round'"
