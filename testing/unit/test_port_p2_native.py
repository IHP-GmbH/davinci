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
"""Native collection commands agree with the preserved small-layout oracle.

The oracle's answers -- the 1.2.0 bodies' on these same inputs -- are
frozen in ``data/frozen/test_port_p2_native.json`` (see ``_frozen``).
"""

import numpy as np
import pytest

import _gdsgen as g
import davinci
from _frozen import Frozen
from davinci.settings import settings
from davinci._cppcmds import CppCommandsMixin
from davinci.props import Props

pytestmark = pytest.mark.host
FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the frozen oracle answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


def _rect(x0, y0, x1, y1):
    """Four clockwise corners in database units."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _write(tmp_path, deep):
    """Build a tiny layout without invoking an external layout engine."""
    body = (g.boundary(1, 0, _rect(0, 0, 1000, 800))
            + g.boundary(1, 0, _rect(700, 0, 1700, 800))
            + g.boundary(1, 0, _rect(2500, 0, 3000, 500))
            + g.boundary(2, 0, _rect(200, -100, 1200, 1000))
            + g.boundary(2, 0, _rect(4000, 0, 5000, 1000)))
    if deep:
        leaf = g.structure("LEAF", body)
        mid = g.structure("MID", g.sref("LEAF", 0, 0))
        upper = g.structure("UPPER", g.sref("MID", 0, 0))
        placed = b"".join(g.sref("UPPER", i * 10000, 0,
                                 reflect=i >= 4, angle=(i % 4) * 90)
                          for i in range(8))
        placed += g.aref("UPPER", 0, 20000, 2, 2, 10000, 5000,
                         reflect=True, angle=90)
        placed += g.sref("UPPER", 100, 0)
        blob = g.library(leaf + mid + upper + g.structure("TOP", placed))
    else:
        blob = g.library(g.structure("TOP", body))
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(blob)
    return str(path)


def _signature(layer):
    """Canonical rings and edge rows for exact comparisons."""
    if isinstance(layer, tuple):
        return tuple(_signature(item) for item in layer)
    if layer.lay_type.removesuffix("_ref") == "edge":
        ea = layer.edge_array
        return sorted(zip(*(np.asarray(getattr(ea, n)).tolist()
                            for n in ("x1", "y1", "x2", "y2"))))
    from davinci._cppcmds import _flat_rows

    x, y, sizes, _, _ = _flat_rows(layer)
    x, y, sizes = np.asarray(x), np.asarray(y), np.asarray(sizes)
    rings, offset = [], 0
    for size in sizes:
        points = list(zip(x[offset:offset + size].tolist(),
                          y[offset:offset + size].tolist()))
        offset += size
        points = _contour(points)
        if points:
            turns = [points, list(reversed(points))]
            rings.append(min(tuple(p[i:] + p[:i])
                             for p in turns for i in range(len(p))))
    return sorted(rings)


def _contour(points):
    """Canonical contour vertices, retaining reverse cut-line turns."""
    changed = True
    while changed and len(points) > 2:
        changed = False
        keep = []
        for i, b in enumerate(points):
            a, c = points[i-1], points[(i+1) % len(points)]
            ux, uy = b[0]-a[0], b[1]-a[1]
            vx, vy = c[0]-b[0], c[1]-b[1]
            if ux*vy == uy*vx and ux*vx+uy*vy >= 0:
                changed = True
            else:
                keep.append(b)
        points = keep
    return points


def _refuse(*args, **kwargs):
    """Fail if an operation reaches the preserved body."""
    raise AssertionError("preserved body executed")


@pytest.fixture(autouse=True)
def _restore_settings():
    """Restore the device and hierarchy settings after every case."""
    before = settings.device, settings.mode
    settings.device = "cpu"
    yield
    settings.device, settings.mode = before


def _operation(a, b, command):
    """Invoke one public argument form."""
    if command == "merged2":
        return a.merged(2)
    if command == "raw_sized":
        return a.raw().sized(0.05, "octagon_limit")
    if command == "edge_join":
        return a.to_edges().join(b.to_edges())
    if command == "edge_andnot":
        return a.to_edges().andnot(b)
    if command == "raw_boolean":
        return a.raw() & b.raw()
    if command == "plus":
        return a + b
    if command == "sized":
        return a.sized(-0.04, 0.02)
    if command == "merged":
        return a.merged(overlap_count=1)
    return getattr(a, command)(b)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", [
    "join", "plus", "edge_join", "merged", "merged2", "sized",
    "raw_sized", "raw_boolean", "andnot", "edge_andnot", "in_", "not_in",
    "in_and_out", "split_inside", "split_outside", "split_overlapping",
    "split_covering", "split_interacting", "pull_inside",
    "pull_interacting", "pull_overlapping",
])
def test_native_matches_preserved_body(request, tmp_path, monkeypatch, deep, command):
    path = _write(tmp_path, deep)
    settings.mode = "deep"
    native = davinci.Layout(path)
    a, b = native.read_layer(1, 0), native.read_layer(2, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(_operation(a, b, command)))


def test_native_properties_merge_and_remap(tmp_path, monkeypatch):
    layout = davinci.Layout(_write(tmp_path, False))
    layer = layout.read_layer(1, 0)
    layer._props = Props(layer.size)
    layer._props.put("A", np.array([17., 1., 5.]))
    layer._props.put("S", np.array(["hello", "world", None], dtype=object))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    merged = layer.merged_props()
    assert merged.size == 2
    assert sorted(merged.props["A"]) == [5., 17.]
    assert "world" in merged.props["S"]
    mapped = merged.map_props({"A": "B", "S": "T"})
    assert set(mapped.props) == {"B", "T"}
    assert set(mapped.select_props("B").props) == {"B"}
    assert mapped.remove_props().props == {}
    assert set(merged.props) == {"A", "S"}


@pytest.mark.parametrize("expression,variables", [
    ("shape.bbox.width >= threshold", {"threshold": 0.9}),
    ("skip(shape.bbox.width < 0.9); shape.area > 0.1", None),
    ("var t=shape.perimeter/2; t>1 && shape.holes==0", None),
    ("value('S') == 'world' || value('A') >= 17", None),
    ("shape.area > 0.5 ? 1 : 0", None),
])
def test_split_if_uses_compiled_predicate(request, tmp_path, monkeypatch, expression, variables):
    path = _write(tmp_path, False)
    native = davinci.Layout(path).read_layer(1, 0)
    native._props = Props(native.size)
    native._props.put("A", np.array([17., 1., 5.]))
    native._props.put("S", np.array(["hello", "world", None], dtype=object))
    from davinci.expressions import Program

    monkeypatch.setattr(Program, "run", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(native.split_if(expression, variables)))


def test_property_columns_are_native():
    props = Props(3)
    props.put("n", np.array([1., np.nan, 4.]))
    props.put("s", np.array(["z", None, "a"], dtype=object))
    selected = props.select([2, 0])
    assert selected.as_dict() == {"n": [4., 1.], "s": ["a", "z"]}
    maximum = props.join_max([0, 0, 0], 1)
    assert maximum.as_dict() == {"n": [4.], "s": ["z"]}
    assert props.concat(props).size == 6


@pytest.mark.parametrize("points", [
    [(0, 0), (0, 900), (600, 1500), (1500, 900), (1500, 0)],
    [(0, 0), (0, 1200), (1371, 997), (1800, 0)],
    [(0, 0), (0, 2000), (2000, 2000), (2000, 0), (0, 0),
     (0, 400), (400, 400), (1600, 400), (1600, 1600),
     (400, 1600), (400, 400), (0, 400)],
])
@pytest.mark.parametrize("command", ["merged", "holes", "sized"])
def test_nonrectangular_native_rows(request, tmp_path, monkeypatch, points, command):
    path = tmp_path / "nonrectangular.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, points))))
    args = (0.01,) if command == "sized" else ()
    native = davinci.Layout(str(path)).read_layer(1, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(getattr(native, command)(*args)))


def test_native_membership_preserves_raw_multiplicity(tmp_path, monkeypatch):
    layout = davinci.Layout(_write(tmp_path, False))
    source = layout.read_layer(1, 0)
    raw = source.join(source).raw()
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    kept, rejected = raw.in_and_out(source.raw())
    assert kept.size == 2 * source.size
    assert rejected.size == 0
    assert sorted(kept.index_ref.tolist()) == list(range(2 * source.size))


def test_native_extreme_coordinates_and_string_offset(tmp_path, monkeypatch):
    path = tmp_path / "extreme.gds"
    origin = (1 << 31) - 2000
    path.write_bytes(g.library(g.structure("TOP", g.boundary(
        1, 0, _rect(origin, origin, origin + 1000, origin + 800)))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    got = layer.sized("0.005")
    x, y, _, _ = got.row_vertices()
    assert int(np.asarray(x).min()) == origin - 5
    assert int(np.asarray(y).max()) == origin + 805


def test_native_empty_collections(tmp_path, monkeypatch):
    empty = davinci.Layout(_write(tmp_path, False)).read_layer(99, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    for result in (empty.merged(2), empty.sized(-1), empty.holes(),
                   empty.join(empty), *empty.in_and_out(empty),
                   *empty.split_if("shape.area > 1")):
        assert result.size == 0


def test_native_property_deepcopy():
    from copy import deepcopy

    props = Props(2)
    props.put("n", 4.)
    props.put("s", "sample")
    assert deepcopy(deepcopy(props)).as_dict() == props.as_dict()


def _deep_edges(source):
    """Two stored directed edges in the leaf's frame."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    variant = int(np.asarray(source.polygon_array.cell_trans_id)[0])
    made = Layer("edge", source.layer, source.datatype,
                 edge_array=EdgeArray(np.array([0, 0], dtype=np.int64),
                                      np.array([0, 0], dtype=np.int32),
                                      np.array([0, 800], dtype=np.int32),
                                      np.array([0, 1000], dtype=np.int32),
                                      np.array([800, 800], dtype=np.int32)),
                 layout=source._layout)
    made._deep_rows = True
    made._edge_variants = np.full(2, variant, dtype=np.int64)
    made._edge_owner_id = source.lay_id
    made._register(source._layout.store, is_original=False)
    return made


def _native_projection(layer):
    """A deep edge layer's rows placed by the engine's C++ placement walk, as a flat edge layer.

    The flat image a deep edge command is checked against ("project, then the
    flat operation"). The walk places every point of a bent chain with one
    rounding, as KLayout deep does -- proved against klayout.db in
    test_port_p2_round3.py::test_native_edge_projection_is_the_deep_reference.
    """
    from davinci._port_p2_cmds import _deep_edge_input
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    rows, _ = _deep_edge_input(layer)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1, 4)
    array = EdgeArray(np.zeros(len(rows), dtype=np.int64),
                      *(rows[:, k].astype(np.int32) for k in range(4)))
    flat = Layer("edge", layer.layer, layer.datatype, edge_array=array, layout=layer._layout)
    flat._register(layer._layout.store, is_original=False)
    return flat


def test_deep_edge_join_projects_natively(request, tmp_path, monkeypatch):
    from davinci.cpproute import CppLayer

    layout = davinci.Layout(_write(tmp_path, True))
    source = layout.read_layer(1, 0)
    edges = _deep_edges(source)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = CppLayer.adopt(edges).join(edges)
    assert result.size == 52
    # the frozen answer is the two edges' 26 placed images, each twice
    signature = _signature(result)
    assert signature[0::2] == signature[1::2]
    assert _matches(request, signature)
    assert result.edge_array.poly_id.tolist() == [0] * 52


def test_deep_property_rows_follow_placements(tmp_path, monkeypatch):
    source = davinci.Layout(_write(tmp_path, True)).read_layer(1, 0)
    source._props = Props(source.size)
    source._props.put("n", np.array([17., 1., 5.]))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    joined = source.join(source)
    assert joined.size == 78
    assert sorted(joined.props["n"]) == [1.] * 26 + [5.] * 26 + [17.] * 26
    merged = source.merged_props()
    assert sorted(merged.props["n"]) == [5.] * 12 + [17.] * 12


def test_keyword_booleans_and_clips_are_native(tmp_path, monkeypatch):
    layout = davinci.Layout(_write(tmp_path, False))
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    edges = a.to_edges()
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _signature(a.and_(other=b)) == _signature(a & b)
    assert _signature(a.join(other=b)) == _signature(a + b)
    assert _signature(edges.inside_part(other=b)) == _signature(edges.inside_outside_part(b)[0])


def _edge_input(source, rows):
    """An owning edge collection over test-only coordinate buffers."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    values = np.asarray(rows, dtype=np.int32).reshape(-1, 4)
    made = Layer("edge", source.layer, source.datatype,
                 edge_array=EdgeArray(np.zeros(len(values), dtype=np.int64),
                                      *(values[:, i].copy() for i in range(4))),
                 layout=source._layout)
    made._register(source._layout.store, is_original=False)
    return made


@pytest.mark.parametrize("command", [
    "or_", "and_", "not_", "xor", "in_", "not_in", "in_and_out",
    "andnot", "intersections", "split_inside", "split_outside", "split_interacting",
])
@pytest.mark.parametrize("raw", [False, True])
def test_all_flat_edge_forms_match_body(request, tmp_path, monkeypatch, command, raw):
    path = _write(tmp_path, False)
    first = [[0, 0, 1000, 0], [0, 500, 1000, 500],
             [500, -500, 500, 1000], [123, 123, 123, 123]]
    second = [[0, 0, 400, 0], [500, 0, 500, 1000], [0, 1000, 1000, 0]]
    source = davinci.Layout(path).read_layer(1, 0)
    a, b = _edge_input(source, first), _edge_input(source, second)
    if raw:
        a, b = a.raw(), b.raw()
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    if command == "intersections":
        assert _signature(getattr(a, command)(b)) == _kl_edge_answer(a, b, command)
        return
    assert _matches(request, _signature(getattr(a, command)(b)))


@pytest.mark.parametrize("deep", [False, True])
def test_split_if_local_frames_and_properties(request, tmp_path, monkeypatch, deep):
    path = _write(tmp_path, deep)
    expression = "shape.bbox.width > threshold && value('n') >= 3"
    native = davinci.Layout(path).read_layer(1, 0)
    native._props = Props(native.size)
    native._props.put("n", np.array([17., 1., 5.]))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(native.split_if(expression, {"threshold": 0.8})))
    mapped = native.map_props({"n": "value"})
    assert len(mapped.props["value"]) == (39 if deep else 3)


def test_raw_split_keeps_distinct_property_rows(tmp_path, monkeypatch):
    source = davinci.Layout(_write(tmp_path, False)).read_layer(1, 0)
    raw = source.join(source).raw()
    raw._props = Props(raw.size)
    raw._props.put("id", np.arange(raw.size, dtype=np.float64))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    selected, rejected = raw.split_interacting(source.raw())
    assert selected.props["id"] == list(range(raw.size))
    assert rejected.size == 0
    assert selected.index_ref.tolist() == list(range(raw.size))


@pytest.mark.parametrize("comparison", ["==", "!=", "<", "<=", ">", ">="])
def test_comparison_operators_run_in_native_predicates(request, tmp_path, monkeypatch, comparison):
    path = _write(tmp_path, False)
    expression = "shape.bbox.width " + comparison + " 1.0"
    from davinci.expressions import Program

    monkeypatch.setattr(Program, "run", _refuse)
    actual = davinci.Layout(path).read_layer(1, 0).split_if(expression)
    assert _matches(request, _signature(actual))


@pytest.mark.parametrize("first,second", [
    ([[5, 0, 5, 0]], [[0, 0, 10, 0]]),
    ([[0, 0, 10, 0]], [[5, 0, 5, 0]]),
    ([[0, 0, 3, 3]], [[0, 3, 3, 0]]),
    ([[-3, -3, 0, 0]], [[-3, 0, 0, -3]]),
    ([[0, 0, 100, 0]], [[100, 0, 0, 1]]),
])
def test_intersection_points_and_half_grid_rounding(request, tmp_path, monkeypatch, first, second):
    source = davinci.Layout(_write(tmp_path, False)).read_layer(1, 0)
    a, b = _edge_input(source, first), _edge_input(source, second)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(a.intersections(b)))


def test_split_interacting_merges_normal_edge_receiver(request, tmp_path, monkeypatch):
    source = davinci.Layout(_write(tmp_path, False)).read_layer(1, 0)
    a = _edge_input(source, [[0, 0, 1000, 0], [200, 0, 1200, 0]])
    b = _edge_input(source, [[500, 0, 600, 0]])
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(a.split_interacting(b)))


@pytest.mark.parametrize("counts", [(1,), (2,), (1, 1), (2, 2), (3, 1)])
@pytest.mark.parametrize("raw", [False, True])
def test_polygon_split_count_forms(request, tmp_path, monkeypatch, counts, raw):
    path = _write(tmp_path, False)
    native = davinci.Layout(path).read_layer(1, 0)
    partner = native.raw() if raw else native
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(native.split_interacting(partner, *counts)))


@pytest.mark.parametrize("counts", [(), (1,), (2,), (1, 1), (2, 2)])
def test_edge_split_count_forms_with_points(request, tmp_path, monkeypatch, counts):
    source = davinci.Layout(_write(tmp_path, False)).read_layer(1, 0)
    a = _edge_input(source, [[0, 0, 1000, 0], [200, 0, 1200, 0]])
    b = _edge_input(source, [[500, 0, 500, 0], [600, 0, 600, 0]])
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _matches(request, _signature(a.split_interacting(b, *counts)))


def test_split_if_result_reads_merged_on_next_command(request, tmp_path, monkeypatch):
    path = _write(tmp_path, False)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    actual = davinci.Layout(path).read_layer(1, 0).split_if("1")[0].sized(0.01)
    assert _matches(request, _signature(actual))


def test_counted_merge_preserves_existing_component_attribution(tmp_path, monkeypatch):
    path = tmp_path / "property_groups.gds"
    rings = [_rect(0, 0, 1000, 1000), _rect(0, 0, 300, 1000),
             _rect(700, 0, 1000, 1000)]
    path.write_bytes(g.library(g.structure("TOP", b"".join(g.boundary(1, 0, r) for r in rings))))
    native = davinci.Layout(str(path)).read_layer(1, 0)
    native._props = Props(native.size)
    native._props.put("n", np.array([10., 1., 100.]))
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    # the oracle's answer (it was asserted equal to this literal too)
    expected = {"n": [None, 100.]}
    assert native.merged_props(2).props == expected
    assert native.merge_props(2).props == expected


@pytest.mark.parametrize("command,args", [("map_props", ({"n": "v"},)),
                                          ("select_props", (["n"],)),
                                          ("remove_props", ())])
def test_property_interfaces_preserve_reference_contract(tmp_path, monkeypatch, command, args):
    source = davinci.Layout(_write(tmp_path, False)).read_layer(1, 0).raw()
    source._props = Props(source.size)
    source._props.put("n", 4.)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = getattr(source, command)(*args)
    assert result.is_ref
    assert not result.is_raw()
    assert result.size == source.size
    assert result.x is source.x


@pytest.mark.parametrize("expression", [
    "'0'", "'1'", "'nan'", "'bad'", "!'0'", "'0' && 1",
    "1 ? 0 : 'text'", "0 ? 'text' : 0", "value('S')",
    "skip(value('S')) == value('S')", "value('S') + 1",
    "-value('S')", "value('S') > 0", "'1' + 1",
])
@pytest.mark.parametrize("empty", [False, True])
def test_expression_types_and_empty_columns_match_oracle(request, tmp_path, monkeypatch, expression, empty):
    path = _write(tmp_path, False)
    native = davinci.Layout(path).read_layer(99 if empty else 1, 0)
    native._props = Props(native.size)
    native._props.put("S", np.array([None] * native.size, dtype=object))
    from davinci.expressions import Program

    monkeypatch.setattr(Program, "run", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    # the frozen answer is the oracle's signature, or the name of the
    # error it raised (ValueError: an expression it refused)
    try:
        got = _signature(native.split_if(expression))
    except ValueError as caught:
        got = type(caught).__name__
    assert _matches(request, got)


def test_expression_keyhole_perimeter_cancels_its_cut(request, tmp_path, monkeypatch):
    points = [(0, 0), (0, 2000), (2000, 2000), (2000, 0), (0, 0),
              (0, 400), (400, 400), (1600, 400), (1600, 1600),
              (400, 1600), (400, 400), (0, 400)]
    path = tmp_path / "perimeter.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, points))))
    from davinci.expressions import Program

    monkeypatch.setattr(Program, "run", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    actual = davinci.Layout(str(path)).read_layer(1, 0).split_if("shape.perimeter == 12.8")
    assert _matches(request, _signature(actual))
    assert actual[0].size == 1


@pytest.mark.parametrize("mode", ["diamond_limit", "octagon_limit", "square_limit", "acute_limit", "no_limit"])
@pytest.mark.parametrize("amount", [0.015, -0.015])
def test_sloped_sizing_modes_match_body(request, tmp_path, monkeypatch, mode, amount):
    path = tmp_path / "modes.gds"
    points = [(0, 0), (0, 1200), (1371, 997), (1800, 0)]
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, points))))
    expected = None
    if amount < 0:
        import klayout.db as kdb

        # The preserved sloped shrink has the recorded rounding defect.
        # Keep the established native kernel's exact reference answer.
        modes = ["diamond_limit", "octagon_limit", "square_limit", "acute_limit", "no_limit"]
        want = kdb.Region(kdb.Polygon([kdb.Point(*point) for point in points])).sized(-15, modes.index(mode))
        rings = [[(point.x, point.y) for point in polygon.each_point_hull()] for polygon in want.each()]
        expected = sorted(min(tuple(turn[i:] + turn[:i]) for turn in (ring, list(reversed(ring)))
                              for i in range(len(turn))) for ring in rings)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    got = _signature(davinci.Layout(str(path)).read_layer(1, 0).sized(amount, mode))
    if expected is not None:
        assert got == expected
    else:
        assert _matches(request, got)


def test_native_deep_merge_keeps_its_generated_storage(tmp_path, monkeypatch):
    source = davinci.Layout(_write(tmp_path, True)).read_layer(1, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = source.merged()
    assert result._deep_rows
    assert result.size < source.flatten().size


@pytest.mark.parametrize("name,lay", [("nest", 5), ("hier", 8)])
def test_projected_deep_merge_keeps_run_width_and_exact_bounds(layouts, monkeypatch, name, lay):
    """Bending placements retain native run-width rows and independent coverage."""
    import klayout.db as kdb
    from davinci import cpproute

    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .999999)
    source = davinci.Layout(layouts[name]).read_layer(lay, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    before = cpproute.route_counts()
    result = source.merged()
    assert result._deep_rows
    assert result.coord_dtype == source.coord_dtype == np.dtype("int32")
    assert cpproute.route_counts()["cpp"].get("merged", 0) == before["cpp"].get("merged", 0) + 1
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    oracle = kdb.Layout()
    oracle.read(layouts[name])
    expected = kdb.Region(oracle.top_cell().begin_shapes_rec(oracle.layer(lay, 0))).merged()
    box = expected.bbox()
    assert result.bbox.coords_dbu == (box.left, box.bottom, box.right, box.top)
    actual = kdb.Region([kdb.Polygon([kdb.Point(*point) for point in ring])
                         for ring in _signature(result)])
    assert (actual ^ expected).is_empty()


@pytest.mark.parametrize("deep", [False, True])
def test_native_merge_retains_exact_net_ids(tmp_path, monkeypatch, deep):
    path = _write(tmp_path, deep)
    source = davinci.Layout(path).read_layer(1, 0)
    large = (1 << 53) + 17
    source._net = np.array([large, large, large + 1], dtype=np.int64)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = source.merged()
    assert set(result.net_ids.tolist()) == {large, large + 1}
    assert len(result.net_ids) == result.size


def test_pair_join_keeps_direction_and_symmetry(tmp_path, monkeypatch):
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer

    source = davinci.Layout(_write(tmp_path, True)).read_layer(1, 0)
    columns = [np.array([v], dtype=np.int32) for v in (0, 1, 2, 3, 4, 5, 6, 7)]
    a = Layer("edge_pair", 1, 0, edge_pair_array=EdgePairArray(*columns, symmetric=np.array([True])), layout=source._layout)
    b = Layer("edge_pair", 1, 0, edge_pair_array=EdgePairArray(*columns), layout=source._layout)
    for layer in (a, b):
        layer._register(source._layout.store, is_original=False)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = (a + b).edge_pair_array
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    assert [np.asarray(getattr(result, key)).tolist() for key in names] == [[v, v] for v in range(8)]
    assert result.symmetric.tolist() == [True, False]


def _projected_signature(layer):
    """Compare deep edge results in the coordinates their reports use."""
    from davinci import flatness

    if isinstance(layer, tuple):
        return tuple(_projected_signature(item) for item in layer)
    if flatness._deep_edge_owner(layer):
        return _flat_view(layer)
    return _signature(layer)


def _flat_view(layer):
    """A deep edge layer's rows as the report writes them: top-frame edge rows."""
    from hiercorpus.compare import marker_rows

    # Checked equal to the 1.2.0 bodies' own projection on every deep
    # edge answer of this module when its answers were frozen.
    return sorted(marker_rows(layer, properties=False))


@pytest.mark.parametrize("command", [
    "merged", "in_", "not_in", "in_and_out", "andnot", "intersections",
    "split_inside", "split_outside", "split_interacting",
])
def test_deep_edge_collection_forms_match_body(request, tmp_path, monkeypatch, command):
    path = _write(tmp_path, True)
    native = _deep_edges(davinci.Layout(path).read_layer(1, 0))
    args = () if command == "merged" else (native,)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    if command in ("intersections", "in_", "in_and_out"):
        # KLayout's own answer on the projected edges: raw ones for intersections; in_ / in_and_out
        # under merged semantics, which read both operands merged as the reference's in does -- the
        # two placements 100 dbu apart overlap on one line and answer as one edge.
        flat = _projected_signature(native)
        edges = kdb_edges(flat)
        edges.merged_semantics = command != "intersections"
        if command == "in_and_out":
            want = tuple(_kl_rows(part) for part in edges.in_and_out(edges))
        else:
            want = _kl_rows(getattr(edges, command)(edges))
        assert _projected_signature(getattr(native, command)(native)) == want
        return
    assert _matches(request, _projected_signature(getattr(native, command)(*args)))


def kdb_edges(rows):
    """Raw KLayout edges from ``(x1, y1, x2, y2)`` rows."""
    import klayout.db as db

    edges = db.Edges([db.Edge(*row) for row in rows])
    edges.merged_semantics = False
    return edges


def _kl_rows(edges):
    """KLayout edges as the sorted rows ``_signature`` spells."""
    return sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in edges.each())


def _kl_edge_answer(a, b, command):
    """Independent marker oracle for corrected clipping and intersection forms."""
    import klayout.db as db

    first = db.Edges([db.Edge(*row) for row in (a if isinstance(a, list) else _signature(a))])
    first.merged_semantics = False
    if b.lay_type.startswith("edge"):
        second = db.Edges([db.Edge(*row) for row in _signature(b)])
    else:
        second = db.Region([db.Polygon([db.Point(*p) for p in ring]) for ring in _signature(b)])
    result = getattr(first, command)(second)

    def rows(edges):
        return sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in edges.each())

    return tuple(rows(part) for part in result) if isinstance(result, (tuple, list)) else rows(result)


def _metadata_receiver(tmp_path, kind):
    """Small receivers for property-only commands on every collection kind."""
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer

    path = tmp_path / "metadata.gds"
    body = g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.text(3, 0, 100, 100, "pin")
    path.write_bytes(g.library(g.structure("TOP", body)))
    layout = davinci.Layout(str(path))
    source = layout.read_layer(1, 0)
    if kind == "polygon":
        return source
    if kind == "edge":
        return source.to_edges()
    if kind == "text":
        return layout.read_labels(3, 0)
    columns = [np.array([v], dtype=np.int32) for v in range(8)]
    result = Layer("edge_pair", 1, 0, edge_pair_array=EdgePairArray(*columns), layout=source._layout)
    result._register(source._layout.store, is_original=False)
    return result


@pytest.mark.parametrize("kind", ["polygon", "edge", "edge_pair", "text"])
@pytest.mark.parametrize("command", ["select_props", "map_props", "remove_props"])
def test_native_property_interfaces_on_every_receiver(tmp_path, monkeypatch, kind, command):
    source = _metadata_receiver(tmp_path, kind)
    source._props = Props(source.size)
    source._props.put("n", 4.)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    args = {"select_props": (["n"],), "map_props": ({"n": "m"},), "remove_props": ()}[command]
    result = getattr(source, command)(*args)
    key = "m" if command == "map_props" else "n"
    assert result.props == ({} if command == "remove_props" else {key: [4.] * source.size})
    assert result.lay_type == kind + "_ref"


@pytest.mark.parametrize("value,expression", [
    ([0., 1., 2.], "v > 0"),
    (np.array([0., 1., 2.]), "v + 1 > 1"),
    (np.array(["0", "1", "2"]), "v"),
    (np.array(["0", "1", "2"]), "v + 1 > 1"),
    (np.array(["0", "1", "2"]), "v == '1'"),
    (np.array(["0", "bad", "2"]), "v + 1"),
    (np.array([0., 1., None], dtype=object), "v"),
    (np.array([0., 1., None], dtype=object), "v == 0"),
    (np.array([0., 1., None], dtype=object), "v + 1"),
    (np.array(["a", None, "b"], dtype=object), "v == 'b'"),
    (None, "v"), (None, "v + 1"),
])
@pytest.mark.parametrize("deep", [False, True])
def test_predicate_caller_columns_match_body(request, tmp_path, monkeypatch, value, expression, deep):
    path = _write(tmp_path, deep)
    native = davinci.Layout(path).read_layer(1, 0)
    from davinci.expressions import Program

    monkeypatch.setattr(Program, "run", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    # the frozen answer is the oracle's signature, or its error's name
    try:
        got = _signature(native.split_if(expression, {"v": value}))
    except ValueError as caught:
        got = type(caught).__name__
    assert _matches(request, got)


def test_sizing_small_components_at_both_coordinate_limits(tmp_path, monkeypatch):
    path = tmp_path / "two_limits.gds"
    low, high = -(1 << 31) + 10, (1 << 31) - 1011
    body = g.boundary(1, 0, _rect(low, low, low + 1000, low + 800))
    body += g.boundary(1, 0, _rect(high, high, high + 1000, high + 800))
    path.write_bytes(g.library(g.structure("TOP", body)))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = source.sized(0.005)
    x, y, _, _ = result.row_vertices()
    assert result.size == 2
    assert int(np.asarray(x).min()) == low - 5
    assert int(np.asarray(y).max()) == high + 805


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["pull_inside", "pull_interacting", "pull_overlapping"])
@pytest.mark.parametrize("edge_argument", [False, True])
def test_mixed_kind_pulls_match_body(request, tmp_path, monkeypatch, deep, command, edge_argument):
    path = _write(tmp_path, deep)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    a, b = (a, b.to_edges()) if edge_argument else (a.to_edges(), b)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    # the frozen answer is the oracle's signature, or its error's name
    try:
        got = _projected_signature(getattr(a, command)(b))
    except TypeError as caught:
        got = type(caught).__name__
    assert _matches(request, got)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("command", ["inside_part", "outside_part", "inside_outside_part"])
def test_native_edge_portions_match_flat_body(tmp_path, monkeypatch, deep, raw, command):
    path = _write(tmp_path, deep)
    # KLayout's answer on the inputs projected to the top frame
    layout = davinci.Layout(path)
    source, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    a = _deep_edges(source) if deep else source.to_edges()
    if deep:
        a, b = _flat_view(a), b.flatten()       # rows: raw or not, the same rows
    expected = _kl_edge_answer(a.raw() if raw and not deep else a, b, command)
    layout = davinci.Layout(path)
    source, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    a = _deep_edges(source) if deep else source.to_edges()
    a = a.raw() if raw else a
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    assert _signature(getattr(a, command)(b)) == expected


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["select_props", "map_props", "remove_props", "split_if", "in_", "in_and_out", "split_interacting"])
def test_native_references_retain_exact_net_columns(tmp_path, monkeypatch, deep, command):
    source = davinci.Layout(_write(tmp_path, deep)).read_layer(1, 0)
    large = (1 << 53) + 17
    source._net = np.array([large, large, large + 1], dtype=np.int64)
    args = {"select_props": (), "map_props": ({},), "remove_props": (),
            "split_if": ("1",), "in_": (source,), "in_and_out": (source,),
            "split_interacting": (source,)}[command]
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    result = getattr(source, command)(*args)
    results = result if isinstance(result, tuple) else (result,)
    for part in results:
        assert part.net_ids is not None
        assert len(part.net_ids) == part.size
        assert set(part.net_ids.tolist()) <= {large, large + 1}
    assert set(results[0].net_ids.tolist()) == {large, large + 1}
