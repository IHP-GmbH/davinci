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
"""Native distance forms compared with the preserved execution bodies.

The bodies' answers on these inputs are frozen in
``data/frozen/test_port_p4_distance.json`` (see ``_frozen``).
"""

import operator

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from davinci import cpproute
from davinci.settings import settings

import _gdsgen as g
import _layoutgen
from test_cpproute_distance import _both_routes, write_scene

FROZEN = Frozen(__file__)


def _matches(request, got, suffix="", route=None):
    """Whether an answer equals the preserved body's frozen answer (one per test, every route)."""
    got, want = FROZEN.expect(request, got, suffix, route=route)
    return got == want


@pytest.fixture(autouse=True)
def route_settings():
    """Restore execution settings after each comparison."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Small flat scene with sloped edges, holes and curved rings."""
    return write_scene(str(tmp_path_factory.mktemp("p4") / "scene.gds"))


@pytest.mark.parametrize("name", ["width", "space", "notch", "isolated", "separation", "overlap", "enclosing", "enclosed"])
@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge", "eq", "ne"])
def test_expressions_native(request, scene, name, op):
    """Every comparison has exactly the oracle's directed markers."""
    def call(a, b, ring):
        node = davinci.drcexpr.CheckExpr(name, b if name in ("separation", "overlap", "enclosing", "enclosed") else None)
        return a.drc(getattr(operator, op)(node, 0.5))

    oracle, result, calls, fallen = _both_routes(scene, call, request)
    assert result == oracle
    assert calls > 0 and fallen == 0


@pytest.mark.parametrize("name", ["width", "space", "notch", "isolated", "separation", "overlap", "enclosing", "enclosed"])
@pytest.mark.parametrize("metric", ["euclidian", "square", "projection"])
def test_negative_native(request, scene, name, metric):
    """Unfiltered negative output is compiled for every distance family."""
    def call(a, b, ring):
        args = (b, 0.5) if name in ("separation", "overlap", "enclosing", "enclosed") else (0.5,)
        return getattr(a, name)(*args, negative=True, metric=metric)

    oracle, result, calls, fallen = _both_routes(scene, call, request)
    assert result == oracle
    assert calls > 0 and fallen == 0


@pytest.mark.parametrize("option", ["<", "<=", ">", ">=", "==", "!="])
def test_filtering_keyword_native(request, scene, option):
    """Option markers may precede the value as well as follow it."""
    def call(a, b, ring):
        return a.width(davinci.projection, 0.5, filtering_option=option)

    oracle, result, calls, fallen = _both_routes(scene, call, request)
    assert result == oracle
    assert calls > 0 and fallen == 0


def test_edge_space_native(request, scene):
    """Edge space uses the same native collection scanner as edge width."""
    oracle, result, calls, fallen = _both_routes(scene, lambda a, b, r: a.to_edges().space(0.5), request)
    assert result == oracle
    assert calls > 0 and fallen == 0


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("bounds", [(0,), (2,), (3,), (4,), (5,), (1, 4), (None, 5), (5, None),
                                    (None, None), (float("-inf"), float("inf"))])
def test_pair_filter_native(request, scene, negate, bounds):
    """Distance filters preserve every pair coordinate and symmetry flag."""
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer

    host = davinci.Layout(scene).read_layer(1, 0)
    values = np.array([[0, 0, 10, 0, 0, 3, 10, 3], [0, 0, 10, 10, 0, 10, 10, 0],
                       [0, 0, 10, 0, 13, 4, 23, 4], [0, 0, 10, 0, 5, 7, 5, 7],
                       [0, 0, 10, 0, 12, 2, 22, 2], [-2, 3, -1, 3, 0, 0, 3, 4],
                       [33, 0, 32, 0, 33, 4, 36, 0], [0, 0, 10, 0, 10, 0, 20, 0],
                       [5, 5, 5, 5, 9, 5, 9, 5]], dtype=np.int32).T
    layer = Layer.from_edge_pairs(host, EdgePairArray(*values, symmetric=np.array([True, False, True, False, True, False, True, False, True])))
    method = "without_distance" if negate else "with_distance"
    args = tuple(None if v is None else v / 1000 for v in bounds)
    before = cpproute.route_counts()["cpp"].get(method, 0)
    result = getattr(layer, method)(*args).edge_pair_array
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2", "symmetric")
    # every column in row order, against the body's frozen answer
    assert _matches(request, [np.asarray(getattr(result, name)).tolist() for name in names])
    assert cpproute.route_counts()["cpp"][method] == before + 1


@pytest.mark.parametrize("op", ["eq", "ne", "gt"])
def test_hierarchical_expression(request, tmp_path, op):
    """Nested arrays and all orthogonal placements agree with a flat oracle."""
    box = [(0, 0), (0, 400), (2000, 400), (2000, 0)]
    leaf = g.structure("LEAF", g.boundary(1, 0, box))
    mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, 2400, 900))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    placements = b"".join(g.sref("NEST", i * 12000, 0, reflect=mirror, angle=angle)
                          for i, (angle, mirror) in enumerate((a, m) for a in (0, 90, 180, 270) for m in (False, True)))
    path = str(tmp_path / "hier.gds")
    _layoutgen.write(path, g.library(leaf + mid + nest + g.structure("TOP", placements)))

    def call(a, b, r):
        return a.drc(getattr(operator, op)(davinci.width, 0.4))
    oracle, result, calls, fallen = _both_routes(path, call, request)
    assert result == oracle
    assert calls > 0 and fallen == 0


@pytest.fixture(scope="module", params=("flat", "hier"))
def net_scene(request, tmp_path_factory):
    """Small connected scene in flat and hierarchical forms."""
    from test_cpproute_netdist import scene_gds

    folder = tmp_path_factory.mktemp("p4nets")
    path, flat = str(folder / "scene.gds"), str(folder / "flat.gds")
    _layoutgen.write(path, scene_gds(request.param))
    _layoutgen.write(flat, scene_gds("flat"))
    return path, flat


@pytest.mark.parametrize("name", ["space", "isolated", "separation", "overlap", "enclosing", "enclosed"])
@pytest.mark.parametrize("constraint", ["props_eq", "props_ne"])
@pytest.mark.parametrize("comparison", [None, "eq"])
def test_net_constraints_native(request, net_scene, name, constraint, comparison):
    """All supported facing relations consume native polygon net columns."""
    from test_cpproute_netdist import _nets
    from test_cpproute_distance import _rows

    found = _nets(net_scene[0])

    def call(receivers):
        layer = receivers["a"]
        other = receivers["b"] if name in ("separation", "overlap", "enclosing", "enclosed") else None
        if comparison:
            node = davinci.drcexpr.CheckExpr(name, other, (getattr(davinci, constraint),))
            return layer.drc(node == 0.5)
        args = (0.5,) if other is None else (other, 0.5)
        return getattr(layer, name)(*args, prop_constraint=getattr(davinci, constraint))

    # the frozen answer is the deep body's, or (equality with properties,
    # which the deep body refused) the body's on the identical flat twin
    before = cpproute.route_counts()
    result = _rows(call(found))
    after = cpproute.route_counts()
    assert _matches(request, result)
    assert sum(after["fallback"].values()) == sum(before["fallback"].values())
    assert sum(after["cpp"].values()) > sum(before["cpp"].values())


def test_plain_property_carrier_native(request, scene):
    """Distance geometry discards input properties without changing the receiver."""
    from test_cpproute_distance import _reads, _rows

    layer = _reads(scene)[0]
    layer.evaluate("put('tag', 7)")
    before = cpproute.route_counts()
    result = layer.width(0.5)
    assert _matches(request, _rows(result))
    assert layer.props["tag"] == [7.0] * layer.size
    assert result.props == {}
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("name", ["separation", "overlap", "enclosing", "enclosed"])
def test_inequality_with_empty_partner(request, scene, name):
    """An inequality retains lonely subject edges when its partner is empty."""
    from test_cpproute_distance import _reads, _rows

    layer = _reads(scene)[0]
    empty = layer._layout.read_layer(99, 0)
    node = davinci.drcexpr.CheckExpr(name, empty)
    before = cpproute.route_counts()
    result = _rows(layer.drc(node != 0.5))
    # the frozen answer is the body's own to_edges of the subject
    assert _matches(request, result)
    assert result
    assert cpproute.route_counts()["fallback"] == before["fallback"]


def test_flat_derived_net_carrier_is_native(request, net_scene):
    """Merged flat carriers retain native property-constrained checks."""
    from test_cpproute_netdist import _nets
    from test_cpproute_distance import _rows

    found = _nets(net_scene[1])
    layer = found["a"].merged()
    before = cpproute.route_counts()
    assert _matches(request, _rows(layer.space(0.5, davinci.props_eq)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]


def test_native_windows_preserve_large_integer_coordinates():
    """Window growth keeps grid units above the floating-point integer range."""
    from davinci import _kernel

    base = (1 << 54) + 1
    x = np.array([base, base, base + 100, base + 100], dtype=np.int64)
    y = np.array([base, base + 200, base + 200, base], dtype=np.int64)
    region = _kernel.Region.from_rings(1, x, y, np.array([4], dtype=np.int64))
    assert _kernel.port_p4_grown_boxes(region, 7).bbox() == (base - 7, base - 7, base + 107, base + 207)


@pytest.mark.parametrize("negate", [False, True])
def test_pair_filter_keeps_metadata(request, scene, negate):
    """Native row selection keeps exact net ids and numeric/string properties."""
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer
    from davinci.props import Props

    host = davinci.Layout(scene).read_layer(1, 0)
    rows = np.array([[0, 0, 10, 0, 0, 3, 10, 3], [0, 0, 10, 0, 0, 5, 10, 5]], dtype=np.int32).T
    layer = Layer.from_edge_pairs(host, EdgePairArray(*rows))
    layer._net = np.array([(1 << 60) + 1, (1 << 60) + 2], dtype=np.int64)
    layer._net_frame = np.array([19], dtype=np.int64)
    layer._props = Props(2)
    layer._props.put("number", np.array([7.0, 9.0]))
    layer._props.put("string", np.array([None, "label"], dtype=object))
    method = "without_distance" if negate else "with_distance"
    result = getattr(layer, method)(0.003)
    # the body's net ids (exact past 2**53) and properties, frozen
    assert _matches(request, [int(v) for v in np.asarray(result.net_ids)], "net_ids")
    assert result._net_frame is layer._net_frame
    assert _matches(request, result.props, "props")
    assert result.props["number"] == ([9.0] if negate else [7.0])
    assert result.props["string"] == (["label"] if negate else [None])


def test_net_constraint_ignores_unrelated_properties(request, net_scene):
    """A named property leaves the net constraint's geometry unchanged."""
    from test_cpproute_netdist import _nets
    from test_cpproute_distance import _rows

    layer = _nets(net_scene[0])["a"]
    layer.evaluate("put('tag', 1)")
    before = cpproute.route_counts()
    assert _matches(request, _rows(layer.space(0.5, davinci.props_eq)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("name,args", [
    ("drc", ("invalid",)), ("drc", (davinci.width,)), ("drc", (davinci.length,)),
    ("enclosing", (davinci.foreign, 0.1)), ("overlap", (davinci.foreign, 0.1))])
@pytest.mark.parametrize("route", ["cpp"])
def test_interface_refusals_match_preserved_body(request, scene, route, name, args):
    """New command routes preserve malformed-call messages exactly."""
    from test_cpproute_distance import _reads

    with pytest.raises(TypeError) as error:
        getattr(_reads(scene)[0], name)(*args)
    # the frozen message is the preserved body's own
    assert _matches(request, str(error.value), route=route)


def test_sloped_crossing_rounds_like_preserved_body(scene):
    """The native crossing ends at the oracle's exact rounded grid point."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    from test_cpproute_distance import _reads, _rows

    host = _reads(scene)[0]

    def edges(row):
        columns = [np.array([v], dtype=np.int32) for v in row]
        return Layer.from_edge_array(host, EdgeArray(np.zeros(1, dtype=np.int64), *columns))

    mine, theirs = edges((13600, 3000, 14200, 0)), edges((13700, 0, 14400, 2800))
    before = cpproute.route_counts()
    # the preserved body's answer, as it was asserted literally
    expected = [[13703, 2486, 13978, 1111, "/", 13978, 1111, 14318, 2471]]
    assert _rows(mine.separation(theirs, 0.6)) == expected
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.fixture(scope="module", params=("flat", "hier"))
def edge_expression_scene(request, scene, tmp_path_factory):
    """Flat slopes and three nested levels with arrays, rotations and mirrors."""
    if request.param == "flat":
        return scene
    a = [(0, 0), (0, 400), (2000, 400), (2000, 0)]
    b = [(x, y + 900) for x, y in a]
    leaf = g.structure("LEAF", g.boundary(1, 0, a) + g.boundary(2, 0, b))
    mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, 2400, 1800))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    placements = b"".join(g.sref("NEST", i * 12000, 0, reflect=mirror, angle=angle)
                          for i, (angle, mirror) in enumerate((a, m) for a in (0, 90, 180, 270) for m in (False, True)))
    path = str(tmp_path_factory.mktemp("edge-bounds") / "hier.gds")
    return _layoutgen.write(path, g.library(leaf + mid + nest + g.structure("TOP", placements)))


def _placed(edges):
    """An edge layer's placed (top-frame) edges: a deep edge owner's projection, else the layer."""
    from davinci._core import _deep_edge_report_source as deep_edge_report_source

    placed = deep_edge_report_source(edges, None)
    return edges if placed is None else placed


@pytest.mark.parametrize("name", ("width", "space", "separation", "overlap", "enclosing", "enclosed"))
@pytest.mark.parametrize("comparison", ("==", "!="))
@pytest.mark.parametrize("metric", ("euclidian", "projection", "square"))
def test_edge_two_bound_filters_native(request, edge_expression_scene, name, comparison, metric):
    """Edge comparison keywords use compiled scanner intervals, including fractions."""
    from fractions import Fraction
    from davinci.layer import Layer
    from test_cpproute_distance import _reads, _rows

    a, b, _ring = _reads(edge_expression_scene)
    mine, other = a.to_edges(), b.to_edges()
    # Edge pairs are asymmetric: space equality reads the first scanner edge,
    # so the oracle must receive the SAME ordered collection. The two edge
    # generators enumerate polygon contours differently. Deep edge equality
    # is refused by the old body; its projected flat columns are the oracle.
    # Under these mirrored copies to_edges keeps each stored edge in its cell's
    # frame (a deep edge owner); the oracle reads the placed edges.
    ref = Layer.from_edge_array(mine, _placed(mine).edge_array)
    partner = Layer.from_edge_array(other, _placed(other).edge_array)

    def call(layer, other):
        value = Fraction(2, 5) if name == "width" else Fraction(1, 2)
        args = (other, value) if name not in ("width", "space") else (value,)
        return getattr(layer, name)(*args, metric=metric, filtering_option=comparison)

    # the frozen answer is the body's on the same ordered flat columns; the
    # native answer on those columns must equal it too
    twin = _rows(call(ref, partner))
    assert _matches(request, twin)
    before = cpproute.route_counts()
    assert _rows(call(mine, other)) == twin
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
    assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("name", ("width", "space", "separation", "overlap", "enclosing", "enclosed"))
@pytest.mark.parametrize("comparison", ("==", "!="))
@pytest.mark.parametrize("metric", ("euclidian", "projection", "square"))
def test_edge_two_bound_filters_do_not_depend_on_edge_order(edge_expression_scene, name, comparison, metric):
    """The same edges in any order give the same answer, as a multiset.

    No oracle exists (the reference refuses an edge receiver in a drc
    expression), so the answer is defined order-invariantly: a one-layer
    check (width, space) relates two edges of one set, its pairs are
    symmetric and the marker reader takes BOTH edges -- the polygon form's
    rule and the reference's reader of a symmetric pair. Reading only the
    first edge made space's answer depend on which edge the scanner met first.
    """
    from collections import Counter
    from fractions import Fraction

    import numpy as np
    from davinci.arrays.edge import EdgeArray
    from davinci.layer import Layer
    from test_cpproute_distance import _reads, _rows

    a, b, _ring = _reads(edge_expression_scene)
    mine, other = a.to_edges(), b.to_edges()
    columns = [np.asarray(getattr(mine.edge_array, n)) for n in ("poly_id", "x1", "y1", "x2", "y2")]
    n = columns[0].shape[0]
    value = Fraction(2, 5) if name == "width" else Fraction(1, 2)
    answers = []
    for order in (np.arange(n), np.arange(n)[::-1], np.random.default_rng(7).permutation(n)):  # loop-ok: three orders
        layer = Layer.from_edge_array(mine, EdgeArray(*(c[order].copy() for c in columns)))
        args = (value,) if name in ("width", "space") else (other, value)
        answers.append(Counter(map(tuple, _rows(getattr(layer, name)(*args, metric=metric,
                                                                     filtering_option=comparison)))))
    assert answers[0] == answers[1] == answers[2]


@pytest.mark.parametrize("name", ("width", "notch"))
def test_pinched_polygon_keeps_repeated_point_markers(request, net_scene, name):
    """Distinct scanner-edge pairs at one pinch remain separate raw markers."""
    def call(a, b, ring):
        return getattr(a, name)(0.5, angle_limit=135, transparent=True, zero_distance="always")

    oracle, result, calls, fallen = _both_routes(net_scene[1], call, request)
    assert result == oracle
    from test_cpproute_distance import _reads, _rows
    rows = _rows(call(*_reads(net_scene[1])))
    assert any(rows.count(row) > 1 for row in rows)
    assert calls > 0 and fallen == 0
