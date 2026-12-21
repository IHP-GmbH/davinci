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
"""Net attribution, interval and distance-column contracts on the CPU route."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.settings import settings
import _gdsgen as g


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def same(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def box(x, y, w=10, h=20):
    return [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]


def ring_columns(rings, dtype=np.int32):
    points = np.asarray([point for ring in rings for point in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0].copy(), points[:, 1].copy(), np.array([len(ring) for ring in rings], np.int64)


def plan(match="any", copy=False, different=True):
    return SimpleNamespace(subject_faces="empty", partner_faces="empty", pool="two_layer",
                           d=5, different_polygons=different, metric="projection", angle=90,
                           zero_distance="never", min_projection=1, max_projection=-1,
                           shielded=False, whole_edges=True, rect_modes=0,
                           net_match=match, copy_props=copy)


def neighbours(distance, origin=0):
    """Two clockwise rectangles face across a vertical strip."""
    left = box(origin, 0)
    right = box(origin + 10 + distance, 0)
    regions = [_kernel.Region.from_rings(index + 1, *ring_columns([ring]))
               for index, ring in enumerate((left, right))]
    first = left[2] + left[3]
    second = right[0] + right[1]
    return regions, first, second


@pytest.mark.parametrize("wide,copy,match,label,gap", [
    (False, True, "same", 73, 4), (True, True, "different", 74, 4),
    (False, True, "different", 73, 4), (True, False, "same", 74, 4),
    (True, False, "any", 74, 5),
])
def test_two_layer_pair_columns(wide, copy, match, label, gap):
    regions, first, second = neighbours(gap)
    nets = np.int64(2**60) + np.array([73, label], dtype=np.int64)
    opts = plan(match, copy)
    marker = gap < opts.d and (match == "any" or (nets[0] == nets[1]) == (match == "same"))
    want = np.array([first + second] if marker else [], dtype=np.int64 if wide else np.int32)
    got, labels = _kernel.port_p4_net_pairs(*regions, opts, nets[:1], nets[1:], wide)
    del regions
    same(got, want.reshape(-1, 8).T)
    if copy:
        same(labels, nets[:int(marker)])
    else:
        assert labels is None


def test_copied_symmetric_marker_labels():
    rings = [box(0, 0), box(14, 0)]
    region = _kernel.Region.from_rings(1, *ring_columns(rings), merge=False)
    faces = [rings[0][2] + rings[0][3], rings[1][0] + rings[1][1]]
    labels = np.array([2**60 + 9, 2**60 + 13], np.int64)
    opts = plan("different", copy=True)
    opts.pool = "self"
    output, nets = _kernel.port_p4_net_pairs(region, None, opts, labels, None, False)
    # Either polygon can supply the first edge of a symmetric marker. The
    # additional marker repeats the same directed pair, with the other net.
    first = faces.index(tuple(np.asarray(output)[:4, 0]))
    order = [first, 1 - first]
    pair = np.array(faces[order[0]] + faces[order[1]], np.int32)
    same(output, np.column_stack((pair, pair)))
    same(nets, labels[order])


@pytest.mark.parametrize("region", [True, False])
@pytest.mark.parametrize("gap,low,high", [(4, 4, 5), (4, 5, 7), (5, 4, 5)])
def test_half_open_expression_intervals(region, gap, low, high):
    regions, first, second = neighbours(gap)
    expected = [first] if low <= gap < high else []
    if region:
        got = _kernel.port_p4_expression(*regions, plan(), high, low, False, False)
    else:
        edges = [_kernel.Edges.from_rows(k, np.array([edge], np.int32))
                 for k, edge in enumerate((first, second), 1)]
        got = _kernel.port_p4_edge_expression(*edges, plan(), high, low, False, False)
    same(got, np.asarray(expected, np.int64).reshape(-1, 4))


@pytest.mark.parametrize("gap", [3, 4, 5, 6])
def test_edge_union_keeps_positive_then_negative_intervals(gap):
    _regions, first, second = neighbours(gap)
    edges = [_kernel.Edges.from_rows(i, np.array([row], np.int32))
             for i, row in enumerate((first, second), 1)]
    answer = _kernel.port_p4_edge_expression(*edges, plan(), 5, 4, True, False)
    rows = ([first] if gap < 5 else []) + ([first] if gap >= 4 else [])
    same(answer, np.array(rows, np.int64).reshape(-1, 4))


def net_proofs(labels, frames, multiplicity, top):
    cells = [int(frames[i]) for i in labels if 0 <= i < len(frames)]
    if len(cells) != len(labels):
        return False, False
    return (all(cell == top for cell in cells),
            all(0 <= cell < len(multiplicity) and multiplicity[cell] == 1 for cell in cells))


@pytest.mark.parametrize("labels,frames,multiplicity,top", [
    ([], [], [], -1), ([1], [0, 2], [1, 8, 1], 2),
    ([1, 0, 1], [2, 2], [0, 0, 7], 2), ([1], [0, -1], [1], -1),
    ([1, -1], [0, 2], [1], 0), ([2**31 - 1], [1], [], 1),
])
def test_net_proof_domains(labels, frames, multiplicity, top):
    labels = np.asarray(labels, np.int32)[::-1]
    frames = np.asarray(frames, dtype=">i8")
    a, b = net_proofs(labels, frames, multiplicity, top)
    assert _kernel.port_p4_top_nets(labels, frames, top) is a
    assert _kernel.port_p4_singleton_nets(labels, frames, multiplicity) is b


def occupancy(ring, columns, rows):
    """Even-odd scan of grid-cell centres, including stitched hole cuts."""
    xs, ys = np.meshgrid(columns + 0.5, rows + 0.5)
    inside = np.zeros(xs.shape, bool)
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        if y0 != y1:
            inside ^= ((y0 > ys) != (y1 > ys)) & (xs < x0 + (ys - y0) * (x1 - x0) / (y1 - y0))
    return inside


@pytest.mark.parametrize("offset", [0, 2**31 - 25])
def test_net_merge_duplicate_rings_and_hole(offset):
    rects = [(0, 0, 10, 2), (0, 8, 10, 2), (0, 2, 2, 6), (8, 2, 2, 6),
             (1, 1, 5, 5), (1, 1, 5, 5)]
    rings = [box(x + offset, y, w, h) for x, y, w, h in rects]
    labels = np.array([2**40] * 4 + [3, 3], np.int64)
    region, actual_labels = _kernel.port_p4_merge_net_rings(3, *ring_columns(rings), labels)
    same(actual_labels, np.unique(labels))
    x, y, sizes = region.rings()
    xs, ys = offset + np.arange(-1, 12), np.arange(-1, 12)
    assert len(sizes) == len(actual_labels)
    starts = np.r_[0, np.cumsum(sizes)]
    for label, begin, end in zip(actual_labels, starts, starts[1:]):
        got = occupancy(list(zip(x[begin:end].tolist(), y[begin:end].tolist())), xs, ys)
        expected = np.logical_or.reduce([occupancy(r, xs, ys) for r, n in zip(rings, labels) if n == label])
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("x,y,sizes,nets,reason", [
    ([0], [], [-1], [], "unequal columns"), ([0], [0], [-1], [1], "invalid ring sizes"),
    ([0], [0], [2], [1], "invalid ring sizes"), ([0], [0], [], [], "unused vertices"),
])
def test_net_merge_error_order(x, y, sizes, nets, reason):
    with pytest.raises(ValueError) as caught:
        _kernel.port_p4_merge_net_rings(1, x, y, sizes, nets)
    assert type(caught.value) is ValueError
    assert str(caught.value) == "net merge: " + reason


def test_empty_net_merge():
    region, labels = _kernel.port_p4_merge_net_rings(1, [], [], [], [])
    same(labels, np.empty(0, np.int64))
    assert region.count() == 0


def public_layer(tmp_path):
    path = tmp_path / "net-ring-columns.gds"
    cells = [g.structure("LEAF", g.boundary(1, 0, box(0, 2)) + g.boundary(1, 0, box(19, 3))),
             g.structure("TOP", g.sref("LEAF", 100, 7))]
    path.write_bytes(g.library(b"".join(cells)))
    return davinci.Layout(str(path)).read_layer(1, 0)


def translated_clockwise(x, y, sizes, dx, dy):
    order = []
    offset = 0
    for size in sizes:
        row = np.arange(offset, offset + size, dtype=np.int64)
        xrow, yrow = x[row].astype(np.int64), y[row].astype(np.int64)
        twice_area = np.sum(xrow * np.roll(yrow, -1) - yrow * np.roll(xrow, -1))
        order.extend(row[::-1] if twice_area > 0 else row)
        offset += size
    index = np.asarray(order, np.int64)
    return x[index] + dx, y[index] + dy


@pytest.mark.parametrize("take", [None, [], [1], [0, 1]])
def test_net_columns_and_top_projection(tmp_path, take):
    from davinci.placement import host_plan

    owner = public_layer(tmp_path)
    layer = owner if take is None else owner.select(take)
    ids = np.arange(owner.size) if take is None else np.asarray(take, np.int64)
    x, y, count, starts = owner.row_vertices()
    vertices = np.array([i for r in ids for i in range(starts[r], starts[r + 1])], dtype=np.int64)
    expected = (x[vertices], y[vertices], count[ids], np.asarray(owner.polygon_array.cell_trans_id)[ids])
    got = _kernel.port_p4_net_columns(layer)
    for actual, want in zip(got, expected):
        same(actual, want)
    tree = host_plan(owner._layout)["_tree"]
    nets = np.arange(len(ids), dtype=np.uint32) + 12
    projected = _kernel.port_p4_project_net_rings(tree, got, nets, 100000)
    ex, ey = translated_clockwise(*expected[:3], 100, 7)
    for actual, want in zip(projected, (ex, ey, expected[2], nets)):
        same(actual, want)


def test_net_column_and_projection_error_precedence():
    source = SimpleNamespace(cell_trans_id=np.array([0], np.uint32))
    base = SimpleNamespace(polygon_array=source)
    layer = SimpleNamespace(_refbase=lambda: base, _index_ref=np.array([1]),
                            _host_row_vertices=lambda: ([], [], [1, 2], []))
    with pytest.raises(IndexError) as caught:
        _kernel.port_p4_net_columns(layer)
    assert str(caught.value) == "selection row is out of range"
    layer._index_ref[:] = 0
    with pytest.raises(ValueError) as caught:
        _kernel.port_p4_net_columns(layer)
    assert str(caught.value) == "net projection: owners must align with stored rows"
    for sizes in ([-1], [2**63 - 1, 1]):
        with pytest.raises(ValueError) as caught:
            _kernel.port_p4_project_net_rings(None, ([], [], sizes, []), None, 100)
        assert str(caught.value) == "net projection: invalid ring sizes"


def horizontal(gaps, dtype):
    gaps = np.asarray(gaps, dtype=dtype)
    rows = np.zeros((len(gaps), 8), dtype)
    rows[:, 2] = rows[:, 4] = 16
    rows[:, 5] = rows[:, 7] = gaps
    return rows


@pytest.mark.parametrize("width,gaps", [(np.int32, []), (np.int64, [3]), (np.int32, [4, 2, 4, 3, 7])])
@pytest.mark.parametrize("negate", [False, True])
def test_stable_pair_selection_and_metadata(width, gaps, negate):
    rows = horizontal(gaps, width)
    flags = np.arange(len(rows)) % 2 != 0
    owner = _kernel.PairRows.from_array(EdgePairArray(*rows.T, symmetric=flags))
    nets = np.arange(len(rows), dtype=np.int64) + 2**60
    properties = {"score": np.arange(len(rows), dtype=np.float32),
                  "net": np.resize(np.array([None, "café"], dtype=object), len(rows))}
    mask = ((rows[:, 5] >= 3) & (rows[:, 5] < 5)) != negate
    got, sym, ids, props = _kernel.port_p4_distance_filter(owner, 3, 5, negate, nets, properties)
    del owner
    same(got, rows[mask].T)
    same(sym, flags[mask])
    same(ids, nets[mask])
    assert tuple(props) == tuple(properties)
    for name, values in properties.items():
        same(props[name], values[mask])


def test_distance_command_keeps_row_attribution(tmp_path):
    from davinci.layer import Layer
    from davinci.props import Props

    rows = horizontal([4, 3, 7, 4], np.int32)
    flags = np.array([True, False, True, False])
    layer = Layer.from_edge_pairs(public_layer(tmp_path), EdgePairArray(*rows.T, symmetric=flags))
    layer._net = 2**60 + np.arange(4, dtype=np.int64)
    layer._props = Props(4)
    layer._props.put("word", np.array(["x", "y", None, "z"], dtype=object))
    result = layer.with_distance(0.003, 0.005)
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    selected = (3 <= rows[:, 5]) & (rows[:, 5] < 5)
    array = result.edge_pair_array
    for name, column in zip(names, rows.T):
        same(getattr(array, name), column[selected])
    same(array.symmetric, flags[selected])
    same(result.net_ids, layer._net[selected])
    assert result.props["word"] == ["x", "y", "z"]


def test_filter_refusal_order():
    rows = horizontal([1, 2], np.int64)
    owner = EdgePairArray(*rows.T)
    owner.b_x2[0] = np.iinfo(np.int32).max
    with pytest.raises(OverflowError) as caught:
        _kernel.port_p4_distance_filter(owner, 0, -1, False, [], {"broken": []})
    assert str(caught.value) == "edge-pair distance coordinates exceed the proven bound"
    owner.b_x2[0] = 0
    with pytest.raises(IndexError) as caught:
        _kernel.port_p4_distance_filter(owner, 0, -1, False, [], {"broken": np.array([None], object)})
    assert str(caught.value) == "selection row is out of range"


class BadColumn:
    def __init__(self, name):
        self.name = name

    def __array__(self, dtype=None, copy=None):
        raise ArithmeticError(self.name)


@pytest.mark.parametrize("method", ["top", "singleton", "pairs", "expression", "edge_expression"])
def test_binding_admission_order(method):
    mine, theirs = BadColumn("first column"), BadColumn("second column")
    regions, first, second = neighbours(2)
    opts = plan()
    calls = {"top": partial(_kernel.port_p4_top_nets, mine, theirs, 0),
             "singleton": partial(_kernel.port_p4_singleton_nets, mine, theirs, theirs),
             "pairs": partial(_kernel.port_p4_net_pairs, *regions, opts, mine, theirs, True),
             "expression": partial(_kernel.port_p4_expression, *regions, opts, 5, 1, False, False, mine, theirs)}
    if method == "edge_expression":
        edges = [_kernel.Edges.from_rows(k, np.array([edge], np.int32))
                 for k, edge in enumerate((first, second), 1)]
        opts.subject_faces, opts.partner_faces = "first face", "second face"
        with pytest.raises(KeyError) as caught:
            _kernel.port_p4_edge_expression(*edges, opts, 5, 1, False, False)
        assert str(caught.value) == "'first face'"
    else:
        with pytest.raises(ArithmeticError) as caught:
            calls[method]()
        assert str(caught.value) == "first column"


def test_public_pair_columns_can_be_replaced_and_mutated(tmp_path):
    from davinci.layer import Layer

    rows = horizontal([2, 4], np.int32)
    layer = Layer.from_edge_pairs(public_layer(tmp_path), EdgePairArray(*rows.T))
    original = layer.with_distance(0.001, 0.005)
    array = original.edge_pair_array
    assert type(array) is EdgePairArray and array._native_pairs is not None
    chained = original.with_distance(0.004)
    assert array._native_pairs is not None and chained.size == 1
    replacement = np.array([5], np.int32)
    chained.edge_pair_array.b_y1 = replacement
    chained.edge_pair_array.b_y2 = replacement
    assert chained.edge_pair_array.b_y1 is replacement
    assert chained.with_distance(0.005).size == 1
    snapshot = _kernel.PairRows.from_array(array)
    assert snapshot is not array
    writable = array.b_y1
    assert writable is array.b_y1
    writable[:] = 4
    array.b_y2 = np.array([4, 4], np.int32)
    array.symmetric[:] = [False, True]
    result = original.with_distance(0.004)
    same(snapshot.b_y1, np.array([2, 4], np.int32))
    same(result.edge_pair_array.b_y2, np.array([4, 4], np.int32))
    same(result.edge_pair_array.symmetric, np.array([False, True]))
    del original, array
    same(writable, np.array([4, 4], np.int32))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_owned_columns_into_scope_and_ring_projection(tmp_path, dtype):
    from davinci.placement import host_plan

    source = public_layer(tmp_path)
    p = host_plan(source._layout)
    variants = np.asarray(source.polygon_array.cell_trans_id)
    assert variants.dtype == np.uint32
    x, y, sizes, starts = source.row_vertices()
    x, y = x.astype(dtype), y.astype(dtype)
    layer = SimpleNamespace(_refbase=lambda: None, _polygon_array=SimpleNamespace(cell_trans_id=variants),
                            _host_row_vertices=lambda: (x, y, sizes, starts))
    nets = np.array([2, 4], np.int64)
    cell = int(p["cell_of"][variants[0]])
    columns = _kernel.port_p4_net_columns(layer, owned=True)
    scope = _kernel.port_p4_local_scope(p, columns, nets)
    assert scope == (cell, 5)
    projected = _kernel.port_p4_local_net_rings(p, columns, nets, None, 100000, narrow=dtype == np.int32,
                                                scope_cell=scope[0], label_stride=scope[1], owned=True)
    for got, expected in zip(projected, (x + 100, y + 7, sizes, nets)):
        same(got, expected)


def test_scope_only_reads_owner_variants():
    class Counts(BadColumn):
        def __len__(self):
            return 2

    variants = np.array([0, 1], np.uint32)
    values = (BadColumn("x"), BadColumn("y"), Counts("sizes"), None)
    layer = SimpleNamespace(_refbase=lambda: None, _polygon_array=SimpleNamespace(cell_trans_id=variants),
                            _host_row_vertices=lambda: values)
    columns = _kernel.port_p4_net_columns(layer, owned=True, owners_only=True)
    assert _kernel.port_p4_local_scope({"cell_of": [7, 7]}, columns, [2, 5]) == (7, 6)


@pytest.mark.parametrize("bounds", [(0, 1), (1, 2), (0, 9)])
def test_owned_property_selection_preserves_types_and_snapshots(bounds):
    from davinci.props import Props

    props = Props(3)
    text = np.array([None, "δ\0β", "水"], dtype=object)
    nums = np.array([-0., np.nan, np.inf], dtype=np.float64)
    props.put("word", text)
    props.put("value", nums)
    gaps = np.array([1, 2, 3], np.int64)
    source = _kernel.PairRows.from_array(EdgePairArray(*horizontal(gaps, np.int64).T))
    held = _kernel.port_p4_filter_properties(props)
    props.put("word", "different")
    selected = (bounds[0] <= gaps) & (gaps < bounds[1])
    pairs, nets, result = _kernel.port_p4_distance_filter(source, *bounds, False, None, held, owned=True)
    assert len(pairs) == result.size == int(selected.sum()) and nets is None
    assert result.kind("word") == "string" and result.kind("value") == "number"
    same(result.column("word"), text[selected])
    same(result.column("value"), nums[selected])
    same(np.signbit(result.column("value")), np.signbit(nums[selected]))


@pytest.mark.parametrize("column,message", [(np.array([None], object), "property selection row is out of range"),
                                            (np.array([0], np.float64), "selection row is out of range")])
def test_foreign_pair_filter_casts_and_property_bounds(column, message):
    rows = horizontal([3, 3], np.float64) + 0.75
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    source = SimpleNamespace(**dict(zip(names, rows.T)), dtype=np.float64, symmetric=None)
    got, *_ = _kernel.port_p4_distance_filter(source, 3, 4, False)
    same(got, rows.astype(np.int32).T)
    with pytest.raises(IndexError) as caught:
        _kernel.port_p4_distance_filter(source, 3, 4, False, None, {"x": column})
    assert type(caught.value) is IndexError and str(caught.value) == message


@pytest.mark.parametrize("edge_receiver", [False, True])
def test_public_expression_edges_remain_mutable(tmp_path, edge_receiver):
    path = tmp_path / "facing-edges.gds"
    left, right = box(0, 0), box(14, 0)
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, left) + g.boundary(2, 0, right))))
    layout = davinci.Layout(str(path))
    a, b = (layout.read_layer(i, 0) for i in (1, 2))
    if edge_receiver:
        result = a.to_edges().separation(b.to_edges(), 0.004, davinci.projection, whole_edges=True,
                                         filtering_option="==")
    else:
        result = a.drc(davinci.separation(b, davinci.projection, whole_edges=True) == 0.004)
    array = result.edge_array
    assert result.size == 1 and array.dtype == np.int32
    assert array._native_edges is not None
    reference = result.select([0])
    expected = left[2] + left[3]
    for name, want in zip(("x1", "y1", "x2", "y2"), expected):
        same(getattr(array, name), np.array([want], np.int32))
    writable = array.x1
    writable[:] = 6
    assert writable is array.x1
    same(reference.edge_array.x1, np.array([6], np.int32))
    array.y2 = np.array([-3], np.int32)
    same(reference.edge_array.y2, np.array([-3], np.int32))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, ">u8"])
def test_filtered_net_ids_are_live_public_arrays(tmp_path, dtype):
    from davinci.layer import Layer

    gaps = [4, 7, 4]
    labels = np.array([11, 19, 11], dtype=dtype)
    layer = Layer.from_edge_pairs(public_layer(tmp_path), EdgePairArray(*horizontal(gaps, np.int32).T))
    layer._net = labels
    selected = layer.with_distance(0.004)
    chained = selected.with_distance(0.004)
    first = selected.net_ids
    assert isinstance(first, np.ndarray) and selected.net_ids is first
    same(first, labels[[0, 2]])
    first[1] = 25
    same(chained.net_ids, labels[[0, 2]])
    same(selected.with_distance(0.004).net_ids, np.array([11, 25], dtype=dtype))
    del layer, selected
    assert first.tolist() == [11, 25]
