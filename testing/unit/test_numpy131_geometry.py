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
"""Differential placement, boundary, clipping, query and public-helper checks."""
from types import SimpleNamespace

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci import _kernel, _cppbent, _cppcmds, _cppfilters, _port_p2_cmds
from _numpy131_oracle import oracle
from test_numpy131_columns import equal, plan_fixture


@pytest.mark.parametrize("variants", [[], [0], [0, 1, 2, 1], [3]])
def test_c30_variant_cell_identity(variants, monkeypatch):
    from davinci import flatness, placement, _native_builders, cpproute

    plan, core = plan_fixture()
    monkeypatch.setattr(placement, "host_plan", lambda core: plan)
    monkeypatch.setattr(flatness, "host_variant_per_row", lambda layer: np.asarray(variants, dtype=np.int64))
    monkeypatch.setattr(_cppbent, "_bent_placements", lambda core, plan, **kw: ((None,) * 7, None))
    monkeypatch.setattr(cpproute, "_key", lambda layer: 0)

    def merged(key, x, y, sizes, cells, *args, **kwargs):
        if "_frame" in kwargs:
            assert isinstance(cells, _kernel._PinnedColumn)
            return (x, y, sizes), cells.export()
        return (x, y, sizes), cells, {}

    monkeypatch.setattr(_kernel, "bent_merge", merged)
    monkeypatch.setattr(_native_builders, "host_deep_generated", lambda layer, plan, stream, cells: (*stream, cells))
    layer = SimpleNamespace(_layout=core, _host_row_vertices=lambda: (
        np.zeros(len(variants), dtype=np.int32), np.zeros(len(variants), dtype=np.int32),
        np.ones(len(variants), dtype=np.int64), None))
    got = _cppbent.host_merged_in_clusters(layer)
    want = oracle("_cppbent", "host_merged_in_clusters")(layer)
    if want is None:
        assert got is None
    else:
        equal(got, want)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("empty", [False, True])
def test_c35_deep_merge_concatenation(dtype, empty, monkeypatch):
    from davinci import _cppresolve, flatness, placement, _native_builders, cpproute
    from davinci.layer import Layer

    core = object()
    plan = {"_regular": True, "s_dx": np.array([], dtype=dtype)}
    xy = np.array([0, 0, 10, 10], dtype=dtype)[:0 if empty else 4]
    sizes = np.array([] if empty else [4], dtype=np.int64)
    cols = xy, xy[::-1].copy(), sizes, np.zeros(len(sizes), dtype=np.int64)
    layer = SimpleNamespace(_layout=core, layer=1, datatype=0)
    monkeypatch.setattr(placement, "can_flatten_natively", lambda core: True)
    monkeypatch.setattr(flatness, "prefers_deep", lambda layer: True)
    monkeypatch.setattr(_cppresolve, "operand_plan", lambda *layers: plan)
    monkeypatch.setattr(_native_builders, "host_attributed_rows", lambda layer, plan: cols)
    monkeypatch.setattr(Layer, "from_vertices", lambda layer, datatype, x, y, sizes, **kw: (
        x, y, sizes, np.asarray(kw["polygon_array"].cell_trans_id).astype(np.int64), None))
    monkeypatch.setattr(_cppresolve, "resolved", lambda comb, halo, *, owned=False: comb)
    monkeypatch.setattr(_kernel, "sized_per_frame", lambda key, x, y, sizes, frame, *args, owned=False: (
        (x, y, sizes), frame, None))
    monkeypatch.setattr(cpproute, "_key", lambda layer: 0)
    monkeypatch.setattr(_native_builders, "host_deep_generated", lambda layer, plan, stream, cells: (*stream, cells))
    equal(_cppcmds._host_deep_merged((layer, layer), False),
          oracle("_cppcmds", "_host_deep_merged")((layer, layer), False))


@pytest.mark.parametrize("dtype,wide", [(np.int32, False), (np.int64, False), (np.int64, True)])
@pytest.mark.parametrize("empty", [False, True])
def test_c39_boundary_edges_and_forced_cache_refusal(dtype, wide, empty, monkeypatch):
    from davinci import _port_p1_cmds
    from davinci.layer import Layer

    points = [(0, 0), (0, 10), (10, 10), (10, 0), (2, 2), (8, 2), (8, 8), (2, 8), (2, 8)]
    xy = np.asarray([] if empty else points, dtype=dtype).reshape(-1, 2)
    if wide:
        xy += 2**34
    sizes = np.asarray([] if empty else [4, 5], dtype=np.int64)

    def refuse():
        raise OSError("edge cache allocation refused for this test")

    region = SimpleNamespace(hull_and_hole_rings=lambda: (xy[:, 0], xy[:, 1], sizes), to_edges=refuse)
    source = SimpleNamespace(coord_dtype=dtype, _cpp_polygons=lambda *args, **kw: region)
    source.as_flat = lambda: source
    monkeypatch.setattr(Layer, "from_edge_array", lambda source, edges: edges)
    monkeypatch.setattr(_cppfilters, "fits_int32", lambda region: not wide)
    monkeypatch.setattr(_cppfilters, "_kind", lambda layer: "polygon")
    monkeypatch.setattr(_cppfilters, "hier_filter", lambda *args: None)
    monkeypatch.setattr(_port_p1_cmds, "cell_frame_edges", lambda layer: None)
    got = _cppfilters.CppFiltersMixin.to_edges(source)
    want = oracle("_cppfilters", "_ring_boundary_edges")(source, region)
    for name in ("poly_id", "x1", "y1", "x2", "y2"):
        equal(getattr(got, name), getattr(want, name))


@pytest.mark.parametrize("rows", [[], [[7, 3, -2, 4]], [[1, 9, 4, -3], [1, 9, 4, -3], [-7, -8, -1, -2]]])
def test_c43_clipping_windows(rows, monkeypatch):
    from davinci import placement

    values = np.asarray(rows, dtype=np.int64).reshape(-1, 4)
    source = SimpleNamespace(_lay_type="polygon")
    # The windows are taken from the edge set itself (PY071), so the edges are a real set.
    edges = _kernel.Edges.from_rows(1 << 16, values)
    monkeypatch.setattr(_cppcmds, "projected_deep", lambda source: True)
    monkeypatch.setattr(_cppcmds, "_flat_row_count", lambda source: 10**8)
    monkeypatch.setattr(placement, "route_projection", lambda source, **kw: (
        kw["windows"], kw["windows"], kw["windows"]))
    equal(_port_p2_cmds._rows_near_subject(source, edges),
          oracle("_port_p2_cmds", "_rows_near_subject")(source, edges))


def _query_oracle(rows, boxes, count):
    """The original stable sort, bincount/scan and inverse scatter preparation."""
    order = np.argsort(rows, kind="stable")
    sorted_boxes = np.ascontiguousarray(boxes[order])
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=count), out=offsets[1:])
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return offsets, sorted_boxes.reshape(-1), inverse


@pytest.mark.parametrize("rows", [[], [0], [2, 0, 2, 1, 0]])
def test_c67_query_csr_and_inverse(rows):
    rows = np.asarray(rows, dtype=np.int64)
    own = np.array([[0, 0, 10, 10], [-10, -10, 3, 3], [5, 5, 20, 20]], dtype=np.int64)
    boxes = own[rows].copy()
    boxes[:, 2:] -= np.arange(len(rows)).reshape(-1, 1)
    equal(_kernel.facade_prepare_queries(rows, boxes, own), _query_oracle(rows, boxes, len(own)))


@pytest.mark.parametrize("threads", [1, 2])
def test_c67_query_answers_in_requested_order(tmp_path, threads):
    from test_cpphier_cover import _block_index, _boxes_rings, _REGION

    _reads, _placements, _table, index = _block_index(tmp_path)
    own = index.row_boxes()
    rows = np.array([2, 0, 2, 1, 0], dtype=np.int64)
    boxes = own[rows].copy()
    region = _kernel.ImageRegion(*_boxes_rings(_REGION, np.int64), threads=threads, wound=True)
    expected = index.relate_to(region, threads=threads)[rows]
    equal(index.relate_to(region, query_rows=rows, query_boxes=boxes, threads=threads), expected)
    equal(index.relate_to(region, query_rows=rows[:0], query_boxes=boxes[:0]), np.zeros(0, dtype=np.uint8))


def _small_layout(path):
    """A few polygons and a text, repeated through asymmetric arrays and a bent placement."""
    layout = db.Layout()
    layout.dbu = .001
    leaf = layout.create_cell("LEAF")
    top = layout.create_cell("TOP")
    shapes = leaf.shapes(layout.layer(1, 0))
    shapes.insert(db.Box(0, 0, 10, 10))
    shapes.insert(db.Polygon([db.Point(30, 0), db.Point(35, 10), db.Point(40, 0)]))
    leaf.shapes(layout.layer(2, 0)).insert(db.Text("pin", db.Trans(0, 0)))
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(), db.Vector(100, 0), db.Vector(0, 200), 2, 3))
    top.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(2, 30, True, 1000, 1000)))
    layout.write(str(path))
    return davinci.Layout(str(path))


@pytest.mark.parametrize("raw", [False, True])
def test_public_vertex_rows_preserve_reference_order(tmp_path, raw):
    design = _small_layout(tmp_path / "points.gds")
    layer = design.read_layer(1, 0)
    if raw:
        layer = layer.raw()
    for obj in (layer, layer.select([1]), layer.flatten().select([1, 3, 5]), layer.select([])):
        counts = np.asarray(obj.sizes)
        equal(obj.rows_with_vertices(at_least=4), np.nonzero(counts >= 4)[0])
        equal(obj.rows_with_vertices(exactly=3), np.nonzero(counts == 3)[0])
        equal(obj.rows_with_vertices(at_least=99, exactly=4), np.nonzero(counts == 4)[0])


def test_public_placed_points_exact_and_table_only(tmp_path, monkeypatch):
    from davinci.placement import layout_tree

    design = _small_layout(tmp_path / "counts.gds")
    counts = design.core.probe_counts()
    copies = np.asarray(layout_tree(design.core).multiplicity(), dtype=np.float64)
    offsets = counts["cell_offsets"].astype(np.int64)
    cell_of = np.repeat(np.arange(len(copies)), np.diff(offsets))
    local = np.bincount(cell_of, weights=counts["points"].astype(np.float64), minlength=len(copies))
    expected = int((local * copies).sum())
    monkeypatch.setattr(davinci.Layout, "read_layer", lambda *args: pytest.fail("must not read geometry"))
    assert design.placed_points() == expected > 0


@pytest.mark.parametrize("points,copies", [([2**53 + 1], [3]), ([2**64 - 1, 2**64 - 1], [2**64 - 1]), ([], [])])
def test_exact_point_sum_exceeds_float_and_integer_widths(points, copies):
    offsets = np.array([0, len(points)] if copies else [0], dtype=np.int64)
    got = _kernel.facade_placed_points(offsets, np.asarray(points, dtype=np.uint64), np.asarray(copies, dtype=np.uint64))
    assert got == sum(points) * (copies[0] if copies else 0)


def test_placed_point_multiplicity_overflow_is_not_a_wrapped_answer(monkeypatch):
    from davinci import placement

    design = SimpleNamespace(core=SimpleNamespace(probe_counts=lambda: {
        "cell_offsets": np.array([0, 1]), "points": np.array([7])}))
    monkeypatch.setattr(placement, "layout_tree", lambda core: SimpleNamespace(
        multiplicity_columns=lambda: {"overflow": True, "multiplicity": np.array([0])}))
    with pytest.raises(OverflowError, match="multiplicity"):
        davinci.Layout.placed_points(design)


@pytest.mark.parametrize("kwargs,error", [({}, ValueError), ({"exactly": -1}, ValueError),
                                          ({"at_least": 2.5}, TypeError)])
def test_vertex_count_argument_checks(tmp_path, kwargs, error):
    layer = _small_layout(tmp_path / "check.gds").read_layer(1, 0)
    with pytest.raises(error):
        layer.rows_with_vertices(**kwargs)
