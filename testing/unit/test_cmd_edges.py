# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""``edges`` / ``Layer.to_edges`` and its folded flat carrier foundation.

The cases are generated in memory from committed vertex lists and one closed
form. No dataset layout is read, and expected direction is independently
stored as digests and samples. The same helper drives both dynamic widths on
the run's device.
"""

import hashlib
import json
import os

import numpy as np
import pytest

from davinci.arrays import EdgeArray
from davinci.layer import Layer
from davinci.store import LayerStore


RINGS = (
    ((0, 0), (0, 4), (6, 4), (6, 0)),
    ((10, 0), (10, 6), (16, 0)),
    ((22, 0), (22, 7), (27, 10), (33, 0)),
    ((40, 0), (40, 6), (44, 6), (44, 6), (48, 0)),
)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "edges")


def _load_oracle():
    """Load the committed VAR 1 geometry and reference facts.

    Returns
    -------
    dict
        The stored 0.30.9 fixture.
    """
    path = os.path.join(DATA, "klayout_0_30_9.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
CASES = ORACLE["cases"]


class RegistryLayout:
    """The registry surface a generated flat layer needs."""

    def __init__(self):
        """Start one empty per-layout store."""
        self.store = LayerStore()

    # THE FLATNESS SURFACE TOO, since 2026-09-02. Every command routes
    # through `Layer.as_flat`, which asks `design_is_flat` -- and that
    # reads `cell_count` and `variant_edges` off whatever object the
    # layer holds as its layout. A stand-in that answered neither made
    # every routed command raise AttributeError. One cell and no
    # instance reference IS what a generated layer's registry is.
    cell_count = 1

    @staticmethod
    def variant_edges():
        """No instance reference, which is what makes this flat.

        Returns
        -------
        dict
            The two edge columns, empty.
        """
        empty = np.empty(0, dtype=np.uint32)
        return {"ref_cell_trans_id": empty,
                "parent_cell_trans_id": empty}


def _ring_edges(layer):
    """A polygon layer's own ring edges as an EdgeArray, at its coordinate width.

    One row per ring edge (each vertex to the next, the last back to the
    first), ``poly_id`` the ring's row: the payload the factory tests hand
    ``Layer.from_edge_array``.
    """
    x, y, sizes = (np.asarray(c) for c in (layer.x, layer.y, layer.sizes))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    idx = np.arange(x.shape[0], dtype=np.int64)
    ring = np.repeat(np.arange(sizes.shape[0], dtype=np.int64), sizes)
    nxt = np.where(idx + 1 == starts[ring] + sizes[ring], starts[ring], idx + 1)
    return EdgeArray(ring, x[idx], y[idx], x[nxt], y[nxt])


def _source(rings=RINGS, dtype=np.int32):
    """Build and register a polygon layer from generated rings.

    Parameters
    ----------
    rings : sequence, optional
        Polygon vertex lists.
    dtype : numpy dtype, optional
        Run coordinate width.

    Returns
    -------
    Layer
        Registered owning polygon layer.
    """
    points = [point for ring in rings for point in ring]
    x = np.asarray([p[0] for p in points], dtype=dtype)
    y = np.asarray([p[1] for p in points], dtype=dtype)
    sizes = np.asarray([len(ring) for ring in rings], dtype=np.int64)
    layout = RegistryLayout()
    layer = Layer.from_vertices(55, 0, x, y, sizes, layout=layout)
    layer._register(layout.store, is_original=True)
    return layer


def _expected(rings=RINGS, owner_rows=None):
    """Independent directed-edge oracle for generated rings.

    Parameters
    ----------
    rings : sequence, optional
        Polygon vertex lists.
    owner_rows : sequence of int, optional
        Ultimate polygon ids; local row numbers by default.

    Returns
    -------
    tuple
        Expected ``(poly_id, x1, y1, x2, y2)`` lists.
    """
    owner_rows = range(len(rings)) if owner_rows is None else owner_rows
    rows = [(pid, *ring[j - 1], *ring[j])
            for pid, ring in zip(owner_rows, rings)
            for j in range(len(ring))]
    return tuple([row[k] for row in rows] for k in range(5))


def _listed(array):
    """One EdgeArray as five host lists."""
    cols = (array.poly_id, array.x1, array.y1, array.x2, array.y2)
    return tuple(np.asarray(col).tolist() for col in cols)


def _ring_points(record):
    """Expand one committed literal or closed-form ring.

    Parameters
    ----------
    record : dict
        One fixture ring.

    Returns
    -------
    tuple
        Integer ``(x, y)`` vertices.
    """
    if "points" in record:
        return tuple(tuple(point) for point in record["points"])
    spec = record["generator"]
    if spec["kind"] != "x_monotone_zigzag":
        raise ValueError(f"unknown committed ring generator {spec['kind']!r}")
    x0, y0, count = spec["x0"], spec["y0"], spec["sloped_edges"]
    points = [(x0, 0), (x0, y0)]
    points.extend((x0 + i, y0 + (i & 1)) for i in range(1, count + 1))
    points.append((x0 + count, 0))
    return tuple(points)


def _case_rings(case):
    """Expand every ring in one committed case."""
    return tuple(_ring_points(record) for record in case["rings"])


def _row_lists(array, provenance=False):
    """Return endpoint rows, optionally followed by ultimate polygon id."""
    poly_id, x1, y1, x2, y2 = _listed(array)
    endpoints = zip(x1, y1, x2, y2)
    if provenance:
        return [list(row) + [pid] for row, pid in zip(endpoints, poly_id)]
    return [list(row) for row in endpoints]


def _digest(value):
    """Hash one JSON-normalised semantic value."""
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


class TestCommittedVariantFixture:
    """VAR 1's generated/read-back matrix is durable and replayable."""

    def test_fixture_owns_the_only_signature(self):
        assert ORACLE["command"] == "edges" and ORACLE["vars"] == [1]
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["thresholds"] == []
        assert ORACLE["edge_row_convention"] == "row j ends at source vertex j"

    def test_fixture_records_the_qualified_reference(self):
        ref = ORACLE["s4_reference"]
        assert ref["classification"] == "IN_WINDOW"
        assert ref["source_polygons"] == 13998826
        assert ref["output_edges"] == 55995304
        assert ref["driver_wall_ms"] == 187410
        assert ref["peak_kib"] == 24589788 and ref["report_complete"]

    @pytest.mark.parametrize("case", CASES, ids=lambda case: case["stem"])
    def test_full_committed_stream_is_exact(self, case, dv_device):
        rings = _case_rings(case)
        dtype = getattr(np, case["coord_dtype"])
        got = _source(rings, dtype).raw().to_edges().edge_array
        rows = _row_lists(got)
        assert len(rings) == case["polygon_count"]
        assert len(rows) == case["edge_count"]
        assert _digest(rows) == case["ordered_edge_sha256"]
        assert _digest(_row_lists(got, True)) == \
            case["ordered_edge_with_poly_id_sha256"]

    @pytest.mark.parametrize("case", CASES[:2],
                             ids=lambda case: case["stem"])
    def test_each_ring_digest_and_samples_are_exact(self, case, dv_device):
        rings = _case_rings(case)
        got = _source(rings, getattr(np, case["coord_dtype"])).raw().to_edges()
        rows, start = _row_lists(got.edge_array), 0
        for record, points in zip(case["rings"], rings):
            stop = start + len(points)
            ring_rows = rows[start:stop]
            assert len(points) == record["edge_count"]
            assert _digest(ring_rows) == record["edge_sha256"]
            assert all(ring_rows[item["row"]] == item["edge"]
                       for item in record["edge_samples"])
            assert all(list(points[item["row"]]) == item["point"]
                       for item in record.get("point_samples", []))
            start = stop


class TestVariantOne:
    """VAR 1: zero-argument polygon-to-owning-edges."""

    def test_exact_directed_rows(self, dv_device):
        """Directed rows are exposed as native host views."""
        got = _source().raw().to_edges()
        assert _listed(got.edge_array) == _expected()
        assert isinstance(got.edge_array.x1, np.ndarray)
        assert not got.edge_array.x1.flags.owndata

    def test_result_type_identity_and_count(self, dv_device):
        source = _source()
        got = source.raw().to_edges()
        assert got.lay_type == "edge" and not got.is_ref
        assert got.size == sum(map(len, RINGS))
        assert (got.layer, got.datatype, got.layout) == (55, 0, source.layout)

    def test_python_signature_rejects_modes(self):
        source = _source()
        with pytest.raises(TypeError):
            source.to_edges(1)
        with pytest.raises(TypeError):
            source.to_edges(mode="convex")

    # An edge-pair receiver is no longer a wrong kind: ``to_edges()`` on it
    # is the reference's ``edges`` (both edges of every pair), covered by
    # test_cmd_to_edges_pairs.py.
    @pytest.mark.parametrize("kind", ["edge", "text"])
    def test_wrong_receiver_kind_refuses(self, kind):
        with pytest.raises(TypeError, match="not 'polygon'"):
            Layer(kind, 1, 0).to_edges()


class TestDynamicWidthAndDegeneracy:
    """Copied coordinates keep width, sign, slope and zero edges."""

    @pytest.mark.parametrize("dtype", [np.int32, np.int64], ids=["i32", "i64"])
    def test_coordinate_width_is_unchanged(self, dtype, dv_device):
        got = _source(dtype=dtype).raw().to_edges().edge_array
        want = np.dtype(dtype)
        assert {got.x1.dtype, got.y1.dtype, got.x2.dtype, got.y2.dtype} == {want}
        assert got.poly_id.dtype == np.dtype(np.int64)

    def test_int64_absolute_extremes_are_copied(self, dv_device):
        wide = (((-(1 << 33), -4), (-(1 << 33), 0),
                 (-(1 << 33) + 6, 0), (-(1 << 33) + 6, -4)),
                (((1 << 33), 0), ((1 << 33), 7),
                 ((1 << 33) + 5, 9), ((1 << 33) + 9, 0)))
        got = _source(wide, np.int64).raw().to_edges().edge_array
        assert _listed(got) == _expected(wide)

    def test_repeated_vertex_emits_a_zero_length_edge(self, dv_device):
        got = _source().raw().to_edges().edge_array
        rows = list(zip(got.x1.tolist(), got.y1.tolist(),
                        got.x2.tolist(), got.y2.tolist()))
        assert rows.count((44, 6, 44, 6)) == 1

    def test_empty_layer_has_five_typed_empty_columns(self, dv_device):
        got = _source((), np.int32).raw().to_edges().edge_array
        assert got.size == 0 and got.poly_id.dtype == np.dtype(np.int64)
        assert all(col.dtype == np.dtype(np.int32)
                   for col in (got.x1, got.y1, got.x2, got.y2))


class TestPolygonReferenceInput:
    """The shared materializer maps receiver rows to ultimate poly ids."""

    def test_non_contiguous_reference(self, dv_device):
        source = _source()
        got = source.select([1, 3]).raw().to_edges().edge_array
        assert _listed(got) == _expected((RINGS[1], RINGS[3]), (1, 3))

    def test_select_of_select_stays_ultimate(self, dv_device):
        source = _source()
        ref = source.select([0, 2, 3]).select([1, 2])
        got = ref.raw().to_edges().edge_array
        assert ref.index_ref.tolist() == [2, 3]
        assert _listed(got) == _expected((RINGS[2], RINGS[3]), (2, 3))

    def test_empty_reference_still_generates_an_owner(self, dv_device):
        source = _source()
        got = source.select([]).raw().to_edges()
        assert got.lay_type == "edge" and got.size == 0
        assert got.lay_id != source.lay_id
        assert got.edge_array.poly_id.dtype == np.dtype(np.int64)


class TestGeneratedRegistration:
    """Every generated owner is fresh and selectors resolve into it."""

    def test_two_generations_get_distinct_fresh_ids(self, dv_device):
        """Fresh and increasing -- not consecutive: ``to_edges`` reads the
        receiver's MERGED polygons, and the merged view a first call
        builds registers too (once, cached on the receiver)."""
        source = _source()
        first, second = source.raw().to_edges(), source.to_edges()
        assert len({source.lay_id, first.lay_id, second.lay_id}) == 3
        assert source.lay_id < first.lay_id < second.lay_id
        assert source.layout.store.id_of(55, 0, "edge") is None

    def test_store_record_carries_the_typed_payload(self, dv_device):
        source = _source()
        got = source.raw().to_edges()
        record = got.layout.store.base(got.lay_id)
        assert not record.is_original and record.edge_array is got.edge_array
        assert record.size == got.size
        assert source.layout.store.base(source.lay_id).size == source.size

    def test_generated_select_and_chain(self, dv_device):
        got = _source().raw().to_edges()
        ref = got.select([0, 6, 12])
        again = ref.select([1])
        assert ref.lay_type == "edge_ref" and ref._ref_base_id == got.lay_id
        assert again.index_ref.tolist() == [6]
        assert ref.coord_dtype == got.coord_dtype
        assert _listed(ref.edge_array) == tuple(
            [column[i] for i in (0, 6, 12)] for column in _expected())

    @pytest.mark.parametrize("rows", [[0.5], [True]], ids=["float", "bool"])
    def test_generated_select_requires_integer_indices(self, rows, dv_device):
        with pytest.raises(TypeError, match="integer dtype"):
            _source().raw().to_edges().select(rows)

    def test_empty_generated_select_is_a_typed_ref(self, dv_device):
        owner = _source().raw().to_edges()
        ref = owner.select([])
        assert ref.lay_type == "edge_ref" and ref.size == 0
        assert ref._ref_base_id == owner.lay_id
        assert ref.edge_array.size == 0 and ref._edge_array is None

    def test_unregistered_source_refuses_factory(self):
        source = Layer.from_vertices(1, 0, np.arange(3, dtype=np.int32),
                                     np.zeros(3, np.int32), np.asarray([3]))
        payload = _ring_edges(source)
        with pytest.raises(NotImplementedError, match="register at birth"):
            Layer.from_edge_array(source, payload)

    def test_factory_refuses_a_changed_coordinate_width(self):
        source = _source(dtype=np.int32)
        n = sum(map(len, RINGS))
        payload = EdgeArray(np.zeros(n, dtype=np.int64),
                            *[np.zeros(n, dtype=np.int64)
                              for _ in range(4)])
        with pytest.raises(TypeError, match="retain the source"):
            Layer.from_edge_array(source, payload)

    def test_factory_requires_a_layer_and_an_edge_array(self):
        source = _source()
        payload = _ring_edges(source)
        with pytest.raises(TypeError, match="a Layer and an EdgeArray"):
            Layer.from_edge_array(object(), payload)
        with pytest.raises(TypeError, match="a Layer and an EdgeArray"):
            Layer.from_edge_array(source, object())

    def test_factory_takes_an_edge_source_as_well_as_a_polygon_one(self):
        # WIDENED 2026-09-02 for group 4's `join` and `or` on edge
        # receivers: `a.join(b)` between two edge layers derives new
        # edges from an EDGE source, and there is no polygon in reach to
        # register against. The factory only ever needed the layout, the
        # layer/datatype and the width, and all three are on an edge
        # layer too.
        source = _source()
        payload = _ring_edges(source)
        made = Layer.from_edge_array(source.raw().to_edges(), payload)
        assert made.lay_type == "edge"
        assert made.lay_id is not None and made.lay_id != source.lay_id
        assert made.size == payload.size


class TestImplicitEdgeReference:
    """Cheap edge refs may resolve a polygon owner's implicit row space."""

    def test_owner_rows_match_materialized_rows(self, dv_device):
        source = _source()
        rows = [0, 6, 12, 15]
        implicit = source.select_edges(rows)
        owned = source.raw().to_edges().edge_array
        assert implicit.lay_type == "edge_ref"
        assert implicit._ref_base_id == source.lay_id
        assert implicit._edge_array is None
        assert _listed(implicit.edge_array) == tuple(
            [column[i] for i in rows] for column in _listed(owned))

    def test_polygon_ref_positions_map_to_ultimate_rows(self, dv_device):
        source = _source()
        implicit = source.select([1, 3]).select_edges([0, 2, 3, 7])
        assert implicit.index_ref.tolist() == [4, 6, 11, 15]
        assert implicit.edge_array.poly_id.tolist() == [1, 1, 3, 3]

    def test_select_of_implicit_ref_is_one_hop(self, dv_device):
        source = _source()
        implicit = source.select_edges([0, 6, 12, 15]).select([1, 3])
        assert implicit.index_ref.tolist() == [6, 15]
        assert implicit._ref_base_id == source.lay_id

    def test_implicit_selector_requires_a_sorted_set(self, dv_device):
        with pytest.raises(ValueError, match="sorted ascending"):
            _source().select_edges([6, 0])

    @pytest.mark.parametrize("rows", [[0, 0], [-1], [16], [[0]]],
                             ids=["repeat", "negative", "past-end", "2d"])
    def test_implicit_selector_refuses_invalid_sets(self, rows, dv_device):
        with pytest.raises(ValueError):
            _source().select_edges(rows)

    @pytest.mark.parametrize("rows", [[0.5], [True]], ids=["float", "bool"])
    def test_implicit_selector_requires_integer_indices(self, rows, dv_device):
        with pytest.raises(TypeError, match="integer dtype"):
            _source().select_edges(rows)

    def test_empty_implicit_reference_resolves_without_payload(self, dv_device):
        source = _source()
        implicit = source.select_edges([])
        assert implicit.size == 0 and implicit.edge_array.size == 0
        assert implicit._edge_array is None and implicit._ref_base_id == source.lay_id

    def test_resolver_refuses_an_invalid_stored_row(self, dv_device):
        source = _source()
        implicit = source.select_edges([0])
        implicit._index_ref = np.array([sum(map(len, RINGS))], dtype=np.int64)
        with pytest.raises(ValueError, match="outside its ultimate owner"):
            implicit.edge_array


class TestLifetime:
    """Forget releases a generated owner; edge refs drop only their indices."""

    def test_generated_owner_is_released(self, dv_device):
        got = _source().raw().to_edges()
        assert got.size == sum(map(len, RINGS))
        assert got.forget() is True
        assert not got.valid

    def test_generated_ref_forgets_locally(self, dv_device):
        got = _source().raw().to_edges()
        ref = got.select([0])
        assert ref.forget() is False
        assert not ref.valid and got.valid and got.size > 0

    def test_implicit_ref_forgets_without_touching_polygon(self, dv_device):
        source = _source()
        ref = source.select_edges([0])
        assert ref.forget() is False
        assert not ref.valid and source.valid and source.size == len(RINGS)


class TestCarrierGuards:
    """Malformed payloads and polygon windows raise before a gather."""

    def _cols(self, n=3, dtype=np.int32):
        """Five valid carrier columns."""
        ids = np.arange(n, dtype=np.int64)
        coords = [np.zeros(n, dtype=dtype) for _ in range(4)]
        return [ids, *coords]

    def test_unequal_lengths_refuse(self):
        cols = self._cols()
        cols[-1] = cols[-1][:-1]
        with pytest.raises(ValueError, match="equal lengths"):
            EdgeArray(*cols)

    def test_mixed_coordinate_width_refuses(self):
        cols = self._cols()
        cols[-1] = cols[-1].astype(np.int64)
        with pytest.raises(TypeError, match="share int32 or int64"):
            EdgeArray(*cols)

    def test_float_coordinate_refuses(self):
        cols = self._cols()
        cols[1] = cols[1].astype(np.float32)
        with pytest.raises(TypeError, match="share int32 or int64"):
            EdgeArray(*cols)

    def test_poly_id_must_be_int64(self):
        cols = self._cols()
        cols[0] = cols[0].astype(np.int32)
        with pytest.raises(TypeError, match="poly_id must be int64"):
            EdgeArray(*cols)

    def test_non_array_column_refuses(self):
        cols = self._cols()
        cols[0] = list(range(3))
        with pytest.raises(TypeError, match="must be an array column"):
            EdgeArray(*cols)

    def test_two_dimensional_column_refuses(self):
        cols = self._cols()
        cols[1] = cols[1].reshape(1, 3)
        with pytest.raises(ValueError, match="one-dimensional"):
            EdgeArray(*cols)

    def test_bare_edge_owner_refuses_a_missing_payload(self):
        with pytest.raises(RuntimeError, match="owns no EdgeArray"):
            Layer("edge", 1, 0).edge_array

    def test_inconsistent_polygon_columns_refuse(self, dv_device):
        source = _source()
        source._y = source._y[:-1]
        with pytest.raises(ValueError, match="equal one-dimensional"):
            source.to_edges()

    def test_mixed_source_coordinate_width_refuses(self, dv_device):
        source = _source()
        source._y = source._y.astype(np.int64)
        with pytest.raises(TypeError, match="share dynamic int32 or int64"):
            source.to_edges()

    def test_float_size_column_refuses(self, dv_device):
        source = _source((RINGS[0],))
        source._sizes = np.array([4.0])
        with pytest.raises(TypeError, match="integer index/count"):
            source.to_edges()

    def test_window_columns_must_be_equal_one_dimensional(self, dv_device):
        source = _source((RINGS[0],))
        source._sizes = np.array([[4]], dtype=np.int64)
        with pytest.raises(ValueError, match="equal 1-D columns"):
            source.to_edges()

    def test_negative_size_refuses(self, dv_device):
        source = _source((RINGS[0],))
        source._sizes = np.array([-1], dtype=np.int64)
        with pytest.raises(ValueError, match="cannot be negative"):
            source.to_edges()

    def test_out_of_range_start_refuses(self, dv_device):
        source = _source((RINGS[0],))
        source._offsets = np.array([5, 9], dtype=np.int64)
        with pytest.raises(ValueError, match="outside"):
            source.to_edges()

    def test_overlapping_windows_refuse(self, dv_device):
        source = _source((RINGS[0], RINGS[1]))
        source._sizes = np.array([4, 3], dtype=np.int64)
        source._offsets = np.array([0, 2, 7], dtype=np.int64)
        with pytest.raises(ValueError, match="non-overlapping"):
            source.to_edges()
