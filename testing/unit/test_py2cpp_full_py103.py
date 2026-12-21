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
"""The edge relations' read-merged helpers and the ring-boundary edges, against the stored bodies."""

from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, _cppfilters as filters, _cppheld, _kernel, cpproute
from davinci.arrays import EdgeArray
from davinci.layer import Layer, edges_known_merged
from davinci._cppops import _kind, _raw
from test_py2cpp_full_py048 import cpu, outcome  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host

RECT = [(0, 0), (0, 5), (10, 5), (10, 0)]
FAR = [(30, 0), (30, 5), (40, 5), (40, 0)]
TRIANGLE = [(0, 20), (0, 30), (10, 20)]
CUTTER = [(5, -2), (5, 3), (35, 3), (35, -2)]
WIDE = [(0, 0), (0, 5), (20, 5), (20, 0)]
EDGE_COLUMNS = ("poly_id", "x1", "y1", "x2", "y2")


# ----------------------------------------------------- the 67173255 bodies, as the oracle

def ref_ring_boundary_edges(layer, region):
    source = layer.as_flat()
    width = np.dtype(source.coord_dtype)
    if width == np.int32 and not filters.fits_int32(region):
        raise OverflowError(
            f"to_edges: layer {layer._layer}/{layer._datatype} reaches past the "
            f"32-bit coordinate range of this run (bbox {region.bbox()})")
    x, y, sizes = region.hull_and_hole_rings()
    x, y = np.asarray(x).astype(width, copy=False), np.asarray(y).astype(width, copy=False)
    sizes = np.asarray(sizes, dtype=np.int64)
    ids = _kernel.facade_sequence(x.shape[0], increment=True)
    columns = _kernel.facade_implicit_edges(x, y, _kernel.facade_offsets(sizes), ids)
    answer = Layer.from_edge_array(source, EdgeArray(ids, *columns[1:]))
    cpproute.count_route("to_edges")
    return answer


def ref_read_merged(layer):
    from davinci.layer import mark_edges_merged

    if edges_known_merged(layer):
        return layer
    merged = layer._cpp_edges().merged()  # noqa: SLF001
    if merged is None:
        return mark_edges_merged(layer)
    return mark_edges_merged(layer._cpp_answer("merged", merged, kind="edge"))  # noqa: SLF001


def ref_meet_rows(layer, other, negate):
    kind = _kind(other)
    if kind not in ("edge", "polygon") or _raw(layer) or _raw(other):
        return None
    try:
        receiver = layer._cpp_read_merged()  # noqa: SLF001
        mine = receiver._cpp_edges()  # noqa: SLF001
        if kind == "edge":
            return receiver, mine, mine.meeting(cpproute.edges_of(other), not negate)
        region = cpproute.region_of(other)
        if not filters.fits_int32(region):
            return None
        return receiver, mine, mine.meeting_region(region, not negate)
    except (NotImplementedError, RuntimeError):
        return None


def ref_cover(layer, name, other, relation, keep):
    from davinci._cppmeets import owned_edges, settled_copy

    copy = settled_copy(layer)
    got = (layer if copy is None else copy)._cpp_edge_cover_rows(other, relation, keep)  # noqa: SLF001
    if got is None:
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    if copy is not None:
        return owned_edges(layer, got[2])
    return got[0]._cpp_selection(name, got[1], got[2])  # noqa: SLF001


def ref_cover_rows(layer, other, relation, keep):
    if _kind(other) != "edge" or _raw(layer) or _raw(other):
        return None
    try:
        receiver = layer._cpp_read_merged()  # noqa: SLF001
        mine, theirs = receiver._cpp_edges(), cpproute.edges_of(other)  # noqa: SLF001
        merged = theirs.merged()
        return receiver, mine, mine.covered(theirs if merged is None else merged, relation, keep)
    except (NotImplementedError, RuntimeError):
        return None


def ref_area_meet(layer, name, other, negate):
    from davinci._cppmeets import hier_meet

    hier = hier_meet(layer, name, other, negate, False)
    if hier is not None:
        return hier
    region = layer._cpp_polygons(name, edges=True)  # noqa: SLF001
    if region is None or _kind(other) != "polygon" or _raw(other):
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    try:
        theirs = cpproute.region_of(other)
    except NotImplementedError:
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    if not filters.fits_int32(theirs):
        return layer._cpp_fallback(name, other)  # noqa: SLF001
    rows = region.rows_sharing_area(theirs, negate)
    if rows is None:
        return layer._cpp_selection(name, region, region.sharing_area(theirs, negate))  # noqa: SLF001
    return layer._cpp_reference(name, region, rows, region.select(rows))  # noqa: SLF001


# ----------------------------------------------------------------------------- scene

def world(tmp_path, tag):
    """A fresh read: receivers from layer 1/0, operands from layers 2/0 and 3/0."""
    folder = tmp_path / tag
    folder.mkdir()
    cell = gds.structure("UNIT", b"".join(gds.boundary(1, 0, ring) for ring in (RECT, FAR, TRIANGLE))
                         + gds.boundary(2, 0, CUTTER) + gds.boundary(3, 0, WIDE))
    top = gds.structure("TOP", gds.aref("UNIT", 200, 50, 3, 1, 100, 0))
    (folder / "w.gds").write_bytes(gds.library(cell + top))
    layout = Layout(str(folder / "w.gds"))
    one, two, three = layout.read_layer(1, 0), layout.read_layer(2, 0), layout.read_layer(3, 0)
    return {"read": one, "merged": one.merged(), "area": one.with_area(0, 1e6), "edges": one.to_edges(),
            "poly": two, "poly_edges": two.to_edges(), "wide": three, "wide_edges": three.to_edges(),
            "raw": two.raw(), "number": 5}


def shown(value):
    """A comparable face of an answer: type, size, the edge columns when it has them, the merged mark."""
    if value is None or isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, tuple):
        return tuple(shown(item) for item in value)
    if not isinstance(value, Layer):
        face = [type(value).__name__, int(value.count())]
        try:
            face.append(np.asarray(value.rows()).tolist())
        except Exception as error:  # a set that offers no rows
            face.append(type(error).__name__)
        return tuple(face)
    face = [type(value).__name__, int(value.size)]
    try:
        face.append([np.asarray(getattr(value.edge_array, c)).tolist() for c in EDGE_COLUMNS])
    except Exception as error:  # the face records which layers hold no edge columns
        face.append(type(error).__name__)
    face.append(edges_known_merged(value) if _kind(value) == "edge" else "polygons")
    return tuple(face)


def same(got, want):
    assert got[0] == want[0]
    if got[0] == "value":
        assert shown(got[1]) == shown(want[1]) and type(got[1]) is type(want[1])
    else:
        assert got[1] == want[1]


@pytest.fixture(autouse=True)
def lent_regions_released():
    """No region a test lent to a read outlives it (the registry is the worker's)."""
    _cppheld.release_lent_regions()
    yield
    _cppheld.release_lent_regions()


# ------------------------------------------------------------ _ring_boundary_edges, on stubs

def stub(xy, sizes, dtype, width, strided=True):
    """A layer and region stand-ins whose ring stream is ``xy`` (n, 2) with ``sizes``."""
    xy = np.asarray(xy, dtype=dtype).reshape(-1, 2)
    columns = (xy[:, 0], xy[:, 1]) if strided else (np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1]))
    region = SimpleNamespace(hull_and_hole_rings=lambda: (*columns, np.asarray(sizes, dtype=np.int64)),
                             bbox=lambda: (0, 0, 1, 1))
    layer = SimpleNamespace(_layer=7, _datatype=3)
    layer.as_flat = lambda: SimpleNamespace(coord_dtype=width)
    return layer, region


@pytest.fixture()
def edges_out(monkeypatch):
    monkeypatch.setattr(Layer, "from_edge_array", staticmethod(lambda source, edges: edges))
    monkeypatch.setattr(filters, "fits_int32", lambda _region: True)


def equal_edges(got, want):
    for name in EDGE_COLUMNS:
        np.testing.assert_array_equal(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), strict=True)


RINGS = {
    "empty": ([], []),
    "one square": (RECT, [4]),
    "square with a hole": (RECT + [(2, 2), (8, 2), (8, 8), (2, 8)], [4, 4]),
    "empty rings between": (RECT + RECT, [0, 4, 0, 0, 4, 0]),
    "tiny rings": ([(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)], [1, 2, 3]),
    "only empty rings": ([], [0, 0, 0]),
}


@pytest.mark.parametrize("strided", [True, False])
@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("case", list(RINGS))
def test_ring_boundary_edges_match_the_base(edges_out, case, dtype, width, strided):
    points, sizes = RINGS[case]
    layer, region = stub(points, sizes, dtype, width, strided)
    got = outcome(filters._ring_boundary_edges, layer, region)  # noqa: SLF001
    want = outcome(ref_ring_boundary_edges, layer, region)
    assert got[0] == want[0] == "value"
    equal_edges(got[1], want[1])


def test_the_edges_of_a_square_end_at_their_vertex_and_start_at_the_previous(edges_out):
    layer, region = stub(RECT, [4], np.int64, np.int64)
    edges = filters._ring_boundary_edges(layer, region)  # noqa: SLF001
    assert np.asarray(edges.poly_id).tolist() == [0, 1, 2, 3]
    assert np.asarray(edges.x1).tolist() == [10, 0, 0, 10] and np.asarray(edges.y1).tolist() == [0, 0, 5, 5]
    assert np.asarray(edges.x2).tolist() == [0, 0, 10, 10] and np.asarray(edges.y2).tolist() == [0, 5, 5, 0]
    assert np.asarray(edges.x1).dtype == np.int64


def test_a_wide_region_is_refused_for_a_narrow_run_and_kept_for_a_wide_one(edges_out, monkeypatch):
    points = [(2 ** 34 + x, y) for x, y in RECT]
    monkeypatch.setattr(filters, "fits_int32", lambda _region: False)
    layer, region = stub(points, [4], np.int64, np.int32)
    got, want = outcome(filters._ring_boundary_edges, layer, region), outcome(ref_ring_boundary_edges, layer, region)  # noqa: SLF001
    assert got[0] is OverflowError and got == want and "(bbox (0, 0, 1, 1))" in got[1]
    layer, region = stub(points, [4], np.int64, np.int64)
    got = filters._ring_boundary_edges(layer, region)  # noqa: SLF001
    equal_edges(got, ref_ring_boundary_edges(layer, region))
    assert int(np.asarray(got.x1).max()) == 2 ** 34 + 10


def test_a_long_ring_and_many_chunks_match_the_base(edges_out):
    rng = np.random.default_rng(5)
    sizes = [3, 0, 100_000, 0, 0, 7, 40_000, 1, 2] + [4] * 5000
    points = rng.integers(-2 ** 30, 2 ** 30, size=(sum(sizes), 2))
    layer, region = stub(points, sizes, np.int64, np.int32)
    equal_edges(filters._ring_boundary_edges(layer, region), ref_ring_boundary_edges(layer, region))  # noqa: SLF001


BAD = {
    "negative size": (RECT, [4, -1]),
    "sizes short": (RECT, [3]),
    "sizes long": (RECT, [4, 4]),
    "negative and long": (RECT, [-2, 9]),
}


@pytest.mark.parametrize("case", list(BAD))
def test_refused_streams_raise_the_base_error_in_the_base_order(edges_out, case):
    points, sizes = BAD[case]
    layer, region = stub(points, sizes, np.int64, np.int64)
    got, want = outcome(filters._ring_boundary_edges, layer, region), outcome(ref_ring_boundary_edges, layer, region)  # noqa: SLF001
    assert got[0] is not str and got[0] != "value" and got == want


def test_mismatched_columns_are_refused_after_the_sizes(edges_out):
    short = SimpleNamespace(hull_and_hole_rings=lambda: (np.arange(4), np.arange(3), np.asarray([-1, 7])), bbox=lambda: (0, 0, 1, 1))
    other = SimpleNamespace(hull_and_hole_rings=lambda: (np.arange(4), np.arange(3), np.asarray([4])), bbox=lambda: (0, 0, 1, 1))
    layer = SimpleNamespace(_layer=1, _datatype=0, as_flat=lambda: SimpleNamespace(coord_dtype=np.int64))
    for region in (short, other):
        got, want = outcome(filters._ring_boundary_edges, layer, region), outcome(ref_ring_boundary_edges, layer, region)  # noqa: SLF001
        assert got[0] != "value" and got == want
    assert outcome(filters._ring_boundary_edges, layer, short)[1] == "negative polygon size"  # noqa: SLF001
    assert outcome(filters._ring_boundary_edges, layer, other)[1] == "column lengths differ"  # noqa: SLF001


@pytest.mark.parametrize("name", ["area"])
def test_ring_boundary_edges_of_real_regions_match_the_base(tmp_path, name):
    mine, base = world(tmp_path, "m")[name], world(tmp_path, "b")[name]
    got = filters._ring_boundary_edges(mine, mine._cpp_region())  # noqa: SLF001
    want = ref_ring_boundary_edges(base, base._cpp_region())  # noqa: SLF001
    assert shown(got) == shown(want) and got.size >= 12


# ----------------------------------------------------- the KEPT routing bodies, differential

ROUTE = ["read", "merged", "area", "edges"]
OPERANDS = ["poly", "poly_edges", "wide", "wide_edges", "raw", "number"]


@pytest.mark.parametrize("name", ["edges", "wide_edges"])
def test_cpp_read_merged_matches_the_base(tmp_path, name):
    mine, base = world(tmp_path, "m")[name], world(tmp_path, "b")[name]
    same(outcome(mine._cpp_read_merged), outcome(ref_read_merged, base))  # noqa: SLF001


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("operand", OPERANDS)
def test_cpp_edge_meet_rows_matches_the_base(tmp_path, operand, negate):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    same(outcome(mine["edges"]._cpp_edge_meet_rows, mine[operand], negate),  # noqa: SLF001
         outcome(ref_meet_rows, base["edges"], base[operand], negate))


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("relation", ["covered", "sharing", "bogus"])
@pytest.mark.parametrize("operand", OPERANDS)
def test_cpp_edge_cover_rows_and_answers_match_the_base(tmp_path, operand, relation, keep):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    same(outcome(mine["edges"]._cpp_edge_cover_rows, mine[operand], relation, keep),  # noqa: SLF001
         outcome(ref_cover_rows, base["edges"], base[operand], relation, keep))
    name = "inside" if keep else "not_inside"
    same(outcome(mine["edges"]._cpp_edge_cover, name, mine[operand], relation, keep),  # noqa: SLF001
         outcome(ref_cover, base["edges"], name, base[operand], relation, keep))


def test_cover_keeps_some_but_not_all_edges(tmp_path):
    layers = world(tmp_path, "m")
    inside = layers["edges"]._cpp_edge_cover("inside", layers["wide_edges"], "covered", True)  # noqa: SLF001
    apart = layers["edges"]._cpp_edge_cover("not_inside", layers["wide_edges"], "covered", False)  # noqa: SLF001
    assert 0 < inside.size < layers["edges"].size and apart.size > 0


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("operand", OPERANDS)
@pytest.mark.parametrize("name", ["read", "merged", "area", "edges"])
def test_cpp_area_meet_matches_the_base(tmp_path, name, operand, negate):
    mine, base = world(tmp_path, "m"), world(tmp_path, "b")
    command = "outside" if negate else "not_outside"
    same(outcome(mine[name]._cpp_area_meet, command, mine[operand], negate),  # noqa: SLF001
         outcome(ref_area_meet, base[name], command, base[operand], negate))


def test_area_meet_answers_the_polygons_sharing_area(tmp_path):
    layers = world(tmp_path, "m")
    sharing = layers["merged"]._cpp_area_meet("not_outside", layers["wide"], False)  # noqa: SLF001
    assert 0 < sharing.size <= layers["merged"].size


def test_drawn_edges_of_a_raw_layer_match_the_stored_body(tmp_path):
    from davinci._native_builders import attributed_owner, drawn_edges

    def ref(layer):
        try:
            flat = layer.as_flat()
        except NotImplementedError:
            owner = attributed_owner(layer, "to_edges") if layer.is_ref else layer
            flat = owner.flatten()
        answer = Layer.from_edge_array(flat, EdgeArray(*drawn_edges(flat, flat)))
        cpproute.count_route("to_edges")
        return answer

    mine, base = world(tmp_path, "m")["raw"], world(tmp_path, "b")["raw"]
    same(outcome(filters._drawn_edges, mine), outcome(ref, base))  # noqa: SLF001
