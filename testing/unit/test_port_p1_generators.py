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
"""Whole-column generators, checked against preserved bodies without an external runner.

The preserved 1.2.0 bodies' answers on these inputs are frozen in
``data/frozen/test_port_p1_generators.json`` (see ``_frozen``).
"""
from fractions import Fraction

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from davinci import _kernel as native
from davinci import cpproute
from davinci.settings import settings

FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


def _edge_columns(layer, names=("x1", "y1", "x2", "y2")):
    """An edge layer's columns in row order, as lists."""
    return [np.asarray(getattr(layer.edge_array, name)).tolist() for name in names]


@pytest.fixture(autouse=True)
def cpp_route():
    """Select the native route for each proof.

    Yields
    ------
    None
        Restores settings afterwards.
    """
    before = settings.device, settings.threads
    settings.device, settings.threads = "cpu", 1
    yield
    settings.device, settings.threads = before


def _layer(tmp_path, deep=False):
    """Write a small layout using the engine test encoder.

    Returns
    -------
    Layer
        Sloped and rectilinear polygons, optionally nested and arrayed.
    """
    import _gdsgen as g

    shape = g.boundary(1, 0, [(0, 0), (0, 1000), (1000, 1000), (1000, 0)])
    shape += g.boundary(1, 0, [(1500, 0), (1700, 500), (2300, 0)])
    if deep:
        leaf = g.structure("LEAF", shape)
        middle = g.structure("MID", g.sref("LEAF", 0, 0) + g.sref("LEAF", 3000, 0, reflect=True))
        nested = g.structure("NEST", g.sref("MID", 100, 200, angle=90))
        top = b"".join(g.sref("NEST", k * 12000, 3000, angle=k * 90, reflect=bool(k % 2))
                       for k in range(4))
        top += g.aref("NEST", 60000, 0, 2, 2, 10000, 10000)
        blob = g.library(leaf + middle + nested + g.structure("TOP", top))
    else:
        blob = g.library(g.structure("TOP", shape))
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(blob)
    return davinci.Layout(str(path)).read_layer(1, 0)


def _canonical(columns):
    """Canonical exact ring rows, retaining direction.

    Returns
    -------
    list
        Sorted vertex tuples after cyclic rotation.
    """
    x, y, sizes = columns[:3]
    rows, off = [], 0
    for size in sizes:
        n = int(size)
        points = list(zip(map(int, x[off:off + n]), map(int, y[off:off + n])))
        if points:
            first = min(range(n), key=points.__getitem__)
            rows.append(tuple(points[first:] + points[:first]))
        off += n
    return sorted(rows)


@pytest.mark.parametrize("anchor", [0, 1, 2])
@pytest.mark.parametrize("length,fraction", [
    (0, "0"), (0, "0.95"), (7, "0"), (2, "0.475"), (50, "1.2"),
])
def test_segments_match_integer_oracle(request, anchor, length, fraction):
    """Both rational branches and irrational brackets retain exact endpoints."""
    coords = np.array([[0, 0, 1001, 0], [-1001, -500, 0, -500],
                       [500, 500, 513, 517], [5, 8, 5, 8],
                       [-13, 17, 0, 0], [10, -7, 13, -3]], dtype=np.int32).T
    ids = np.arange(coords.shape[1], dtype=np.int64)
    got = native.port_p1_edges((ids, *coords), 4,
                               (length, Fraction(fraction).numerator,
                                Fraction(fraction).denominator, anchor), width=32)
    # the frozen answer is compute.edgefilter.center_columns / segment_columns
    assert _matches(request, [np.asarray(column).tolist() for column in got[1:]])


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("op,args", [
    (5, (30, 80, 32)), (5, (0, 0, 8)), (6, (50, 0)), (6, (50, 1)), (6, (0, 0)),
])
def test_curves_match_column_oracle(request, width, op, args):
    """Curved and simplified ring streams match the preserved vector operations."""
    points = np.array([(0, 0), (2000, 0), (2000, 970), (1500, 970),
                       (1500, 1000), (1000, 1000), (1000, 1030), (0, 1030)], dtype=f"int{width}")
    x, y = points.T
    sizes = np.array([len(x)], dtype=np.int64)
    got = native.port_p1_rings((x, y, sizes), op, args, width=width)
    # the frozen answer is compute.transform.rounded_ring_points / shapes.smooth_rings
    assert _matches(request, _canonical(got))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command,args", [
    ("extents", ()), ("middle", ()), ("extent_refs", ("bottom",)), ("hulls", ()),
    ("corners", (-90,)), ("moved", (0.125, -0.25)), ("move", (0.125, -0.25)),
    ("rotated", (90,)), ("rotate", (-90,)), ("scaled", (1.5,)),
    ("transformed", (90, 1.0, True, 0.125, -0.25)), ("snapped", (0.03,)),
    ("snap", (0.03,)), ("smoothed", (0.01,)), ("rounded_corners", (0.02, 0.03, 16)),
])
def test_polygon_route_does_not_call_old_body(request, tmp_path, monkeypatch, deep, command, args):
    """Every polygon generator reaches C++ on flat and nested array inputs."""
    from davinci._command_bodies.builders import PolygonBuildMixin

    source = _layer(tmp_path, deep)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved command body executed")
    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = cpproute.route_counts()
    got = getattr(source, command)(*args)
    after = cpproute.route_counts()
    assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    # the frozen answer is the body's on the independently projected flat receiver
    assert _matches(request, _canonical(got.flatten().row_vertices()))


def test_constructor_and_structural_rows_keep_order(tmp_path):
    """Native storage copies its inputs and gathers structural rows exactly."""
    source = _layer(tmp_path)
    x = np.array([10, 0, 0, 10, 80, 40, 40, 80], dtype=np.int32)
    y = np.array([0, 0, 10, 10, 0, 0, 10, 10], dtype=np.int32)
    sizes = np.array([4, 4], dtype=np.int64)
    got = davinci.Layer.from_rings(source, x, y, sizes)
    x[0] = 999
    assert int(got.x[0]) == 10
    np.testing.assert_array_equal(got.row_vertices()[3], [0, 4, 8])
    np.testing.assert_array_equal(got.vertices_of(1), [[80, 0], [40, 0], [40, 10], [80, 10]])
    sub = got.select([1])
    np.testing.assert_array_equal(sub.row_vertices()[0], [80, 40, 40, 80])
    with pytest.raises((IndexError, RuntimeError)):
        got.vertices_of(2)


def test_pair_sides_and_empty_reference(tmp_path, monkeypatch):
    """Pair sides in the pair's own order preserve row provenance, including empty selections."""
    from davinci.arrays import EdgePairArray
    from davinci.conversions import EdgePairConversionMixin

    source = _layer(tmp_path)
    cols = np.array([[20, 10, 20, 0, 0, 0, 0, 10],
                     [0, 0, 5, 5, 6, 6, 9, 9]], dtype=np.int32).T
    pairs = davinci.Layer.from_edge_pairs(source, EdgePairArray(*cols, np.array([True, False])))
    cols[0, 0] = 999

    def forbidden(*_args, **_kwargs):
        raise AssertionError("old pair conversion executed")
    monkeypatch.setattr(EdgePairConversionMixin, "_pair_edges", forbidden)
    first, second = pairs.first_edges(), pairs.second_edges()
    # the pair's own order, symmetric or not (decision 349)
    np.testing.assert_array_equal(first.edge_array.x1, [20, 0])
    np.testing.assert_array_equal(second.edge_array.x1, [0, 6])
    np.testing.assert_array_equal(first.edge_array.poly_id, [0, 1])
    assert pairs.select([]).first_edges().size == 0


def test_malformed_stream_and_width_overflow():
    """Native validation refuses bad lengths and transformed width overflow."""
    with pytest.raises(ValueError):
        native.port_p1_rings(([0, 1], [0], [2]))
    with pytest.raises(ValueError):
        native.port_p1_rings(([0], [0], [2]))
    with pytest.raises(TypeError, match="integers"):
        native.port_p1_rings(([0], [0], [1.5]))
    with pytest.raises(OverflowError):
        native.port_p1_rings(([2147483647], [0], [1]), 3,
                             (0, 1, 0, 32), (0.0, 1.0), width=32)


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("angle,mag,mirror", [
    (0, 1, False), (90, 1, True), (-90, 1, True), (180, 1, False),
    (37, 1.2, True), (0, 0.5, False),
])
def test_transform_matches_sanctioned_oracle(request, width, angle, mag, mirror):
    """Quarter turns are exact; arbitrary transforms match the preserved float path."""
    x = np.array([-101, -3, 0, 100, 117], dtype=f"int{width}")
    y = np.array([-87, 4, 19, 73, -13], dtype=f"int{width}")
    got = native.port_p1_rings((x, y, [len(x)]), 3,
                               (int(mirror), 23, -12, width), (angle, mag), width=width)
    # the frozen answer is compute.transform.layer_transform's (ring reversed under a mirror)
    assert _matches(request, [np.asarray(got[0]).tolist(), np.asarray(got[1]).tolist()])


@pytest.mark.parametrize("command,args", [
    ("centers", (0, 0.95)), ("start_segments", (0.01, 0.5)),
    ("end_segments", (0.01, 0.5)), ("extended", (0.01, 0.02, 0.03, 0.04)),
    ("extended_in", (0.03,)), ("extended_out", (0.03,)),
])
def test_edge_generators_bypass_bodies(request, tmp_path, monkeypatch, command, args):
    """Every edge-generator entry point executes its native command family."""
    from davinci._command_bodies.builders import PolygonBuildMixin

    layer = _layer(tmp_path).to_edges()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("old edge generator executed")

    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = cpproute.route_counts()["cpp"].get(command, 0)
    got = getattr(layer, command)(*args)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before
    if got.lay_type == "edge":
        # the frozen answer is the preserved body's columns, in row order
        assert _matches(request, _edge_columns(got))
    else:
        if command == "extended":
            import klayout.db as db
            from hiercorpus.compare import snapshot, kl_snapshot

            array = layer.edge_array
            oracle = db.Edges([db.Edge(int(x1), int(y1), int(x2), int(y2))
                               for x1, y1, x2, y2 in zip(array.x1, array.y1, array.x2, array.y2)])
            want = oracle.extended(10, 20, 30, 40, False)
            assert snapshot(got, properties=False, merged=True) == kl_snapshot(want, merged=True)
        else:
            assert _matches(request, _canonical(got.row_vertices()))


@pytest.mark.parametrize("spec", [
    (), ("center",), ("bottom",), (0.125, -0.25, 1.5, 0.75), (0.25, 0.75),
])
def test_extent_reference_forms_against_body(request, tmp_path, spec):
    """All extent grammars and both output carriers equal the preserved body."""
    layer = _layer(tmp_path)
    for mode in (davinci.as_boxes, davinci.as_dots):
        got = layer.extent_refs(*spec, mode)
        if mode is davinci.as_dots:
            assert _matches(request, _edge_columns(got), "dots")
        else:
            assert _matches(request, _canonical(got.row_vertices()), "boxes")


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("command,args", [
    ("corners", (-90, 90)), ("hulls", ()), ("extents", ()), ("middle", ()),
    ("smoothed", (0.01,)), ("rounded_corners", (0.02, 0.03, 24)),
    ("transformed", (37, 1.2, True)), ("snapped", (0.017, 0.023)),
])
def test_holed_rows_and_raw_forms_equal_oracle(request, tmp_path, raw, command, args):
    """Keyhole contours, overlaps and raw rows preserve the oracle's exact rings."""
    source = _layer(tmp_path)
    points = np.array([(0, 0), (0, 1000), (1000, 1000), (1000, 0), (0, 0),
                       (200, 200), (800, 200), (800, 800), (200, 800),
                       (200, 200), (0, 0), (900, 0), (900, 500),
                       (1400, 500), (1400, 0)], dtype=np.int32)
    receiver = davinci.Layer.from_rings(source, points[:, 0], points[:, 1], np.array([11, 4]))
    if raw:
        receiver = receiver.raw()
    if command == "snapped" and not raw:
        # MERGED SEMANTICS: the reference snaps the merged polygons (the
        # keyhole and the overlapping box as one), the preserved 1.2.0 body
        # the stored rows; klayout.db is the oracle here.
        import klayout.db as kdb

        rings = kdb.Region()
        rings.insert(kdb.Polygon([kdb.Point(int(x), int(y)) for x, y in points[:11]]))
        rings.insert(kdb.Polygon([kdb.Point(int(x), int(y)) for x, y in points[11:]]))
        want = rings.merged().snapped(17, 23)
        x, y, sizes = getattr(receiver, command)(*args).row_vertices()[:3]
        got, at = kdb.Region(), 0
        for size in sizes:
            got.insert(kdb.Polygon([kdb.Point(int(x[i]), int(y[i])) for i in range(at, at + int(size))]))
            at += int(size)
        assert (got.merged() ^ want).is_empty()
        return
    got = getattr(receiver, command)(*args)
    assert _matches(request, _canonical(got.row_vertices()))


@pytest.mark.parametrize("command,args", [
    ("corners", (-90,)), ("hulls", ()), ("extents", ()), ("middle", ()),
    ("smoothed", (0.01,)), ("rounded_corners", (0.02, 0.03, 24)),
    ("transformed", (37, 1.2, True)), ("snapped", (0.017, 0.023)),
])
def test_empty_polygon_forms(tmp_path, command, args):
    """Every polygon family answers empty native columns without a body fallback."""
    source = _layer(tmp_path)
    empty = davinci.Layer.from_rings(source, np.zeros(0, dtype=np.int32),
                                     np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64))
    before = cpproute.route_counts()["cpp"].get(command, 0)
    got = getattr(empty, command)(*args)
    assert got.size == 0
    assert cpproute.route_counts()["cpp"].get(command, 0) > before


def test_extreme_int32_local_geometry(tmp_path):
    """Small local differences at int32 limits retain exact native coordinates."""
    source = _layer(tmp_path)
    high = np.iinfo(np.int32).max
    x = np.array([high - 100, high - 100, high - 10, high - 10], dtype=np.int32)
    y = np.array([-high + 100, -high + 10, -high + 10, -high + 100], dtype=np.int32)
    layer = davinci.Layer.from_rings(source, x, y, np.array([4]))
    got = layer.extents()
    assert _canonical(got.row_vertices()) == _canonical((x[::-1], y[::-1], [4]))
    moved = layer.moved(0.001, -0.001)
    assert _canonical(moved.row_vertices()) == _canonical((x + 1, y - 1, [4]))


@pytest.mark.parametrize("command,args", [
    ("moved", (0.125, -0.25)), ("move", (0.125, -0.25)),
    ("rotated", (90,)), ("rotate", (-90,)), ("scaled", (1.5,)),
    ("transformed", (37, 1.2, True, 0.125, -0.25)),
])
def test_edge_transform_forms_match_body(request, tmp_path, monkeypatch, command, args):
    """Both endpoints of edge receivers use native transforms, preserving provenance."""
    from davinci._command_bodies.builders import PolygonBuildMixin

    layer = _layer(tmp_path).to_edges()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved edge transform executed")

    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = cpproute.route_counts()["cpp"].get(command, 0)
    got = getattr(layer, command)(*args)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before
    assert _matches(request, _edge_columns(got, ("poly_id", "x1", "y1", "x2", "y2")))


def test_mirror_parity_propagates_without_expanding_arrays():
    """Anchored segments distinguish mirrored, unmirrored and mixed image classes."""
    h = {"cell_count": 3, "tops": [0], "s_parent": [0, 0],
         "s_child": [1, 2], "s_code": [0, 4], "s_x": [0, 100], "s_y": [0, 0]}
    names = ("a_parent", "a_child", "a_code", "a_x", "a_y",
             "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")
    h.update({name: [] for name in names})
    np.testing.assert_array_equal(native.port_p1_parity(h, [0, 1, 2]), [0, 0, 1])
    h["s_child"] = [1, 1]
    with pytest.raises(ValueError, match="mirrored AND unmirrored"):
        native.port_p1_parity(h, [1])


@pytest.mark.parametrize("name", [
    "center", "c", "bottom_center", "bc", "bottom_left", "bl", "bottom_right", "br",
    "top_center", "tc", "top_left", "tl", "top_right", "tr", "left_center", "lc",
    "right_center", "rc", "south", "s", "left", "bottom", "right", "top", "t",
])
def test_named_extent_reference_aliases(request, tmp_path, name):
    """Named reference aliases and leading colons use the native scalar grammar."""
    layer = _layer(tmp_path)
    before = cpproute.route_counts()["cpp"].get("extent_refs", 0)
    got = layer.extent_refs(":" + name, davinci.as_dots)
    assert cpproute.route_counts()["cpp"].get("extent_refs", 0) > before
    # the frozen answer is the body's for the bare name
    assert _matches(request, _edge_columns(got))


@pytest.mark.parametrize("deep", [False, True])
def test_structural_edges_are_native(tmp_path, monkeypatch, deep):
    """Implicit edges close each projected raw row and retain directed endpoint order."""
    from davinci._command_bodies.layer import LayerBodies

    layer = _layer(tmp_path, deep)
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_stream()
    expected, first = [], 0
    for count in sizes:
        count = int(count)
        for j in range(count):
            a, b = first + (j - 1) % count, first + j
            expected.append((int(x[a]), int(y[a]), int(x[b]), int(y[b])))
        first += count

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved structural edge accessor executed")

    monkeypatch.setattr(LayerBodies, "edges", forbidden)
    before = cpproute.route_counts()["cpp"].get("edges", 0)
    got = layer.edges()
    assert list(zip(*got)) == expected
    assert cpproute.route_counts()["cpp"].get("edges", 0) > before


def test_supplied_polygon_metadata_is_native_owned():
    """The polygon constructor owns attribution, counts and supplied flags in C++."""
    from davinci.arrays import PolygonArray

    variants = np.array([0], dtype=np.int64)
    counts = np.array([4], dtype=np.int64)
    ortho = np.array([True])
    ring = np.array([False])
    data = PolygonArray(variants, counts, ortho, ring)
    layer = davinci.Layer.from_vertices(
        1, 0, np.array([0, 0, 10, 10], np.int32),
        np.array([0, 10, 10, 0], np.int32), [4], polygon_array=data)
    variants[0], counts[0], ortho[0], ring[0] = 1, 9, False, True
    got = layer.polygon_array
    assert got.cell_trans_id.dtype == got.vertex_count.dtype == np.uint32
    np.testing.assert_array_equal(got.cell_trans_id, [0])
    np.testing.assert_array_equal(got.vertex_count, [4])
    assert isinstance(got._ortho, np.ndarray) and isinstance(got._ring, np.ndarray)
    np.testing.assert_array_equal(got._ortho, [True])
    np.testing.assert_array_equal(got._ring, [False])


@pytest.mark.parametrize("width", [32, 64])
def test_structural_accessors_use_the_registered_row_owner(tmp_path, monkeypatch, width):
    """A hollow result and its references expose one owner's rows at run width."""
    import _gdsgen as g

    shift = 0 if width == 32 else 1 << 30
    body = g.boundary(1, 0, [(shift, 0), (shift, 1000), (shift + 1000, 1000), (shift + 1000, 0)])
    path = tmp_path / "owner.gds"
    path.write_bytes(g.library(g.structure("TOP", body)))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    result = source.merged()
    selected = result.select([0])
    # Reserve/build the actual owner before reading either public accessor.
    owner = selected._refbase()
    before = cpproute.route_counts()["cpp"].get("row_vertices", 0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved structural accessor executed")

    monkeypatch.setitem(cpproute._ORIGINAL, "row_vertices", forbidden)
    columns = result.row_vertices()
    assert columns[0] is result.x is owner.x
    assert columns[1] is result.y is owner.y
    assert columns[0].dtype == columns[1].dtype == np.dtype(f"int{width}")
    assert cpproute.route_counts()["cpp"].get("row_vertices", 0) > before
    np.testing.assert_array_equal(selected.vertices_of(0), result.vertices_of(0))
    assert selected.flatten().coord_dtype == result.coord_dtype


@pytest.mark.parametrize("command,args", [
    ("corners", (90,)), ("smoothed", (0.06,)),
    ("smoothed", (0.06, True)), ("rounded_corners", (0.03, 0.06, 24)),
    ("moved", (0.003, -0.007)), ("snapped", (0.003, 0.007)),
])
def test_generators_on_nested_general_placements(request, tmp_path, monkeypatch, command, args):
    """Arbitrary rotations, magnifications, mirrors and arrays match projected bodies."""
    import _gdsgen as g
    from davinci._command_bodies.builders import PolygonBuildMixin

    zig = [(0, 0), (2000, 0), (2000, 960), (1960, 1000), (0, 1000)]
    leaf = g.structure("LEAF", g.boundary(1, 0, zig))
    middle = g.structure("MID", g.sref("LEAF", 3000, 2000, angle=37, mag=1.25, reflect=True))
    nested = g.structure("NEST", g.sref("MID", 1000, -2000, angle=90))
    top = g.structure("TOP", g.aref("NEST", 0, 0, 2, 2, 20000, 20000)
                      + g.sref("NEST", -20000, -20000, angle=270, reflect=True))
    path = tmp_path / "general.gds"
    path.write_bytes(g.library(leaf + middle + nested + top))
    source = davinci.Layout(str(path)).read_layer(1, 0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved polygon generator executed")

    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = cpproute.route_counts()
    actual = getattr(source, command)(*args)
    after = cpproute.route_counts()
    assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
    # the frozen answer is the body's on the flattened (projected) layer
    assert _matches(request, _canonical(actual.row_vertices()))


@pytest.mark.parametrize("shift", range(5))
@pytest.mark.parametrize("interacting", [False, True])
@pytest.mark.parametrize("hv_keep", [False, True])
def test_smoothing_does_not_depend_on_the_contour_start(tmp_path, monkeypatch, shift, interacting, hv_keep):
    """Every starting vertex, alone and after a real merge, smooths as KLayout deep does.

    The reference smooths each contour in its normal form (the hull clockwise,
    from its smallest point), so where a stored ring starts cannot change the
    answer. Compared as geometry, NOT both ways, exact. (Not a frozen 1.2.0
    answer: 1.2.0 smoothed counter-clockwise contours from their stored start,
    which the reference does not.)
    """
    import klayout.db as db
    from davinci._command_bodies.builders import PolygonBuildMixin

    source = _layer(tmp_path)
    points = np.array([(0, 0), (0, 1000), (1960, 1000), (2000, 960), (2000, 0)], np.int32)
    points = np.roll(points, shift, axis=0)
    sizes = [5]
    if interacting:
        points = np.concatenate((points, points + [1000, 0])).astype(np.int32)
        sizes.append(5)
    layer = davinci.Layer.from_rings(source, points[:, 0], points[:, 1], sizes)
    reference_layout = db.Layout()
    cell = reference_layout.create_cell("TOP")
    shapes = cell.shapes(reference_layout.layer(1, 0))
    for start in np.cumsum([0] + sizes[:-1]):
        ring = points[start:start + 5]
        shapes.insert(db.Polygon([db.Point(int(px), int(py)) for px, py in ring]))
    store = db.DeepShapeStore()
    expected = db.Region(cell.begin_shapes_rec(reference_layout.layer(1, 0)), store).smoothed(60, hv_keep)
    expected = db.Region([db.Polygon(p) for p in expected.each()])

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved smoothing body executed")

    monkeypatch.setattr(PolygonBuildMixin, "smoothed", forbidden)
    before = cpproute.route_counts()
    actual = layer.smoothed(0.06, hv_keep)
    x, y, ring_sizes = actual.row_vertices()[:3]
    got, at = db.Region(), 0
    for size in map(int, ring_sizes):
        got.insert(db.Polygon([db.Point(int(px), int(py)) for px, py in zip(x[at:at + size], y[at:at + size])]))
        at += size
    assert (got - expected).is_empty() and (expected - got).is_empty()
    after = cpproute.route_counts()
    assert after["cpp"].get("smoothed", 0) > before["cpp"].get("smoothed", 0)
    assert after["fallback"].get("smoothed", 0) == before["fallback"].get("smoothed", 0)


@pytest.mark.parametrize("angles", [(-90,), (90,), (-135, 90), (0, 0)])
def test_deep_corner_assembly_bypasses_python_helpers(request, tmp_path, monkeypatch, angles):
    """Resolved rings, tidying and variant attribution agree with the old deep body."""
    from davinci import _cppresolve
    from davinci._command_bodies.builders import PolygonBuildMixin

    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.99)
    source = _layer(tmp_path, deep=True)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved deep corner preparation executed")

    monkeypatch.setattr(PolygonBuildMixin, "corners", forbidden)
    monkeypatch.setattr(native, "corner_marks_per_frame", forbidden)
    monkeypatch.setattr(_cppresolve, "resolved", forbidden)
    before = cpproute.route_counts()
    actual = source.corners(*angles)
    after = cpproute.route_counts()
    assert after["cpp"].get("corners", 0) > before["cpp"].get("corners", 0)
    assert after["fallback"].get("corners", 0) == before["fallback"].get("corners", 0)
    assert actual._deep_rows
    # the old deep body's rows, variants and flattened rows, frozen
    assert _matches(request, _canonical(actual.row_vertices()), "rows")
    assert _matches(request, np.asarray(actual.polygon_array.cell_trans_id).tolist(), "variants")
    assert _matches(request, _canonical(actual.flatten().row_vertices()), "flat")


@pytest.mark.parametrize("angles,magnifications", [
    ([], []),
    ([0, 90, 180, 270, 360, -90, -360, -450, 1080], [1] * 9),
    ([0, 37, -37, 45, 90, 180, 270, 360, -450], [2, 1, 1.25, 0.5, 1.25, -1, 0, 2, 1]),
    ([np.nextafter(0.0, -1.0), np.nextafter(90.0, 0.0),
      np.nextafter(-90.0, -180.0), np.nextafter(360.0, 720.0)], [1] * 4),
])
@pytest.mark.parametrize("mirror_dtype", [bool, np.uint8])
def test_native_variant_matrix_matches_preserved_builder(request, angles, magnifications, mirror_dtype):
    """Exact compact coefficients and sorted metadata match the old whole-column body."""
    # Read-only strided inputs exercise buffer transport, not just contiguous arrays.
    angle = np.repeat(np.asarray(angles, dtype=np.float64), 2)[::2]
    mag = np.repeat(np.asarray(magnifications, dtype=np.float64), 2)[::2]
    mirror = (np.arange(len(angle)) % 2).astype(mirror_dtype)
    for column in (angle, mag, mirror):
        column.setflags(write=False)
    columns = {"angle": angle, "mag": mag, "mirror": mirror}
    actual = native.port_p1_variant_matrix(columns)
    for name in actual:
        assert np.asarray(actual[name]).flags.c_contiguous
    # the frozen answer is compute.transform.build_variant_matrix's columns:
    # names, dtypes and exact values (floats by their bit patterns)
    got = {name: [str(np.asarray(value).dtype), np.asarray(value).tobytes().hex()]
           for name, value in actual.items()}
    assert _matches(request, got)


@pytest.mark.parametrize("column", ["angle", "mag", "mirror"])
def test_native_variant_matrix_rejects_unequal_columns(column):
    """Malformed variant tables fail before native gather reads any row."""
    columns = {"angle": [0, 90], "mag": [1, 1], "mirror": [0, 1]}
    columns[column] = columns[column][:-1]
    with pytest.raises(ValueError, match="differ in length"):
        native.port_p1_variant_matrix(columns)


@pytest.mark.parametrize("deep", [False, True])
def test_corner_matrix_preparation_bypasses_preserved_builder(request, tmp_path, monkeypatch, deep):
    """Layout open and cold deep plans build matrices without entering the old body."""
    from davinci._command_bodies.builders import PolygonBuildMixin

    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.99)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved corner or matrix preparation executed")

    monkeypatch.setattr(PolygonBuildMixin, "corners", forbidden)
    source = _layer(tmp_path, deep)
    before = cpproute.route_counts()
    actual = source.corners(-135, 90)
    after = cpproute.route_counts()
    assert after["cpp"].get("corners", 0) > before["cpp"].get("corners", 0)
    assert after["fallback"].get("corners", 0) == before["fallback"].get("corners", 0)
    assert _matches(request, _canonical(actual.flatten().row_vertices()))


@pytest.mark.parametrize("width", [32, 64])
def test_native_constructor_retains_views_unless_copy_is_requested(tmp_path, width):
    """Facade adoption shares native buffers; an explicit copy owns distinct rows."""
    x, y, sizes = native.port_p1_rings(
        ([0, 0, 10, 10], [0, 10, 10, 0], [4]), width=width)
    adopted = davinci.Layer.from_vertices(1, 0, x, y, sizes)
    copied = davinci.Layer.from_vertices(1, 0, x, y, sizes, copy=True)
    assert np.shares_memory(adopted.x, x)
    assert np.shares_memory(adopted.y, y)
    assert not np.shares_memory(copied.x, x)
    assert not np.shares_memory(copied.y, y)
    x[0] = 123
    assert adopted.x[0] == 123
    assert copied.x[0] == 0
