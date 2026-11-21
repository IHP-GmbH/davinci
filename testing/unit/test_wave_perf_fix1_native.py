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
"""Prepared ring and polygon selections preserve answers and scale by input."""


import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci import _kernel as core
from davinci.settings import settings


@pytest.fixture(autouse=True)
def native_settings(monkeypatch):
    """Keep every public command on its native single-thread host route."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "max_threads", 1)


def _stream(rings, dtype):
    """Export independent oracle rings at either supported coordinate width."""
    return (np.array([p.x for ring in rings for p in ring.each_point_hull()], dtype=dtype),
            np.array([p.y for ring in rings for p in ring.each_point_hull()], dtype=dtype),
            np.array([ring.num_points_hull() for ring in rings], dtype=np.int64))


def _region(columns):
    """Reconstruct an oracle region, including keyhole cuts."""
    x, y, sizes = columns
    out, start = db.Region(), 0
    for size in sizes:
        stop = start + int(size)
        out.insert(db.Polygon([db.Point(int(a), int(b)) for a, b in zip(x[start:stop], y[start:stop])]))
        start = stop
    return out.merged()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("geometry,perimeter", [(True, True), (True, False), (False, True), (False, False)])
def test_net_geometry_holes_overlaps_empty_nets_and_widths(dtype, geometry, perimeter):
    """Each net has the oracle's exact support, area and boundary."""
    shell = db.Polygon(db.Box(-20, -20, 40, 40))
    shell.insert_hole(db.Box(0, 0, 20, 20))
    rings = [shell.resolved_holes(), db.Polygon(db.Box(30, -20, 50, 40)),
             db.Polygon(db.Box(0, 0, 10, 10))]
    labels = np.array([2, 2, 0], dtype=np.int64)
    got, nets, area, boundary = core.port_p5_net_geometry(
        *_stream(rings, dtype), labels, 5, geometry=geometry, perimeter=perimeter, threads=1)
    for net in range(5):
        expected = db.Region([p for p, label in zip(rings, labels) if label == net]).merged()
        assert area[net] == expected.area()
        assert boundary[net] == (expected.perimeter() if perimeter else 0)
        if geometry:
            start, selected = 0, db.Region()
            for size, label in zip(got[2], nets):
                stop = start + int(size)
                if label == net:
                    selected += _region((got[0][start:stop], got[1][start:stop], [size]))
                start = stop
            assert (selected ^ expected).is_empty()
    if not geometry:
        assert all(len(column) == 0 for column in got) and len(nets) == 0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("deep", [False, True])
def test_placed_net_geometry_runs_cpp_and_matches_oracle(tmp_path, monkeypatch, dtype, deep):
    """Nested rotations, mirrors and arrays feed the compiled net walk."""
    from test_port_p3_continuation import design

    path = design(tmp_path, deep)
    layout = db.Layout()
    layout.read(path)
    expected = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0))).merged()
    layer = davinci.Layout(path).read_layer(1)
    sizes, x, y = layer._flatten_compose(layer._flatten_plan())[:3]
    called, original = [], core.port_p5_net_geometry

    def checked(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_net_geometry", checked)
    got = core.port_p5_net_geometry(np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype),
                                    np.asarray(sizes), np.zeros(len(sizes), dtype=np.int64), 1, threads=1)
    assert called == [True]
    assert got[2].tolist() == [expected.area()]
    assert got[3].tolist() == [expected.perimeter()]
    assert (_region(got[0]) ^ expected).is_empty()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_polygon_selection_and_contributors_keep_holes_and_order(dtype):
    """Sparse selections deduplicate rows and contributor maxima match exact hits."""
    from davinci.props import Props

    shell = db.Polygon(db.Box(0, 0, 40, 40))
    shell.insert_hole(db.Box(10, 10, 30, 30))
    rings = [shell.resolved_holes(), db.Polygon(db.Box(100, 0, 120, 20)),
             db.Polygon(db.Box(120, 0, 140, 20)), db.Polygon(db.Box(15, 15, 20, 20))]
    source = core.Region.from_rings(0, *_stream(rings, dtype), merge=False)
    merged = core.Region.from_rings(0, *_stream(rings, dtype), merge=True)
    selected = source.select([2, 0, 2])
    assert selected.count() == 2
    assert (_region(selected.rings()) ^ db.Region([rings[0], rings[2]])).is_empty()
    props = Props(4)
    props.put("weight", np.array([1, 2, 4, 8]))
    got = core.port_p2_merged_properties(source, merged, props)
    expected = []
    for result in _region(merged.rings()).each():
        expected.append(max(value for value, ring in zip([1, 2, 4, 8], rings)
                            if not db.Region(ring).interacting(db.Region(result)).is_empty()))
    assert sorted(got.as_dict()["weight"]) == sorted(expected)
    assert source.select([]).count() == 0
    with pytest.raises((IndexError, RuntimeError)):
        source.select([4])


def _counted_geometry(n, groups=False):
    """Count the ring sizes the ring-offset prefix reads in one native call over ``n`` single-ring groups.

    Returns
    -------
    int
        The ring sizes ``ring_starts`` read during the call.
    """
    ids = np.arange(n, dtype=np.int64)
    x = (ids[:, None]*20 + np.array([0, 0, 10, 10])).ravel()
    y, sizes = np.tile([0, 10, 10, 0], n), np.full(n, 4, dtype=np.int64)
    before = core.port_p5_ring_starts_read()
    if groups:
        answer = core.port_p5_merge_groups(x, y, sizes, ids, ids, [0]*n, [0], threads=1)
        assert len(answer["sizes"]) == n
    else:
        answer = core.port_p5_net_geometry(x, y, sizes, ids, n, threads=1)
        assert len(answer[2]) == n
    return core.port_p5_ring_starts_read() - before


@pytest.mark.parametrize("n", [10000, 100000])
@pytest.mark.parametrize("groups", [False, True])
def test_prepared_ring_walk_has_no_per_group_layer_scan(groups, n):
    """The whole layer's ring offsets are read a few times per call, never once per group or net.

    Counted, not timed (a wall-clock ratio crossed its bound under load): a
    prefix rebuilt per group would read n x n ring sizes; a shared one reads
    a small multiple of n, at both sizes.
    """
    assert _counted_geometry(n, groups) <= 8 * n


def _chain(n):
    """Number ancestors after descendants to expose full-table rescans."""
    hierarchy = {"cell_count": n, "tops": [n-1],
                 "s_parent": np.arange(n-1, 0, -1), "s_child": np.arange(n-2, -1, -1),
                 "s_code": np.full(n-1, 4), "s_x": np.zeros(n-1, dtype=np.int64), "s_y": np.zeros(n-1, dtype=np.int64)}
    names = ("a_parent", "a_child", "a_code", "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")
    hierarchy.update({name: [] for name in names})
    return hierarchy


def test_changed_cell_parities_propagate_through_reversed_chain():
    """Both mirror states reach a shared descendant regardless of cell order."""
    hierarchy = _chain(17)
    np.testing.assert_array_equal(core.port_p1_parity(hierarchy, np.arange(17)), np.arange(17) % 2)
    hierarchy["s_parent"] = list(hierarchy["s_parent"]) + [16]
    hierarchy["s_child"] = list(hierarchy["s_child"]) + [0]
    hierarchy["s_code"] = list(hierarchy["s_code"]) + [4]
    hierarchy["s_x"] = list(hierarchy["s_x"]) + [0]
    hierarchy["s_y"] = list(hierarchy["s_y"]) + [0]
    with pytest.raises(ValueError, match="mirrored AND unmirrored"):
        core.port_p1_parity(hierarchy, [0])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("raw", [False, True])
def test_vertex_checks_preserve_directed_corners_and_grid_points(dtype, raw):
    """Removing the input copy leaves grid points and directed corners exact."""
    from davinci._port_p3_cmds import corner_bound

    rings = [db.Polygon(db.Box(1, 1, 41, 41)), db.Polygon(db.Box(101, 1, 121, 31))]
    region = core.Region.from_rings(0, *_stream(rings, dtype), merge=False)
    expected = db.Region(rings)
    expected.merged_semantics = not raw
    if raw:
        first, second = core.port_p3_corners(region, corner_bound(87), corner_bound(181), raw=True)
    else:
        first, second = core.port_p3_merged_corners(region, 87, 181)
    actual = sorted(tuple(a)+tuple(b) for a, b in zip(first.tolist(), second.tolist()))
    want = sorted((p.first.x1, p.first.y1, p.first.x2, p.first.y2,
                   p.second.x1, p.second.y1, p.second.x2, p.second.y2)
                  for p in expected.corners_edge_pairs(-93, 1).each())
    assert actual == want
    points = core.port_p3_grid(region, 5, 5, raw=raw)
    assert np.asarray(points).shape == (8, 4)
    assert sorted(map(tuple, np.asarray(points).reshape(-1, 4))) == sorted(
        (p.x, p.y, p.x, p.y) for ring in rings for p in ring.each_point_hull())


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("overlap", [2, 3])
def test_counted_merge_keeps_independent_components_and_source_order(dtype, overlap):
    """Disconnected coverage strata agree with the independent region oracle."""
    rings = [db.Polygon(db.Box(dx+x, 0, dx+x+20, 20))
             for dx in (0, 100, 200) for x in (0, 10)]
    source = core.Region.from_rings(0, *_stream(rings, dtype), merge=False)
    expected = db.Region(rings)
    expected.merge(False, overlap)
    actual = core.port_p2_merge(source, overlap)
    assert (_region(actual.rings()) ^ expected).is_empty()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("operation", ["and", "not", "or", "xor"])
def test_raw_boolean_spatial_selection_keeps_far_and_holed_rows(dtype, operation):
    """An indexed argument contributes exactly the same material per raw source."""
    shell = db.Polygon(db.Box(0, 0, 40, 40))
    shell.insert_hole(db.Box(10, 10, 30, 30))
    rings = [shell.resolved_holes(), db.Polygon(db.Box(100, 0, 140, 40))]
    partners = [db.Polygon(db.Box(20, -10, 45, 50)), db.Polygon(db.Box(1000, 0, 1020, 20))]
    a = core.Region.from_rings(0, *_stream(rings, dtype), merge=False)
    b = core.Region.from_rings(0, *_stream(partners, dtype), merge=False)
    expected_a, expected_b = db.Region(rings), db.Region(partners)
    expected = {"and": lambda: expected_a & expected_b, "not": lambda: expected_a - expected_b,
                "or": lambda: expected_a | expected_b, "xor": lambda: expected_a ^ expected_b}[operation]()
    actual = core.port_p2_source_boolean(a, b, operation)
    assert (_region(actual.rings()) ^ expected).is_empty()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_consuming_join_keeps_duplicate_operand_until_its_last_use(dtype):
    """Counting future uses preserves duplicates and empties their source once."""
    ring = db.Polygon(db.Box(0, 0, 20, 20))
    source = core.Region.from_rings(0, *_stream([ring], dtype), merge=False)
    answer = source.join_consumed(source)
    assert answer.count() == 2
    assert source.count() == 0
    assert (_region(answer.rings()) ^ db.Region(ring)).is_empty()


def _counted_vertex_checks(n):
    """Count the global unions the checks run on already merged, separate contours.

    Returns
    -------
    tuple
        ``(unions, input_paths)`` the merge normalisation ran during three
        rounds of both checks over one merged region of ``n`` outlines.
    """
    ids = np.arange(n, dtype=np.int64)
    x = (ids[:, None]*20 + np.array([0, 0, 10, 10])).ravel()
    region = core.Region.from_rings(0, x, np.tile([0, 10, 10, 0], n), np.full(n, 4), merge=True)
    unions, paths = core.port_merge_normalize_counts()
    for _ in range(3):
        assert len(core.port_p3_merged_corners(region, 0, 87)[0]) == 0
        assert len(core.port_p3_grid(region, 5, 5)) == 0
    after = core.port_merge_normalize_counts()
    return after[0] - unions, after[1] - paths


@pytest.mark.parametrize("n", [2000, 20000])
def test_merged_separate_outlines_do_not_repeat_the_global_union(n):
    """The checks read a merged layer in place: at most one global union per region, never one per call.

    Counted, not timed (a wall-clock ratio of sub-millisecond runs crossed
    its bound under load): six calls over one merged region of ``n``
    outlines run the merge normalisation at most once, over at most its
    ``n`` paths, at both sizes.
    """
    unions, paths = _counted_vertex_checks(n)
    assert unions <= 1
    assert paths <= n


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("shape", ["apart", "point", "hole", "boxes_overlap"])
def test_prepared_outlines_equal_the_required_union_and_keep_owner(dtype, shape):
    """A merged region is read as it is: contacts, holes and ambiguous boxes equal a fresh union."""
    shell = db.Polygon(db.Box(1, 1, 41, 41))
    if shape == "hole":
        shell.insert_hole(db.Box(11, 11, 31, 31))
    rings = [shell.resolved_holes()]
    rings.append(db.Polygon(db.Box(41, 41, 61, 61) if shape == "point" else db.Box(101, 1, 121, 21)))
    if shape == "boxes_overlap":
        rings = [db.Polygon([db.Point(0, 0), db.Point(0, 20), db.Point(20, 0)]),
                 db.Polygon([db.Point(30, 30), db.Point(30, 10), db.Point(10, 30)])]
    region = core.Region.from_rings(0, *_stream(rings, dtype), merge=True)
    # Joining duplicate copies clears the merged flag and forces the original
    # union path over exactly the same contours, without introducing keyhole cuts.
    required_union = region.boolean(region, "join")
    before = tuple(np.array(c, copy=True) for c in region.rings())
    got = core.port_p3_merged_corners(region, 0, 181)
    expected = core.port_p3_merged_corners(required_union, 0, 181)
    assert sorted(tuple(a)+tuple(b) for a, b in zip(*got)) == sorted(
        tuple(a)+tuple(b) for a, b in zip(*expected))
    assert sorted(map(tuple, core.port_p3_grid(region, 5, 5))) == sorted(
        map(tuple, core.port_p3_grid(required_union, 5, 5)))
    for actual, original in zip(region.rings(), before):
        np.testing.assert_array_equal(actual, original)
