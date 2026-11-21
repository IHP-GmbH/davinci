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
"""Side-aware halo maps and general-transform group lifts use native columns.

The 1.2.0 bodies' answers on these inputs (halo maps, group lifts, group
merges, the unreachable-member message) are frozen in
``data/frozen/test_port_p5_round3.json`` (see ``_frozen``).
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from _frozen import Frozen
from _interactions130 import recorded_interactions  # noqa: F401
from davinci import _kernel as core
from davinci.settings import settings

FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99)


def _box(x, y, w=10, h=10):
    return [(x, y), (x, y+h), (x+w, y+h), (x+w, y)]


def _stream(rings, dtype=np.int64):
    return (np.array([x for ring in rings for x, _ in ring], dtype=dtype),
            np.array([y for ring in rings for _, y in ring], dtype=dtype),
            np.array([len(ring) for ring in rings], dtype=np.int64))


def _hier():
    out = {name: [] for name in (
        "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
        "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")}
    return dict(out, cell_count=1, tops=[0])


@pytest.mark.parametrize("count", [0, 1, 7, 70])
@pytest.mark.parametrize("halo", [0, 1, 9, 10, 35])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_side_map_is_the_whole_column_box_oracle(count, halo, dtype):
    boxes = [(i*13, (i % 3)*10, i*13+10, (i % 3)*10+10) for i in range(count)]
    x, y, sizes = _stream([_box(a, b) for a, b, _c, _d in boxes], dtype)
    side = np.arange(count) % 2
    got = core.port_p5_interaction_map(
        _hier(), dict(x=x, y=y, sizes=sizes, cell=[0]*count),
        0, halo, threads=1, side=side)
    want = set()
    for i, a in enumerate(boxes):
        for j in range(i+1, count):
            b = boxes[j]
            distance = halo if side[i] != side[j] else 0
            if max(a[0], b[0])-min(a[2], b[2]) <= distance and max(a[1], b[1])-min(a[3], b[3]) <= distance:
                want.add((i, j))
    assert set(zip(*got[0])) == want
    assert got[2]["ptr"].tolist() == list(range(len(want)+1))
    assert len(got[1][0]) == 0


def _map_file(tmp_path, deep, kind="regular", overlap=False, rectilinear=False):
    import _gdsgen as g

    shape = g.boundary(1, 0, _box(0, 0, 20, 20))
    shape += g.boundary(1, 0, _box(27, 0, 20, 20))
    third = _box(50, 0, 20, 20) if rectilinear else [(50, 0), (50, 20), (61, 14), (70, 0)]
    shape += g.boundary(1, 0, third)
    cells = g.structure("LEAF" if deep else "TOP", shape)
    if deep:
        angle, mag = {"regular": (90, 1), "skew": (37, 1), "mag": (90, 2)}[kind]
        cells += g.structure("MID", g.sref("LEAF", 3, -7, angle=angle, mag=mag, reflect=True))
        pitch_x, pitch_y = (15, 35) if overlap else (100, 100)
        cells += g.structure("UP", g.aref("MID", 0, 0, 2, 2, pitch_x, pitch_y))
        refs = b"".join(g.sref("UP", i*1000, 0, angle=(i % 4)*90, reflect=bool(i % 2)) for i in range(8))
        cells += g.structure("TOP", refs)
    path = tmp_path / "side.gds"
    path.write_bytes(g.library(cells))
    return str(path)


def _pairs(table):
    return set(zip(table.pid_1.tolist(), table.pid_2.tolist()))


def _lattice(table):
    return set(zip(*(getattr(table, name).tolist() for name in
                     ("pid_1", "pid_2", "aref", "dcol", "drow", "cell"))))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("halo", [0, 5, 7, 25])
def test_public_side_maps_equal_the_old_body_and_bypass_its_walk(request, tmp_path, monkeypatch, deep, halo):
    path = _map_file(tmp_path, deep)
    new = davinci.Layout(path).read_layer(1)
    side = np.arange(new.size) % 2
    ia, lat = new._two_layer_halo_map(halo, side)
    assert _matches(request, (_pairs(ia), _lattice(lat)))
    assert new._halo_map is None and new._interactions is None


@pytest.mark.parametrize("deep", [False, True])
def test_side_map_uses_the_raw_touch_tier_for_same_side_rows(tmp_path, monkeypatch, deep):
    path = _map_file(tmp_path, deep)
    layer = davinci.Layout(path).read_layer(1)
    zeros = np.zeros(layer.size, dtype=np.int64)
    assert not _pairs(layer._two_layer_halo_map(20, zeros)[0])
    cross = np.arange(layer.size) % 2
    assert _pairs(layer._two_layer_halo_map(20, cross)[0])


def test_side_map_keeps_magnification_refusal(tmp_path, monkeypatch):
    path = _map_file(tmp_path, True, "mag")
    layer = davinci.Layout(path).read_layer(1)
    with pytest.raises(NotImplementedError, match="magnified"):
        layer._two_layer_halo_map(20, [0]*layer.size)


@pytest.mark.parametrize("side,message", [([0], "length"), ([0, 2], "zero or one")])
def test_side_columns_are_validated_before_native_search(side, message):
    x, y, sizes = _stream([_box(0, 0), _box(11, 0)])
    with pytest.raises(ValueError, match=message):
        core.port_p5_interaction_map(_hier(), dict(x=x, y=y, sizes=sizes, cell=[0, 0]), 0, 20, side=side)


def _group_file(tmp_path, deep, angle, mag, sloped=True):
    import _gdsgen as g

    rings = [_box(-11, -7, 23, 19), [(40, 0), (40, 30), (57, 23), (70, 0)]]
    if not sloped:
        rings[1] = _box(40, 0, 30, 30)
    leaf = b"".join(g.boundary(1, 0, ring) for ring in rings)
    cells = g.structure("LEAF" if deep else "TOP", leaf)
    if deep:
        cells += g.structure("MID", g.sref("LEAF", 7, -3, angle=angle, mag=mag, reflect=True))
        cells += g.structure("UP", g.sref("MID", 31, 17, reflect=True, angle=45 if sloped else 90))
        refs = b"".join(g.sref("UP", i*1000, -100, angle=90*(i % 4), reflect=bool(i % 2)) for i in range(8))
        refs += g.aref("UP", 10000, 0, 2, 2, 100, 100)
        refs += g.boundary(1, 0, _box(-200, -200, 11000, 1000))
        cells += g.structure("TOP", refs)
    path = tmp_path / "groups.gds"
    path.write_bytes(g.library(cells))
    return str(path)


@pytest.mark.parametrize("angle,mag", [(0, 1), (45, 1), (37, .75), (90, 2), (30, 1.25)])
@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_native_group_lift_is_the_old_whole_stream(request, tmp_path, monkeypatch, deep, angle, mag, dtype):
    from davinci.placement import host_plan

    path = _group_file(tmp_path, deep, angle, mag)
    layer = davinci.Layout(path).read_layer(1)
    groups = np.zeros(layer.size, dtype=np.int64)
    plan = host_plan(layer._layout)
    top = int(plan["top"])
    x, y, sizes, _offsets = layer._host_row_vertices()
    got = core.port_p5_lift_groups(plan, x.astype(dtype), y.astype(dtype), sizes,
                                   layer.polygon_array.cell_trans_id, groups, [top], threads=1)
    # the frozen answer is the old whole-stream lift: x, y, sizes and pid
    assert _matches(request, [column.tolist() for column in got[:4]])
    assert got[0].dtype == dtype


def _result_rows(result):
    start = 0
    rows = []
    for size, group, variant in zip(result["sizes"], result["group"], result["cell_trans_id"]):
        points = list(zip(result["x"][start:start+size].tolist(), result["y"][start:start+size].tolist()))
        start += size
        # Geometry is compared as exact rings, including winding and holes.
        ring = min(tuple(points[k:]+points[:k]) for k in range(len(points)))
        rows.append((int(group), int(variant), ring))
    return sorted(rows)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("overlap", [1, 2, 3])
@pytest.mark.parametrize("select", [None, [], [0]])
def test_public_group_merge_uses_cpp_lift_after_magnified_map(request, tmp_path, monkeypatch, deep, overlap, select):
    from davinci.placement import host_plan

    path = _group_file(tmp_path, deep, 90, 2, sloped=False)
    new = davinci.Layout(path).read_layer(1)
    # Only the general map is still retained; the lift is the native one.
    new.find_polygon_interactions()
    native_calls = []
    real = core.port_p5_lift_groups

    def called(*args, **kwargs):
        native_calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_lift_groups", called)
    got = new.merge_interaction_groups(select=select, overlap=overlap)
    assert native_calls == [True]
    assert _matches(request, _result_rows(got))
    if overlap == 1 and select is None:
        # All geometry in this scene resolves in TOP. Compare independently
        # with the layout module's flat-region oracle, allowing its rounding
        # only on the flat form (the retained general map composes locally).
        if not deep:
            db = kdb.Layout()
            db.read(path)
            expected = kdb.Region(db.top_cell().begin_shapes_rec(db.layer(1, 0)))
            region = kdb.Region()
            for _group, _variant, points in _result_rows(got):
                region.insert(kdb.Polygon([kdb.Point(*point) for point in points]))
            assert (region ^ expected).is_empty()
    assert host_plan(new._layout)["n_cells"] == (4 if deep else 1)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("extreme", [False, True])
def test_lift_preserves_holes_curves_and_coordinate_width(request, tmp_path, monkeypatch, dtype, extreme):
    from davinci.placement import host_plan

    path = _group_file(tmp_path, True, 90 if extreme else 37, 1 if extreme else .75)
    source = davinci.Layout(path).read_layer(1)
    native_plan = host_plan(source._layout)
    hole = [(-20, -20), (-20, 20), (20, 20), (20, -20), (-20, -20),
            (-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10), (-20, -20)]
    curve = [(int(round(100+40*np.cos(a))), int(round(100+40*np.sin(a))))
             for a in np.linspace(0, 2*np.pi, 48, endpoint=False)]
    rings = [hole, curve, [(0, 0)], [(-7, -5), (17, 23), (23, -11)]]
    x, y, sizes = _stream(rings, dtype)
    if extreme:
        x = (x.astype(np.uint64) + np.uint64(2**31-24)).astype(dtype)
        y = (y.astype(np.uint64) + np.uint64(2**31-32)).astype(dtype)
    variant = np.full(len(sizes), source.polygon_array.cell_trans_id[0], dtype=np.int64)
    top = int(native_plan["top"])
    group = np.zeros(len(sizes), dtype=np.int64)
    got = core.port_p5_lift_groups(native_plan, x, y, sizes, variant, group, [top], threads=1)
    # the frozen answer is the old lift's x, y, sizes and pid at this width
    assert _matches(request, [column.tolist() for column in got[:4]])


def test_native_lift_keeps_unreachable_member_error_and_does_not_lift_empty_selection(request, tmp_path):
    from davinci.placement import host_plan

    layer = davinci.Layout(_group_file(tmp_path, True, 37, .75)).read_layer(1)
    plan = dict(host_plan(layer._layout))
    for key, value in list(plan.items()):
        if key.startswith(("s_", "a_")):
            plan[key] = value[:0]
    x, y, sizes, _offsets = layer._host_row_vertices()
    groups, top = np.zeros(layer.size, dtype=np.int64), [plan["top"]]
    with pytest.raises(RuntimeError) as actual:
        core.port_p5_lift_groups(plan, x, y, sizes, layer.polygon_array.cell_trans_id, groups, top)
    # the frozen message is the old lift's own
    assert _matches(request, str(actual.value))
    got = core.port_p5_lift_groups(plan, x, y, sizes, layer.polygon_array.cell_trans_id, groups, top, selected=[])
    assert all(len(column) == 0 for column in got)


@pytest.mark.parametrize("deep", [False, True])
def test_side_maps_and_group_lifts_need_no_tensor_import(tmp_path, deep):
    import os
    import subprocess
    import sys

    path = _map_file(tmp_path, deep, rectilinear=True)
    code = """
import builtins, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('legacy import: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
import numpy as np
import davinci
from davinci.settings import settings
settings.threads = 1
settings.flat_ratio_force_flattening = .99
layer = davinci.Layout(sys.argv[1]).read_layer(1)
ia, lat = layer._two_layer_halo_map(20, np.arange(layer.size) % 2)
assert ia.size > 0
assert len(layer.merge_interaction_groups()['sizes']) > 0
"""
    subprocess.run([sys.executable, "-c", code, path], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))


@pytest.mark.parametrize("halo", [1, 7, 25])
def test_side_map_on_overlapping_deep_arrays_is_the_flat_box_contract(tmp_path, monkeypatch, halo):
    from test_lazy_merge import _images
    path = _map_file(tmp_path, True, overlap=True)
    layout = davinci.Layout(path)
    layer = layout.read_layer(1)
    source, x, y, sizes = _images(layout, layer)
    starts = np.r_[0, np.cumsum(sizes)]
    boxes = [(int(x[a:b].min()), int(y[a:b].min()), int(x[a:b].max()), int(y[a:b].max()))
             for a, b in zip(starts[:-1], starts[1:])]
    side = np.arange(layer.size) % 2
    expected = set()
    for i, a in enumerate(boxes):
        for j in range(i+1, len(boxes)):
            if source[i] == source[j]:
                continue
            b = boxes[j]
            distance = halo if side[source[i]] != side[source[j]] else 0
            if max(a[0], b[0])-min(a[2], b[2]) <= distance and max(a[1], b[1])-min(a[3], b[3]) <= distance:
                expected.add(tuple(sorted((source[i], source[j]))))
    ia, lat = layer._two_layer_halo_map(halo, side)
    assert _pairs(ia) == expected
    assert lat.size > 0


def _group_regions(result):
    """Read native or reference geometry by its resolution-frame key."""
    regions = {}
    for group, variant, ring in _result_rows(result):
        key = (group, variant)
        regions.setdefault(key, kdb.Region()).insert(kdb.Polygon([
            kdb.Point(int(x), int(y)) for x, y in ring]))
    return {key: value.merged() for key, value in regions.items()}


def _group_geometry_oracle(layer, overlap):
    """Union lifted source rings with the independent geometry oracle."""
    from davinci.placement import host_plan

    groups = layer.find_interaction_groups()
    plan = host_plan(layer._layout)
    x, y, sizes, _offsets = layer._host_row_vertices()
    x, y, sizes, pid = core.port_p5_lift_groups(
        plan, x, y, sizes, layer.polygon_array.cell_trans_id,
        groups["group_of"], groups["top_cell"], None, threads=1)
    regions = {}
    start = 0
    for size, source in zip(sizes, pid):
        group = int(groups["group_of"][int(source)])
        key = (group, int(plan["ident"][int(groups["top_cell"][group])]))
        stop = start + int(size)
        regions.setdefault(key, kdb.Region()).insert(kdb.Polygon([
            kdb.Point(int(px), int(py)) for px, py in zip(x[start:stop], y[start:stop])]))
        start = stop
    return {key: region.merged(False, overlap) for key, region in regions.items()
            if not region.merged(False, overlap).is_empty()}


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("overlap", [1, 2, 3])
def test_general_group_union_preserves_holes_curves_and_sloped_contours(request, tmp_path, monkeypatch, deep, overlap):
    db = kdb.Layout()
    db.dbu = .001
    index = db.layer(1, 0)
    leaf = db.create_cell("LEAF" if deep else "TOP")
    hole = kdb.Polygon(kdb.Box(-100, -100, 100, 100))
    hole.insert_hole(kdb.Box(-50, -50, 50, 50))
    leaf.shapes(index).insert(hole)
    curve = [kdb.Point(int(round(300+90*np.cos(a))), int(round(90*np.sin(a))))
             for a in np.linspace(0, 2*np.pi, 48, endpoint=False)]
    leaf.shapes(index).insert(kdb.Polygon(curve))
    leaf.shapes(index).insert(kdb.Polygon([kdb.Point(20, 20), kdb.Point(200, 70), kdb.Point(90, -80)]))
    if deep:
        mid, up, top = (db.create_cell(name) for name in ("MID", "UP", "TOP"))
        mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(.75, 37, True, 7, -3)))
        up.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(1, 270, True, 31, 17)))
        top.insert(kdb.CellInstArray(up.cell_index(), kdb.Trans()))
        top.insert(kdb.CellInstArray(up.cell_index(), kdb.Trans(1200, 0),
                                     kdb.Vector(120, 0), kdb.Vector(0, 120), 2, 2))
        top.shapes(index).insert(kdb.Box(-200, -100, 1600, 40))
    path = str(tmp_path / "contours.gds")
    db.write(path)
    layer = davinci.Layout(path).read_layer(1)
    got = layer.merge_interaction_groups(overlap=overlap)
    actual, expected = _group_regions(got), _group_geometry_oracle(layer, overlap)
    assert actual.keys() == expected.keys()
    for key in actual:
        difference = actual[key] ^ expected[key]
        # A counted sweep rounds each crossing of the sloped contours onto the
        # grid once; the correctness gate opens a difference by 1 dbu.
        assert (difference.sized(-1) if overlap > 1 else difference).is_empty()
    if not deep and overlap == 1:
        # the frozen answer is release 1.2.0's group merge (unchanged at overlap 1)
        assert _matches(request, _result_rows(got))
