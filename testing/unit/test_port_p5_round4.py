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
"""Operand-retained maps preserve the reference columns without its walk.

The 1.2.0 bodies' answers on these inputs (the retained maps' columns,
the flat union streams, the group merges) are frozen in
``data/frozen/test_port_p5_round4.json`` (see ``_frozen``).
"""

import os
import subprocess
import sys

import klayout.db as kdb
import numpy as np
import pytest

import _gdsgen as g
import davinci
from _frozen import Frozen, comparable
from davinci import _kernel as core
from davinci.settings import settings

FROZEN = Frozen(__file__)


def _frozen_answer(request, got, suffix=""):
    """The preserved body's frozen answer, after checking ``got`` against it.

    Returns
    -------
    object
        The frozen answer in comparable form, for further comparisons.
    """
    got, want = FROZEN.expect(request, got, suffix)
    assert got == want
    return want


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99)


def _box(x, y, w=20, h=20, layer=1):
    return g.boundary(layer, 0, [(x, y), (x, y+h), (x+w, y+h), (x+w, y)])


def _file(tmp_path, angle=37, mag=1, array=True, turn=90, mirror=True, shape="boxes"):
    leaf = _box(0, 0) + _box(27, 0) + _box(50, 0)
    if shape == "slope":
        leaf = g.boundary(1, 0, [(0, 0), (0, 20), (17, 13), (20, 0)]) + _box(27, 0)
    elif shape == "empty":
        leaf = _box(0, 0, layer=9)
    elif shape == "single":
        leaf = _box(0, 0)
    cells = g.structure("LEAF", leaf) + g.structure("FOREIGN", _box(0, 0, layer=9))
    cells += g.structure("MID", g.sref("LEAF", 3, -7, angle=turn, reflect=mirror))
    # The foreign array precedes the live one in the plan, so retained
    # and original lattice ids differ. A nearby foreign branch must be ignored.
    foreign = (g.aref("FOREIGN", 0, 0, 2, 2, 100, 100, angle=angle, mag=mag)
               if array else g.sref("FOREIGN", 0, 0, angle=angle, mag=mag))
    cells += g.structure("UP", foreign + g.aref("MID", 0, 0, 2, 2, 100, 100))
    refs = b"".join(
        g.sref("UP", i*1000, 0, angle=(i % 4)*90, reflect=bool(i % 2)) for i in range(8))
    cells += g.structure("TOP", refs)
    path = tmp_path / "retained.gds"
    path.write_bytes(g.library(cells))
    return str(path)


def _pairs(table):
    return tuple(zip(table.pid_1.tolist(), table.pid_2.tolist()))


def _lattice(table):
    return tuple(zip(*(getattr(table, name).tolist() for name in
                       ("pid_1", "pid_2", "aref", "dcol", "drow", "cell"))))


def _frames(frames):
    columns = {key: value.tolist() for key, value in frames.items()}
    columns["angle_bits"] = np.asarray(frames["angle"]).view(np.int64).tolist()
    return columns


def _map(layer, halo):
    pair = layer.find_polygon_interactions(halo=halo)
    if halo:
        _distance, pair, lattice, frames = layer._halo_map
    else:
        lattice, frames = layer.lattice_interactions_array, layer._pair_frames
    return _pairs(pair), _lattice(lattice), _frames(frames)


@pytest.mark.parametrize("angle,mag,array", [(37, 1, False), (45, 1, True), (90, 2, False), (270, .75, True)])
@pytest.mark.parametrize("halo", [0, 5, 7, 25])
@pytest.mark.parametrize("turn,mirror", [(turn, mirror) for turn in (0, 90, 180, 270) for mirror in (False, True)])
def test_retained_map_equals_all_reference_columns(request, tmp_path, monkeypatch, angle, mag, array, halo, turn,
                                                   mirror):
    path = _file(tmp_path, angle, mag, array, turn, mirror)
    called, real = [], core.port_p5_retained_interaction_map

    def native(*args, **kwargs):
        called.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_retained_interaction_map", native)
    layer = davinci.Layout(path).read_layer(1)
    want = _frozen_answer(request, _map(layer, halo))
    assert called == [True]
    if halo:
        assert layer._interactions is None and layer._lattice is None
        assert comparable(_map(layer, max(1, halo-1))) == want
        assert called == [True]


@pytest.mark.parametrize("shape", ["empty", "single", "slope"])
@pytest.mark.parametrize("halo", [0, 1, 25])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_retained_map_handles_empty_single_and_sloped_rows(request, tmp_path, monkeypatch, shape, halo, dtype):
    from davinci.placement import host_plan

    path = _file(tmp_path, shape=shape)
    layer = davinci.Layout(path).read_layer(1)
    x, y, sizes, _offsets = layer._host_row_vertices()
    got = core.port_p5_retained_interaction_map(
        host_plan(layer._layout), x.astype(dtype), y.astype(dtype), sizes,
        layer.polygon_array.cell_trans_id, halo, threads=1, original_array_ids=not halo)
    pairs, lattice, frames = got
    # the frozen answer is release 1.2.0's own map of the same layer
    _frozen_answer(request, (tuple(zip(*pairs)), tuple(zip(*lattice)), _frames(frames)))
    assert frames["dx"].dtype == dtype


@pytest.mark.parametrize("halo", [0, 5, 7, 25])
@pytest.mark.parametrize("array", [False, True])
def test_side_retained_maps_equal_reference_and_keep_caches_empty(request, tmp_path, monkeypatch, halo, array):
    path = _file(tmp_path, array=array)
    layer = davinci.Layout(path).read_layer(1)
    ia, lat = layer._two_layer_halo_map(halo, np.arange(layer.size) % 2)
    _frozen_answer(request, (_pairs(ia), _lattice(lat)))
    assert layer._interactions is None and layer._lattice is None and layer._halo_map is None


def test_retained_maps_do_not_import_tensor_or_sparse_packages(tmp_path):
    path = _file(tmp_path)
    code = """
import builtins, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('legacy import: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
import davinci
from davinci.settings import settings
settings.threads = 1
settings.flat_ratio_force_flattening = .99
layer = davinci.Layout(sys.argv[1]).read_layer(1)
assert layer.find_polygon_interactions(halo=25).size > 0
assert layer._two_layer_halo_map(25, [0, 1, 0])[0].size > 0
assert len(layer.find_interaction_groups()['group_of']) == 3
assert len(layer.merge_interaction_groups()['sizes']) == 3
"""
    subprocess.run([sys.executable, "-c", code, path], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))


def _touching_arrays(tmp_path):
    cells = g.structure("FOREIGN", _box(0, 0, layer=9))
    cells += g.structure("LEAF", _box(0, 0, 12, 12))
    rows = g.aref("FOREIGN", 0, 0, 2, 2, 100, 100, angle=37)
    rows += g.aref("LEAF", 0, 0, 2, 2, 12, 12)
    cells += g.structure("MID", rows)
    cells += g.structure("UP", g.sref("MID", 5, 7, angle=90, reflect=True))
    cells += g.structure("TOP", g.sref("UP", 17, -3) + g.sref("UP", 1000, 2000))
    path = tmp_path / "lattice.gds"
    path.write_bytes(g.library(cells))
    return str(path)


@pytest.mark.parametrize("halo", [0, 1, 13])
@pytest.mark.parametrize("side", [False, True])
def test_retained_lattice_ids_match_each_oracle_plan(request, tmp_path, monkeypatch, halo, side):
    path = _touching_arrays(tmp_path)
    new = davinci.Layout(path).read_layer(1)
    if side:
        ia, lat = new._two_layer_halo_map(halo, np.zeros(new.size, dtype=np.int64))
        _frozen_answer(request, (_pairs(ia), _lattice(lat)))
    else:
        _frozen_answer(request, _map(new, halo))
        lat = new._halo_map[2] if halo else new.lattice_interactions_array
    assert lat.size > 0
    assert set(lat.aref.tolist()) == ({0} if halo or side else {1})


@pytest.mark.parametrize("halo", [0, 7])
def test_retained_bending_operand_matches_the_recorded_map(tmp_path, halo):
    from davinci.placement import host_plan

    path = _file(tmp_path)
    layer = davinci.Layout(path).read_layer(9)
    x, y, sizes, _offsets = layer._host_row_vertices()
    from _interactions130 import expect_value
    from davinci._port_p5_cmds import PairTable

    got = core.port_p5_retained_interaction_map(
        host_plan(layer._layout), x, y, sizes, layer.polygon_array.cell_trans_id, halo)
    assert got is not None
    columns = (_pairs(PairTable(got[0])), _lattice(PairTable(got[1], lattice=True)), _frames(got[2]))
    expect_value(f"adapter#{halo}", columns)


def _rings(kind):
    if kind == "triangle":
        return [(0, 0), (11, 17), (23, -5)]
    if kind == "curve":
        return [(int(round(100+40*np.cos(a))), int(round(100+40*np.sin(a))))
                for a in np.linspace(0, 2*np.pi, 48, endpoint=False)]
    if kind == "hole":
        return [(-20, -20), (-20, 20), (20, 20), (20, -20), (-20, -20),
                (-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10), (-20, -20)]
    if kind == "segment":
        return [(0, 0), (9, 9)]
    if kind == "point":
        return [(3, -7)]
    return [(0, 0), (0, 20), (10, 20), (10, 10), (10, 0), (0, 0)]


def _stream(rings, dtype):
    return (np.asarray([x for ring in rings for x, _y in ring], dtype=dtype),
            np.asarray([y for ring in rings for _x, y in ring], dtype=dtype),
            np.asarray([len(ring) for ring in rings], dtype=np.int64))


@pytest.mark.parametrize("kind", ["triangle", "curve", "hole", "segment", "point", "redundant"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("overlap", [1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_native_singleton_carry_is_the_reference_stream(request, kind, dtype, overlap, reverse):
    ring = _rings(kind)
    if reverse:
        ring = list(reversed(ring))
    x, y, sizes = _stream([ring], dtype)
    got = core.port_p5_merge_groups(x, y, sizes, [0], [0], [0], [0], overlap=overlap, threads=1)
    assert got is not None
    # the frozen answer is compute.union.flat_union's stream on this ring
    _frozen_answer(request, [got[name].tolist() for name in ("x", "y", "sizes", "group")])
    assert got["cell_trans_id"].tolist() == [0]*len(got["sizes"])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("shift", [-2**31, 2**31-64])
def test_singleton_winding_keeps_coordinate_width_at_boundaries(request, dtype, shift):
    x, y, sizes = _stream([_rings("triangle")], dtype)
    x = (x.astype(np.int64)+shift).astype(dtype)
    y = (y.astype(np.int64)+shift).astype(dtype)
    got = core.port_p5_merge_groups(x, y, sizes, [0], [0], [0], [0])
    # the frozen answer is compute.union.flat_union's x and y
    _frozen_answer(request, [got["x"].tolist(), got["y"].tolist()])


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("overlap", [1, 2, 3])
@pytest.mark.parametrize("select", [None, [], [0], [1]])
def test_public_sloped_singletons_bypass_map_and_merge_bodies(request, tmp_path, monkeypatch, deep, overlap, select):
    from test_port_p5_round3 import _result_rows

    leaf = b"".join(g.boundary(1, 0, [(x+i*1000, y) for x, y in _rings(kind)])
                    for i, kind in enumerate(("triangle", "curve")))
    cells = g.structure("LEAF" if deep else "TOP", leaf)
    if deep:
        cells += g.structure("FOREIGN", _box(0, 0, layer=9))
        cells += g.structure("MID", g.sref("LEAF", 3, 7, angle=270, reflect=True))
        cells += g.structure("UP", g.sref("MID", 11, -3) + g.sref("FOREIGN", 0, 0, angle=37, mag=.75))
        cells += g.structure("TOP", g.aref("UP", 0, 0, 2, 2, 3000, 3000))
    path = tmp_path / "singletons.gds"
    path.write_bytes(g.library(cells))
    calls, real = [], core.port_p5_merge_groups

    def native(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_merge_groups", native)
    got = davinci.Layout(str(path)).read_layer(1).merge_interaction_groups(select=select, overlap=overlap)
    assert calls == [True]
    _frozen_answer(request, _result_rows(got))


def test_singleton_crossing_and_compact_sloped_keyholes_are_native():
    crossing = [(0, 0), (20, 20), (0, 20), (20, 0)]
    compact = [(-20, -20), (-20, 20), (20, 20), (20, -20), (-20, -20),
               (-20, 0), (-10, 0), (-10, -10), (10, -10), (10, 10), (-10, 10), (-10, 0), (-20, 0)]
    # A harmless sloped spur makes the whole contour nonrectilinear.
    compact[2:2] = [(23, 23)]
    for ring in (crossing, compact):
        x, y, sizes = _stream([ring], np.int64)
        result = core.port_p5_merge_groups(x, y, sizes, [0], [0], [0], [0])
        assert result is not None
        actual = kdb.Region()
        start = 0
        for size in result["sizes"]:
            stop = start + int(size)
            actual.insert(kdb.Polygon([kdb.Point(int(px), int(py)) for px, py in
                                       zip(result["x"][start:stop], result["y"][start:stop])]))
            start = stop
        expected = kdb.Region(kdb.Polygon([kdb.Point(*point) for point in ring])).merged()
        assert (actual ^ expected).is_empty()


@pytest.mark.parametrize("halo", [0, 1, 25])
@pytest.mark.parametrize("flip", [False, True])
def test_side_frame_columns_preserve_the_reference_zero_sign(request, tmp_path, monkeypatch, halo, flip):
    from davinci.placement import host_plan

    old = davinci.Layout(_file(tmp_path)).read_layer(1)
    side = (np.arange(old.size)+int(flip)) % 2
    x, y, sizes, _offsets = old._host_row_vertices()
    got = core.port_p5_retained_interaction_map(
        host_plan(old._layout), x, y, sizes, old.polygon_array.cell_trans_id, halo,
        side=side, original_array_ids=False)
    # the frozen answer is release 1.2.0's interaction walk's columns,
    # the angle's sign bit included (_frames)
    _frozen_answer(request, (tuple(zip(*got[0])), tuple(zip(*got[1])), _frames(got[2])))


@pytest.mark.parametrize("column,message", [("s_dx", "placement"), ("a_cols", "placement"),
                                            ("level", "levels"), ("e_child", "graph"),
                                            ("ct_angle", "plan")])
def test_retained_map_rejects_incomplete_columns(tmp_path, column, message):
    from davinci.placement import host_plan

    layer = davinci.Layout(_file(tmp_path)).read_layer(1)
    plan = dict(host_plan(layer._layout))
    plan[column] = plan[column][:-1]
    x, y, sizes, _offsets = layer._host_row_vertices()
    with pytest.raises(ValueError, match=message):
        core.port_p5_retained_interaction_map(plan, x, y, sizes, layer.polygon_array.cell_trans_id)


@pytest.mark.parametrize("overlap", [1, 2, 3])
def test_native_union_handles_a_rectilinear_group_beside_a_sloped_singleton(request, overlap):
    from test_port_p5_round3 import _result_rows

    boxes = [[(0, 0), (0, 20), (20, 20), (20, 0)],
             [(10, 0), (10, 20), (30, 20), (30, 0)]]
    triangle = [(x+100, y) for x, y in _rings("triangle")]
    x, y, sizes = _stream(boxes+[triangle], np.int64)
    got = core.port_p5_merge_groups(x, y, sizes, [0, 1, 2], [0, 0, 1], [0, 0], [0], overlap=overlap)
    assert got is not None
    # the frozen answer is compute.union.flat_union's rows
    _frozen_answer(request, _result_rows(got))


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("halo", [0, 7])
def test_retained_ancestor_pairs_preserve_all_relative_frames(request, tmp_path, monkeypatch, turn, mirror, halo):
    path = _file(tmp_path, turn=turn, mirror=mirror)
    db = kdb.Layout()
    db.read(path)
    db.top_cell().shapes(db.layer(1, 0)).insert(kdb.Box(-10000, -10000, 20000, 10000))
    db.write(path)
    _frozen_answer(request, _map(davinci.Layout(path).read_layer(1), halo))


@pytest.mark.parametrize("halo", [0, 5, 7, 25])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_flat_plan_adapter_is_the_same_reference_table(request, tmp_path, monkeypatch, halo, dtype):
    from davinci.placement import host_plan

    path = tmp_path / "flat.gds"
    path.write_bytes(g.library(g.structure("TOP", _box(0, 0)+_box(27, 0)+_box(50, 0))))
    layer = davinci.Layout(str(path)).read_layer(1)
    x, y, sizes, _offsets = layer._host_row_vertices()
    got = core.port_p5_retained_interaction_map(
        host_plan(layer._layout), x.astype(dtype), y.astype(dtype), sizes, layer.polygon_array.cell_trans_id, halo)
    # the frozen answer is release 1.2.0's map of the same layer
    _frozen_answer(request, (tuple(zip(*got[0])), tuple(zip(*got[1])), _frames(got[2])))
    assert got[2]["dx"].dtype == dtype


@pytest.mark.parametrize("boxes", [
    [(0, 0, 30, 30), (10, 0, 20, 10)],
    [(0, 0, 20, 20), (5, 20, 15, 30)],
    [(0, 10, 30, 20), (10, 0, 20, 30)],
    [(0, 0, 10, 30), (20, 0, 30, 30), (0, 0, 30, 10), (0, 20, 30, 30)],
    [(0, 0, 20, 20), (10, 0, 30, 20), (20, 0, 40, 20)],
])
@pytest.mark.parametrize("overlap", [1, 2, 3])
def test_rectilinear_boundary_cuts_keep_the_reference_vertices(request, boxes, overlap):
    from test_port_p5_round3 import _result_rows

    rings = [[(a, b), (a, d), (c, d), (c, b)] for a, b, c, d in boxes]
    x, y, sizes = _stream(rings, np.int64)
    n = len(rings)
    got = core.port_p5_merge_groups(x, y, sizes, np.arange(n), [0]*n, [0], [0], overlap=overlap)
    assert got is not None
    # the frozen answer is compute.union.flat_union's rows
    _frozen_answer(request, _result_rows(got))


@pytest.mark.parametrize("shift", [-2**31+20, 2**31-80])
@pytest.mark.parametrize("halo", [0, 7, 25])
def test_retained_top_rows_keep_small_maps_at_coordinate_boundaries(request, tmp_path, monkeypatch, shift, halo):
    cells = g.structure("FOREIGN", _box(0, 0, layer=9))
    cells += g.structure("MID", g.sref("FOREIGN", 0, 0, angle=37))
    top = _box(shift, shift)+_box(shift+27, shift)+_box(shift+50, shift)
    cells += g.structure("TOP", top+g.sref("MID", 0, 0, mag=2))
    path = tmp_path / "boundary.gds"
    path.write_bytes(g.library(cells))
    _frozen_answer(request, _map(davinci.Layout(str(path)).read_layer(1), halo))


@pytest.mark.parametrize("kind", ["hole", "curve"])
@pytest.mark.parametrize("halo", [0, 25])
def test_retained_deep_maps_keep_holes_and_curved_boundaries(request, tmp_path, monkeypatch, kind, halo):
    path = _file(tmp_path)
    db = kdb.Layout()
    db.read(path)
    shapes = db.cell("LEAF").shapes(db.layer(1, 0))
    shapes.clear()
    if kind == "hole":
        shape = kdb.Polygon(kdb.Box(-20, -20, 20, 20))
        shape.insert_hole(kdb.Box(-10, -10, 10, 10))
        shapes.insert(shape)
        shapes.insert(kdb.Box(15, -5, 25, 5))
    else:
        shapes.insert(kdb.Polygon([kdb.Point(int(round(20*np.cos(a))), int(round(20*np.sin(a))))
                                   for a in np.linspace(0, 2*np.pi, 48, endpoint=False)]))
    shapes.insert(kdb.Box(-2, -2, 2, 2))
    db.write(path)
    _frozen_answer(request, _map(davinci.Layout(path).read_layer(1), halo))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("halo", [0, 5, 7, 25])
def test_public_maps_keep_oracle_frame_bits_on_regular_layouts(request, tmp_path, monkeypatch, deep, halo):
    from test_port_p5_round3 import _map_file

    path = _map_file(tmp_path, deep, rectilinear=True)
    calls, real = [], core.port_p5_interaction_map

    def native(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_interaction_map", native)
    _frozen_answer(request, _map(davinci.Layout(path).read_layer(1), halo))
    assert calls == [True]


def _chain_file(tmp_path, angle=37, mag=1, mirror=True, form="chain"):
    leaf = _box(0, 0)+_box(10, 0)+g.boundary(1, 0, [(100, 0), (111, 17), (123, -5)])
    cells = g.structure("LEAF", leaf)
    cells += g.structure("LOW", g.sref("LEAF", 3, -7, angle=angle, mag=mag, reflect=mirror))
    cells += g.structure("MID", g.sref("LOW", -11, 5, angle=31, reflect=True))
    top = g.sref("MID", 7, 13, angle=270)
    if form == "fork":
        top += g.sref("MID", 7, 13, angle=270)
    elif form == "array":
        top = g.aref("MID", 7, 13, 2, 1, 100, 0)
    elif form == "ancestor":
        top += _box(0, 0)
    cells += g.structure("TOP", top)
    path = tmp_path / "chain.gds"
    path.write_bytes(g.library(cells))
    return str(path)


@pytest.mark.parametrize("angle", [0, 37, 45, 90, 270])
@pytest.mark.parametrize("halo", [0, 1, 7, 25])
@pytest.mark.parametrize("mirror", [False, True])
def test_general_unit_chains_keep_all_reference_map_columns(request, tmp_path, monkeypatch, angle, halo, mirror):
    path = _chain_file(tmp_path, angle=angle, mirror=mirror)
    calls, real = [], core.port_p5_retained_interaction_map

    def native(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_retained_interaction_map", native)
    _frozen_answer(request, _map(davinci.Layout(path).read_layer(1), halo))
    assert calls == [True]


@pytest.mark.parametrize("angle,mag", [(45, .75), (90, 2), (30, 1.25), (-37, 1), (270, 1)])
@pytest.mark.parametrize("mirror", [False, True])
def test_scaled_chain_exact_maps_are_native(request, tmp_path, monkeypatch, angle, mag, mirror):
    path = _chain_file(tmp_path, angle, mag, mirror)
    _frozen_answer(request, _map(davinci.Layout(path).read_layer(1), 0))


@pytest.mark.parametrize("mag", [.75, 1, 2])
@pytest.mark.parametrize("overlap", [1, 2, 3])
@pytest.mark.parametrize("select", [None, [], [0], [1]])
def test_general_chain_group_commands_bypass_all_reference_geometry(request, tmp_path, monkeypatch, mag, overlap,
                                                                    select):
    from test_port_p5_round3 import _result_rows

    path = _chain_file(tmp_path, mag=mag)
    calls, real = [], core.port_p5_merge_groups

    def native(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_merge_groups", native)
    got = davinci.Layout(path).read_layer(1).merge_interaction_groups(select=select, overlap=overlap)
    assert calls == [True]
    _frozen_answer(request, _result_rows(got))


@pytest.mark.parametrize("halo", [0, 1, 7, 25])
@pytest.mark.parametrize("flip", [False, True])
def test_general_unit_chain_side_maps_are_native(request, tmp_path, monkeypatch, halo, flip):
    path = _chain_file(tmp_path)
    side = (np.arange(3)+int(flip)) % 2
    ia, lat = davinci.Layout(path).read_layer(1)._two_layer_halo_map(halo, side)
    _frozen_answer(request, (_pairs(ia), _lattice(lat)))


@pytest.mark.parametrize("mag", [.75, 2])
@pytest.mark.parametrize("side", [False, True])
def test_general_chain_keeps_the_scaled_halo_refusal(tmp_path, monkeypatch, mag, side):
    path = _chain_file(tmp_path, mag=mag)
    layer = davinci.Layout(path).read_layer(1)
    with pytest.raises(NotImplementedError, match="magnified"):
        if side:
            layer._two_layer_halo_map(0, [0, 1, 0])
        else:
            layer.find_polygon_interactions(halo=1)


@pytest.mark.parametrize("form", ["fork", "array", "ancestor"])
def test_general_chain_promotion_and_push_match_release(tmp_path, form):
    from davinci.placement import host_plan

    layer = davinci.Layout(_chain_file(tmp_path, form=form)).read_layer(1)
    x, y, sizes, _offsets = layer._host_row_vertices()
    from _interactions130 import expect_value
    from davinci._port_p5_cmds import PairTable

    got = core.port_p5_retained_interaction_map(
        host_plan(layer._layout), x, y, sizes, layer.polygon_array.cell_trans_id)
    assert got is not None
    columns = (_pairs(PairTable(got[0])), _lattice(PairTable(got[1], lattice=True)), _frames(got[2]))
    expect_value(f"chain#{form}", columns)


def test_general_scaled_chain_commands_do_not_import_tensor_or_sparse_packages(tmp_path):
    path = _chain_file(tmp_path, mag=2)
    code = """
import builtins, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('legacy import: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
import davinci
from davinci.settings import settings
settings.threads = 1
settings.flat_ratio_force_flattening = .99
layer = davinci.Layout(sys.argv[1]).read_layer(1)
assert layer.find_polygon_interactions().size == 1
assert len(layer.merge_interaction_groups()['sizes']) == 2
"""
    subprocess.run([sys.executable, "-c", code, path], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
