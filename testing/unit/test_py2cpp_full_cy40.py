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
"""Directed clips, placement admission, projection and frame-labelled rings."""

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
KEY = 1 << 16
HI = (1 << 31) - 1


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def _box(left, right):
    return [(left, 0), (left, 8), (right, 8), (right, 0)]


def _columns(rings, dtype=np.int32):
    points = np.array([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.array(list(map(len, rings)), dtype=np.int64)


def _edge_set(rows):
    return _kernel.Edges.from_rows(KEY, np.asarray(rows, dtype=np.int32).reshape(-1, 4))


def _horizontal_parts(rows, intervals, inside):
    """Split in each subject's direction at raw verticals, then test interval midpoints."""
    result = []
    for a, y, b, _ in rows:
        low, high = sorted((a, b))
        cuts = sorted({a, b, *(x for pair in intervals for x in pair if low < x < high)}, reverse=b < a)
        for start, end in zip(cuts, cuts[1:]):
            midpoint = (start + end) / 2
            if any(left < midpoint < right for left, right in intervals) == inside:
                result.append((start, y, end, y))
    return np.asarray(result, dtype=np.int32).reshape(-1, 4)


@pytest.mark.parametrize("intervals,rows", [
    ([], []), ([(0, 8)], [(9, 2, -1, 2)]),
    ([(0, 8), (0, 8), (12, 16)], [(-2, 1, 20, 1), (20, 2, -2, 2)]),
    ([(HI - 8, HI - 2)], [(HI - 9, 2, HI, 2)]),
])
@pytest.mark.parametrize("inside", [False, True])
def test_clip_stream_and_preparation(intervals, rows, inside):
    stream = _columns([_box(*interval) for interval in intervals])
    edges = _edge_set(rows)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    op = "inside_part" if inside else "outside_part"
    want = _horizontal_parts(rows, intervals, inside)
    direct = _kernel.port_p2_clip_rows(edges, stream, op, material)
    prepared = _kernel.port_p2_clip_prepare(edges, stream, op, material, whole=True)
    del stream, edges
    for answer in (direct, prepared.run(material)):
        got = answer.rows()
        assert answer.layer_key == KEY and got.dtype == np.int32
        np.testing.assert_array_equal(got, want)
    _error(RuntimeError, "a prepared clip runs once", prepared.run, material)


def _error(kind, text, fn, *args):
    with pytest.raises(kind) as error:
        fn(*args)
    assert type(error.value) is kind and str(error.value) == text


@pytest.mark.parametrize("command", ["port_p2_clip_rows", "port_p2_clip_prepare"])
def test_clip_admission_order(command):
    fn = getattr(_kernel, command)
    material, edges = _kernel.Region.empty(KEY), _edge_set([])
    xx, yy, ss = _columns([_box(0, 4)])
    _error(ValueError, "isolated frames: x and y must share one length and width",
           fn, edges, (xx, yy.astype(np.int64), [-1]), "é", material)
    _error(ValueError, "isolated frames: ring sizes do not cover the vertices",
           fn, edges, (xx, yy, ss + 1), "é", material)
    assert fn(edges, (xx, yy, ss), "and", material) is None
    assert fn(edges, (xx.astype("i8") + 2**32, yy.astype("i8"), ss), "inside_part", material) is None


@pytest.mark.parametrize("angles,magnifications", [
    ([], []), ([0], [1]), ([180, -90, 270, 270], [1] * 4), ([180], [.25]), ([np.nan], [1]),
])
@pytest.mark.parametrize("dy", [3, -7])
def test_regular_sizing(angles, magnifications, dy):
    period = 90 if dy == 3 else 180
    want = all(a % period == 0 and m == 1 for a, m in zip(angles, magnifications))
    assert _kernel.port_p2_regular_sizing({"ct_angle": angles, "ct_mag": magnifications}, 3, dy) is want


def _single(plan, first, second):
    if not len(first) or not len(second) or not len(plan["ident"]):
        return -1
    if not 0 <= first[0] < len(plan["cell_of"]):
        return -1
    cell = plan["cell_of"][first[0]]
    if not 0 <= cell < len(plan["ident"]) or cell == plan["top"] or plan["_flat_multiplicity"][cell] != 1:
        return -1
    return cell if all(v == plan["ident"][cell] for v in [*first, *second]) else -1


@pytest.mark.parametrize("first,second", [
    ([], [1]), ([1], []), ([1], [1]), ([1] * 4, [1] * 7), ([1, 0], [1]), ([0], [0]), ([HI], [HI]),
])
def test_single_cell(first, second):
    plan = dict(cell_of=[1, 0], ident=[1, 0], _flat_multiplicity=[1, 7], top=1)
    got = _kernel.port_p2_single_cell(plan, np.array(first, dtype=np.uint32), second)
    assert got == _single(plan, first, second)


def test_placement_refusal_order():
    bad = [[0]]
    wrong = "Buffer has wrong number of dimensions (expected 1, got 2)"
    _error(ValueError, wrong, _kernel.port_p2_regular_sizing, {"ct_angle": bad}, 1, 2)
    _error(ValueError, "sizing placement columns have unequal lengths",
           _kernel.port_p2_regular_sizing, {"ct_angle": [0], "ct_mag": []}, 1, 2)
    _error(ValueError, wrong, _kernel.port_p2_single_cell, {}, bad, [])
    _error(ValueError, "single-cell admission: unequal cell columns", _kernel.port_p2_single_cell,
           {"cell_of": [], "ident": [1], "_flat_multiplicity": []}, [], [])


def _sloped(rings):
    return any(x != u and y != v for ring in rings for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1]))


@pytest.mark.parametrize("rings", [[], [_box(HI - 8, HI)], [_box(0, 2), _box(0, 2), [(0, 4), (0, 1), (3, 1)]]])
@pytest.mark.parametrize("y_type", [np.int32, np.int64])
def test_ring_slopes(rings, y_type):
    x, y, sizes = _columns(rings)
    assert _kernel.port_p2_rows_sloped(x, y.astype(y_type), sizes) is _sloped(rings)


def test_slope_refusals_and_unused_coordinates():
    assert _kernel.port_p2_rows_sloped(None, object(), []) is False
    assert _kernel.port_p2_rows_sloped([0, 1], [0, 1], [1]) is False
    _error(IndexError, "Out of bounds on buffer access (axis 0)", _kernel.port_p2_rows_sloped, [], [], [0])
    _error(ValueError, "bridge: a ring size is negative", _kernel.port_p2_rows_sloped, [0], [0], [2, -1])
    _error(IndexError, "Out of bounds on buffer access (axis 0)", _kernel.port_p2_rows_sloped, [0], [0], [2])


def _layout(tmp_path):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, _box(0, 8)))
    top = gds.structure("TOP", gds.sref("LEAF", 19, -7))
    path = tmp_path / "placement.gds"
    path.write_bytes(gds.library(leaf + top))
    core = _core.Layout(str(path))
    layer = core.read_layer(1)
    return core, int(layer.polygon_array.cell_trans_id[0])


@pytest.mark.parametrize("rows", [
    [], [_box(1, 5)], [_box(1, 5), [(0, 0), (0, 5), (9, 0)], _box(1, 5)],
    [[(0, 0), (0, 12), (12, 12), (12, 0), (0, 0),
      (3, 3), (9, 3), (9, 9), (3, 9), (3, 3)]],
])
def test_region_projection(tmp_path, rows):
    core, variant = _layout(tmp_path)
    region = _kernel.Region.from_rings(KEY, *_columns(rows), merge=False)
    # The unmerged product streams keyhole and wind each input ring.
    sx, sy, sizes = region.rings()
    projected = _kernel.port_p2_project_region(core, region, variant)
    assert projected.layer_key == KEY
    for got, want in zip(projected.rings(), (sx + 19, sy - 7, sizes)):
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, want)
    for bad in (-1, 2**32):
        _error(ValueError, "region projection variant is outside its registry",
               _kernel.port_p2_project_region, None, region, bad)


def test_overridden_ring_export_precedes_variant_check():
    class CustomRegion(_kernel.Region):
        def rings(self):
            raise LookupError("custom ring export")

    _error(LookupError, "custom ring export", _kernel.port_p2_project_region, None, CustomRegion(), -1)


def _rotate(ring):
    """Rotate a clockwise ring to its least vertex while preserving its winding."""
    pos = min(range(len(ring)), key=ring.__getitem__)
    return ring[pos:] + ring[:pos]


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("boxes,frames", [([], []), ([(3, 7)], [0]), ([(0, 8), (10, 18), (0, 8)], [9, 3, 9])])
def test_labelled_frame_merge(owned, dtype, boxes, frames):
    rings = [_box(*box) for box in boxes]
    rows = np.arange(len(rings) - 1, -1, -1, dtype=np.int64)
    labels = np.arange(100, 100 + len(rings), dtype=np.int64)
    stream, frame, label, refusal = _kernel.port_p2_labelled_merge(
        KEY, *_columns(rings, dtype), frames, rows, labels, 1, owned=owned)
    assert refusal == 0
    if owned:
        stream, frame, label = tuple(v.export() for v in stream), frame.export(), label.export()
    for value in (*stream, frame, label):
        assert value.dtype == np.int64 and value.flags.writeable
    order = sorted(set(frames))
    np.testing.assert_array_equal(frame, order)
    expected = [frames.index(f) for f in order]
    np.testing.assert_array_equal(label, labels[rows[expected]])
    np.testing.assert_array_equal(stream[2], np.full(len(expected), 4))
    points = list(zip(stream[0], stream[1]))
    assert [_rotate(points[i:i + 4]) for i in range(0, len(points), 4)] == [_rotate(rings[i]) for i in expected]


def test_labelled_refusals():
    fn = _kernel.port_p2_labelled_merge
    xx, yy, ss = _columns([_box(0, 4)])
    _error(ValueError, "labelled merge: x and y must share one length and width",
           fn, KEY, xx, yy.astype("i8"), ss, [], [], [])
    _error(ValueError, "labelled merge: frame and row columns need one entry per ring",
           fn, KEY, xx, yy, ss + 1, [], [9], [])
    _error(ValueError, "labelled merge: a ring names a row outside the label column",
           fn, KEY, xx, yy, ss + 1, [0], [9], [])
    _error(ValueError, "sized per frame: the ring sizes overrun the vertex columns",
           fn, KEY, xx, yy, ss + 1, [0], [0], [7])
    assert fn(KEY, *_columns([_box(HI - 8, HI)], np.int64), [0], [0], [1]) == (None, None, None, 2)


def test_labelled_merge_retyped_exports():
    x, y = (_kernel.port_p2_constant(4, 0, owned=True) for _ in range(2))
    frame = _kernel.port_p2_constant(1, 0, owned=True)
    set_header(frame.export(), dtype=np.int32)
    _error(ValueError, "labelled merge: frame and row columns need one entry per ring",
           _kernel.port_p2_labelled_merge, KEY, x, y, [4], frame, [0], [17])
    set_header(y.export(), dtype=np.int32)
    _error(ValueError, "labelled merge: x and y must share one length and width",
           _kernel.port_p2_labelled_merge, KEY, x, y, [4], frame, [0], [17])


def test_resolver_refuses_unsupported_width():
    with pytest.raises(ValueError, match="^resolve_rows: owned_width must be 0, 4 or 8$"):
        _kernel.resolve_rows({}, {}, [], [], [], owned_width=2)


def _resolve_in_top(core, x, y, sizes, width):
    from davinci.placement import host_plan

    plan = dict(host_plan(core))
    plan["vq"] = plan["vm"] = np.zeros(plan["n_ct"], dtype=np.uint8)
    starts = np.cumsum(np.r_[np.int64(0), sizes])[:-1]
    rows = dict(x=x, y=y, sizes=sizes, starts=starts, cell=np.full(len(sizes), plan["top"]))
    return lambda: _kernel.resolve_rows(plan, rows, [], [], [], 1, owned_width=width)


@pytest.mark.parametrize("width", [4, 8])
def test_empty_resolver_column_mutability(tmp_path, width):
    core, _ = _layout(tmp_path)
    pins = _resolve_in_top(core, [], [], np.empty(0, np.int64), width)()
    exported = [pin.export() for pin in pins]
    assert all(column.shape == (0,) for column in exported)
    assert [column.flags.writeable for column in exported] == [True, True, False, False, False]


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint16])
def test_resolver_accepts_narrow_facade_pins(tmp_path, dtype):
    core, _ = _layout(tmp_path)
    column = np.array([0 if dtype == np.uint16 else -7, 12], dtype)
    pin = _kernel.facade_column(column, _native=True)
    for width in (0, 4, 8):
        x, y, *_ = _resolve_in_top(core, pin, pin, [2], width)()
        for value in (x, y):
            result = value.export() if width else value
            assert result.dtype == (np.int32 if width == 4 else np.int64)
            np.testing.assert_array_equal(result, column)


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("last", [HI, HI + 1])
def test_resolver_owned_coordinates(tmp_path, width, last):
    core, _ = _layout(tmp_path)
    first = np.array([-HI - 1, last], dtype=np.int64)
    answer = _resolve_in_top(core, first, first[::-1], [2], width)()
    if width == 4 and last > HI:
        assert answer is None
    else:
        x, y, sizes, _, ids = (v.export() for v in answer)
        assert x.dtype == y.dtype == (np.int32 if width == 4 else np.int64)
        for got, expected in zip((x, y, sizes, ids), (first, first[::-1], [2], [0])):
            np.testing.assert_array_equal(got, expected)


def test_native_read_to_clip_and_merge(tmp_path):
    core, _ = _layout(tmp_path)
    cols = tuple(core._column_token(1, 0, name) for name in ("x", "y", "sizes"))
    assert not _kernel.port_p2_rows_sloped(*cols)
    stream, frame, label, refusal = _kernel.port_p2_labelled_merge(KEY, *cols, [0], [0], [17], owned=True)
    assert refusal == 0
    assert _kernel.port_p2_single_cell(dict(cell_of=[1], ident=[-1, 0], _flat_multiplicity=[1, 1], top=0),
                                       frame, frame) == 1
    assert _kernel.port_p2_regular_sizing({"ct_angle": frame, "ct_mag": [1]}, 0, 0)
    region = _kernel.Region.from_rings(KEY, *stream)
    edge = _edge_set([(-1, 3, 10, 3)])
    clip = _kernel.port_p2_clip_prepare(edge, stream, "inside_part", region)
    del stream, frame, cols
    np.testing.assert_array_equal(clip.run(region).rows(), [[0, 3, 8, 3]])
    np.testing.assert_array_equal(label.export(), [17])


@pytest.mark.parametrize("wide", [False, True])
def test_public_merge_retains_generated_columns(tmp_path, wide, monkeypatch):
    from davinci import _cppresolve
    from test_wave_c_labelled_merge import _scene, _wire_nets

    resolver = _cppresolve.resolved
    retained = []

    def record(layer, halo, **options):
        answer = resolver(layer, halo, **options)
        if options.get("owned"):
            retained.append(answer)
        return answer

    monkeypatch.setattr(_cppresolve, "resolved", record)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)
    path = tmp_path / "labelled.gds"
    _scene(path, "hier", wide, "one")
    layer = _wire_nets(path, wide).merged()
    rx, ry, counts, frames, row_ids = retained.pop()
    assert rx.export().dtype == ry.export().dtype == (np.int64 if wide else np.int32)
    for pin in (counts, frames, row_ids):
        assert isinstance(pin, _kernel._PinnedColumn)
        assert pin._view("int64", 8, 0, 1)[3] is False
        assert not pin.export().flags.writeable
    assert isinstance(layer._buffer_x, _kernel._PinnedColumn)
    assert isinstance(layer._buffer_net, _kernel._PinnedColumn)
    assert layer.x.dtype == (np.int64 if wide else np.int32)
    assert layer.sizes.dtype == layer.net_ids.dtype == np.int64
    np.testing.assert_array_equal(layer._buffer_net.export(), layer.net_ids)
    np.testing.assert_array_equal(layer._offsets, np.cumsum(np.r_[np.int64(0), layer.sizes]))
    np.testing.assert_array_equal(layer.polygon_array.vertex_count, layer.sizes.astype(np.uint32))
    assert np.unique(layer.net_ids).size == 1
