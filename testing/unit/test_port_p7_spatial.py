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
"""Native spatial preparation for deferred hierarchical checks, without external geometry tools."""

import gc

import numpy as np
import pytest

from davinci import _cpphier, _cpphier_join, _kernel
from test_port_p7_rows import _audit, _fail

pytestmark = pytest.mark.host


def _stream():
    """A rectangle, a sloped triangle, a keyholed frame and a many-vertex ring."""
    rings = [[(0, 0), (0, 10), (10, 10), (10, 0)],
             [(30, 0), (30, 10), (40, 0)],
             [(50, 0), (50, 20), (70, 20), (70, 0), (50, 0),
              (51, 1), (69, 1), (69, 19), (51, 19), (51, 1)],
             [(100 + round(20*np.cos(t)), round(20*np.sin(t)))
              for t in np.linspace(0, 2*np.pi, 70, endpoint=False)]]
    return (np.array([x for ring in rings for x, _ in ring], dtype=np.int64),
            np.array([y for ring in rings for _, y in ring], dtype=np.int64),
            np.array([len(ring) for ring in rings]))


def test_classifications_are_native(monkeypatch):
    """Concave holes, sloped edges and many vertices keep their stored box order."""
    x, y, sizes = _stream()
    monkeypatch.setattr(np, "cumsum", _fail)
    monkeypatch.setattr(np, "repeat", _fail)
    assert _cpphier_join._sloped_ring_boxes(x, y, sizes).tolist() == [
        [30, 0, 40, 10], [50, 0, 70, 20], [80, -20, 120, 20]]
    assert _cpphier._loose_ring_boxes(x, y, sizes).tolist() == [
        [50, 0, 70, 20], [80, -20, 120, 20]]
    assert _cpphier._loose_ring_boxes(x[:0], y[:0], sizes[:0]).shape == (0, 4)
    with pytest.raises(ValueError, match="vertex count differs"):
        _kernel.p7_classified_boxes([0], [0], [])


@pytest.mark.parametrize("grid_side", [1, 2, 7, 16])
@pytest.mark.parametrize("grow", [0, 1, 4])
def test_painted_zones_never_miss_closed_intersections(grid_side, grow, monkeypatch):
    """Point and border contacts are retained; queries beyond the total extent are rejected."""
    boxes = np.array([[0, 0, 2, 2], [10, 10, 12, 12], [-5, 6, -3, 8]])
    queries = np.array([[2+grow, 2+grow, 2+grow, 2+grow],
                        [-3+grow, 8+grow, -3+grow, 8+grow],
                        [10-grow, 10-grow, 10-grow, 10-grow],
                        [-100, -100, -90, -90], [90, 90, 100, 100],
                        [-100, -100, 100, 100]])
    monkeypatch.setattr(np, "cumsum", _fail)
    monkeypatch.setattr(np, "clip", _fail)
    zone = _kernel.P7Zone(boxes, grow, grid_side)
    assert zone.meets(queries).tolist() == [True, True, True, False, False, True]
    assert not _kernel.P7Zone(boxes[:0], grow, grid_side).meets(queries).any()
    assert zone.meets(queries[:0]).shape == (0,)


def test_painted_zone_coarse_cells_are_conservative():
    """Coarse grid cells can keep a box between two disjoint painted boxes."""
    zone = _kernel.P7Zone([[0, 0, 0, 0], [10, 10, 10, 10]], 0, 1)
    assert zone.meets([[5, 5, 5, 5]]).tolist() == [True]
    with pytest.raises(ValueError):
        _kernel.P7Zone([[1, 0, 0, 0]], 0, 1)
    with pytest.raises(ValueError):
        _kernel.P7Zone([], 0, 0)


@pytest.mark.parametrize("shift", [-(2**31), 0, 2**31-200])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_zone_select_preserves_width_order_and_buffers(shift, dtype):
    """Either zone keeps whole rings, their winding and input coordinate width."""
    x, y, sizes = _stream()
    x = (x+shift).astype(dtype)
    y = y.astype(dtype)
    zone = _kernel.P7Zone([[shift, 0, shift+10, 10]], 0, 16)
    also = _kernel.P7Zone([[shift+80, -20, shift+120, 20]], 0, 16)
    got = zone.select(x, y, sizes, also)
    assert got[0].dtype == dtype and got[1].dtype == dtype
    assert got[2].tolist() == [4, 70]
    assert got[0].tolist() == np.concatenate((x[:4], x[-70:])).tolist()
    assert got[1].tolist() == np.concatenate((y[:4], y[-70:])).tolist()
    del zone, also
    gc.collect()
    assert got[0].base is not None and not got[0].flags.owndata
    assert got[0][0] == shift


def test_native_record_deduplication_is_stable(monkeypatch):
    """The first duplicate SREF/AREF survives and unrelated metadata is unchanged."""
    hier = {"cell_count": 9, "tops": [0]}
    for prefix, names in (("s_", ("parent", "child", "code", "x", "y")),
                          ("a_", ("parent", "child", "code", "x", "y", "cols", "rows",
                                  "cx", "cy", "rx", "ry"))):
        for i, name in enumerate(names):
            hier[prefix+name] = np.array([7+i, -3+i, 7+i, 2+i, -3+i])
    monkeypatch.setattr(np, "unique", _fail)
    monkeypatch.setattr(np, "stack", _fail)
    got = _cpphier._untied(hier)
    assert got["tops"] is hier["tops"] and got["cell_count"] == 9
    for name, values in hier.items():
        if name not in ("tops", "cell_count"):
            assert got[name].tolist() == values[[0, 1, 3]].tolist()
            assert len(values) == 5
    with pytest.raises(ValueError, match="column counts differ"):
        _kernel.p7_unique_records(([1], []))


@pytest.mark.parametrize("window,negate,expected", [
    ((10, 10, True), False, True), ((10, 10, True), True, True),
    ((10, 31, False), True, False), ((31, None, False), False, False),
    ((None, 10, False), False, False), ((None, None, False), True, False),
])
def test_rectangle_length_reduction(window, negate, expected):
    """The full row width/height reduction follows exact and half-open windows."""
    _, native = _audit([[0, 0, 10, 20], [40, 0, 70, 30]])
    assert native.lengths_kept([0, 1], window, negate) == expected
    assert not native.lengths_kept([], window, negate)


@pytest.mark.parametrize("dx,dy,expected", [
    (-5, -5, [1]), (-4, -4, [0, 1]), (-10, -10, []),
    (-10, -3, [0, 1]), (5, -5, [0, 1]), (0, 0, [0, 1]),
    (-(2**63), -(2**63), []),
])
def test_native_shrink_survivors(dx, dy, expected):
    """A rectangle vanishes at equality; anisotropic and growth decisions stay conservative."""
    _, native = _audit([[0, 0, 10, 20], [40, 0, 60, 20]])
    assert native.shrink_survivors([0, 1], dx, dy).tolist() == expected
    with pytest.raises(IndexError):
        native.shrink_survivors([2], dx, dy)


def test_rows_near_uses_native_gather(monkeypatch):
    """The facade passes handles to a compiled gather, with no per-row array work."""
    from davinci.cpproute import CppLayer

    stream = _stream()
    token = object()
    monkeypatch.setattr(CppLayer, "adopt", staticmethod(lambda layer: layer))
    monkeypatch.setattr(_cpphier_join, "_exact_stream", lambda layer: stream)
    zone = _cpphier_join._PaintedZone(np.array([[0, 0, 10, 10]]), 0)
    also = _cpphier_join._PaintedZone(np.array([[80, -20, 120, 20]]), 0)
    monkeypatch.setattr(np, "cumsum", _fail)
    monkeypatch.setattr(np, "repeat", _fail)
    streams, every = _cpphier_join._rows_near([token], zone, also)
    assert every == 4
    assert streams[0][2].tolist() == [4, 70]


def test_deep_edge_filters_and_shrink_reach_native_rows(tmp_path, monkeypatch):
    """All rotations, mirrors and nested arrays retain hierarchy through empty answers."""
    import _gdsgen as g
    import davinci
    from davinci import _cppmeets
    from davinci.cpproute import CppLayer
    from davinci.settings import settings

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 10), (10, 10), (10, 0)]))
    references = b"".join(g.sref("LEAF", i*50, 0, angle=90*i) for i in range(4))
    mid = g.structure("MID", references+g.sref("LEAF", 0, 0))
    parent = g.structure("PARENT", g.sref("MID", 0, 0, reflect=True))
    top = g.structure("TOP", g.aref("PARENT", 0, 0, 2, 2, 300, 300))
    path = tmp_path / "deferred_native.gds"
    path.write_bytes(g.library(leaf+mid+parent+top))
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    enabled = _cpphier.set_enabled(True)
    calls = []
    lengths_any = _kernel.port_p3_audited_lengths_any

    def traced_lengths(*args):
        """Trace the compiled reduction shared by both ported routes."""
        calls.append("length")
        return lengths_any(*args)

    monkeypatch.setattr(_kernel, "port_p3_audited_lengths_any", traced_lengths)

    class Traced:
        """Delegate every decision to the real compiled row handle."""

        def __init__(self, native):
            self.native = native

        def __getattr__(self, name):
            return getattr(self.native, name)

        def shrink_survivors(self, *args):
            calls.append("shrink")
            return self.native.shrink_survivors(*args)

    try:
        layout = davinci.Layout(str(path))
        view = _cpphier.hier_view(CppLayer.adopt(layout.read_layer(1, 0)))
        assert isinstance(view, _cpphier.HierCppLayer)
        assert view._haudit.impl.stats()["ties"] > 0
        view._haudit.native = Traced(view._haudit.native)
        with monkeypatch.context() as guard:
            guard.setattr(np, "union1d", _fail)
            united = view.join(view)
            assert isinstance(united, _cpphier.HierCppLayer)
            assert united._hier_rows().tolist() == view._hier_rows().tolist()
        monkeypatch.setattr(_cpphier.HierCppLayer, "_hier_measures", _fail)
        monkeypatch.setattr(_cppmeets, "window_keeps", _fail)
        for name, args in (("with_length", (0.011, None)), ("without_length", (0.01,))):
            answer = getattr(view.to_edges(), name)(*args)
            assert isinstance(answer, _cpphier.HierCppEdges)
            assert not answer._eaxes
            assert answer.size == 0
        assert view.to_edges().without_angle(0, True).without_angle(90, True).size == 0
        shrunk = view.sized(-0.005)
        assert isinstance(shrunk, _cpphier.HierCppLayer) and shrunk.is_empty()
        assert _cpphier._HANDLE_SLOT.__get__(view, CppLayer) is None
        assert view.size == 16 and calls == ["length", "length", "shrink"]
        # the old body answered the same: no edge either way and an empty shrink
    finally:
        _cpphier.set_enabled(enabled)
        settings.device = before


@pytest.mark.parametrize("wide", [False, True])
def test_native_pair_packing_and_tile_ownership(wide, monkeypatch):
    """Both marker edges retain orientation and order across half-open tile borders."""
    first = np.array([[0, 0, 10, 0], [10, 0, 10, 10], [20, 0, 20, 10], [-10, 0, 0, 0]])
    second = first+2
    monkeypatch.setattr(np, "concatenate", _fail)
    got, mate = _kernel.p7_owned_pairs(first, second, [0, 0, 10, 10])
    assert got.tolist() == [[0, 0, 10, 0]] and mate.tolist() == [[2, 2, 12, 2]]
    columns = _kernel.p7_pair_result(got, mate, wide)
    assert columns.tolist() == [[0], [0], [10], [0], [2], [2], [12], [2]]
    assert columns.dtype == (np.int64 if wide else np.int32)
    assert _kernel.p7_pair_result(first[:0], second[:0], wide).shape == (8, 0)
    assert _kernel.p7_owned_pairs(first[:0], second[:0], [0, 0, 10, 10])[0].shape == (0, 4)
    with pytest.raises(ValueError):
        _kernel.p7_owned_pairs(first, second[:0], [0, 0, 10, 10])


def test_native_column_packing_and_union(monkeypatch):
    """Strided integer columns, empty tables and sorted row unions retain their contracts."""
    values = np.array([10, 11, 12, 13, 14, 15], dtype=np.int32)
    monkeypatch.setattr(np, "stack", _fail)
    monkeypatch.setattr(np, "concatenate", _fail)
    packed = _kernel.p7_pack_columns((values[::2], values[1::2]))
    assert packed.tolist() == [[10, 11], [12, 13], [14, 15]]
    assert _kernel.p7_concat((packed[:0], packed, packed[:1]), width=2).tolist() == [
        [10, 11], [12, 13], [14, 15], [10, 11]]
    assert _kernel.p7_concat((), width=4).shape == (0, 4)
    assert _kernel.p7_union_rows([3, 0, 3], [2, 0]).tolist() == [0, 2, 3]
    assert _kernel.p7_concat((values,), wide=False).dtype == np.int32
    assert _kernel.p7_grown_boxes([[0, 1, 10, 11]], 2).tolist() == [[-2, -1, 12, 13]]
    with pytest.raises(ValueError):
        _kernel.p7_concat((values,), width=4)
    with pytest.raises(ValueError):
        _kernel.p7_pack_columns(([0], []))


def test_native_tile_neighbors_and_unique_count():
    """Closed halo contacts stay near; an image origin belongs to only one tile."""
    boxes = np.array([[0, 0, 3, 3], [0, 0, 3, 3], [10, 0, 11, 1], [-1, 0, 0, 1], [20, 0, 21, 1]])
    assert _kernel.p7_near_boxes(boxes, [4, 3, 2, 1, 0], [0, 0, 10, 10], 0).tolist() == [3, 2, 1, 0]
    assert _kernel.p7_owned_box_count(boxes, [0, 0, 10, 10]) == 1
    assert _kernel.p7_owned_box_count(boxes, [10, 0, 20, 10]) == 1
    _, native = _audit([[0, 0, 10, 20], [40, 0, 70, 30]])
    assert native.max_span([0, 1]) == 30 and native.max_span([]) == 0
    with pytest.raises(IndexError):
        _kernel.p7_near_boxes(boxes, [5], [0, 0, 10, 10], 0)


def _join_design(path):
    """Four nested levels with all rotations, mirrored arrays and sloped flat operands."""
    import _gdsgen as g

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 10), (10, 10), (10, 0)]))
    mid = g.structure("MID", b"".join(g.sref("LEAF", i*100, 0, angle=i*90) for i in range(4)))
    parent = g.structure("PARENT", g.sref("MID", 0, 0, reflect=True))
    other = g.boundary(2, 0, [(-5, -15), (-5, 5), (-1, 5), (-1, -15)])
    other += g.boundary(2, 0, [(20, -10), (25, -5), (20, 0)])
    partner = g.boundary(3, 0, [(12, -10), (12, 0), (14, 0), (14, -10)])
    top = g.structure("TOP", g.aref("PARENT", 0, 0, 4, 2, 1000, 1000)+other+partner)
    path.write_bytes(g.library(leaf+mid+parent+top))


def _marker_rows(layer):
    """Sort exact marker pairs, preserving the receiver and partner edge directions."""
    first, second = _cpphier._pair_columns(layer)
    return sorted(tuple(a)+tuple(b) for a, b in zip(first.tolist(), second.tolist()))


@pytest.mark.parametrize("deferred", [True, False])
def test_deep_join_separation_matches_old_body(tmp_path, monkeypatch, deferred):
    """Native spatial helpers run inside a real join and preserve the old marker pairs."""
    import davinci
    from davinci.settings import settings

    path = tmp_path / "native_join.gds"
    _join_design(path)
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1)
    monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
    enabled = _cpphier.set_enabled(True)
    start = _cpphier._ANSWERED["separation near the partner" if deferred else "separation tiled"]
    calls = []
    original = _kernel.P7NearJoin

    def gather(*args, **kwargs):
        calls.append("gather")
        with monkeypatch.context() as guard:
            guard.setattr(np, "cumsum", _fail)
            guard.setattr(np, "repeat", _fail)
            return original(*args, **kwargs)

    monkeypatch.setattr(_cpphier_join, "_rows_near", _fail)
    monkeypatch.setattr(_kernel, "P7NearJoin", gather)
    try:
        layout = davinci.Layout(str(path))
        a, b, c = [layout.read_layer(i, 0) for i in (1, 2, 3)]
        joined = a.join(b)
        assert isinstance(joined, _cpphier.HierCppLayer)
        got = _marker_rows(joined.separation(c, 0.005))
        # the old body's join and separation answered this pair as well
        assert got == [(10, 0, 10, -10, 12, -10, 12, 0)]
        key = "separation near the partner" if deferred else "separation tiled"
        assert _cpphier._ANSWERED[key] > start
        assert bool(calls) == deferred
    finally:
        _cpphier.set_enabled(enabled)
        settings.device = before
