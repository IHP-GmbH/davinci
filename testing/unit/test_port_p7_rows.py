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
"""Native stored-row decisions, using only engine-built geometry."""

import gc

import numpy as np
import pytest

from davinci import _cppboxes, _kernel
from davinci._port_p7_cmds import measure_window

pytestmark = pytest.mark.host


def _audit(boxes, hierarchy=None, cells=None):
    """Construct an audit directly from small native column inputs."""
    if hierarchy is None:
        hierarchy = {"cell_count": 1, "tops": [0]}
        hierarchy.update({key: [] for key in (
            "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
            "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")})
    if cells is None:
        cells = np.zeros(len(boxes), dtype=np.int64)
    x, y, sizes = _kernel.p7_box_rings(np.array(boxes, dtype=np.int64).reshape(-1, 4))
    audit = _kernel.HierMergeAudit(hierarchy, {"x": x, "y": y, "sizes": sizes, "cell": cells}, threads=1)
    return audit, _kernel.P7Rows(audit, cells)


def _fail(*args, **kwargs):
    """Reject execution of the old array machinery."""
    raise AssertionError("array body executed")


def test_native_twin_closure_and_audit_lifetime(monkeypatch):
    """Cutting one twin projects its complete group; the native handle retains its audit."""
    audit, native = _audit([[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 40, 20], [50, 0, 60, 10]])
    audit.release_index()
    del audit
    gc.collect()
    monkeypatch.setattr(np, "isin", _fail)
    monkeypatch.setattr(np, "flatnonzero", _fail)
    rows = native.clean()
    assert rows.tolist() == [0, 1, 2, 3]
    stored, flat, refused = native.decide(rows, [4, 1, 1, 2], share=1)
    assert stored.tolist() == [2]
    assert flat.tolist() == [0, 1]
    assert not refused
    assert native.decide(rows, [4, 1, 1, 2], share=0.49)[2]
    stored, flat, refused = native.decide(rows, [4, 1, 1, 2], negate=True, share=1)
    assert stored.tolist() == [3]
    assert flat.tolist() == [0, 1]
    assert native.images(rows) == 4


@pytest.mark.parametrize("negate,expected", [(False, [0, 2]), (True, [1, 3])])
def test_native_meeting_modes(negate, expected):
    """A cut rectangle meets; mixed images go flat before polarity is applied."""
    audit, native = _audit([[20*i, 0, 20*i+10, 10] for i in range(5)])
    stored, flat, refused = native.decide(
        native.clean(), [1, 2, 4, 2, 3], mode=1, negate=negate, share=1)
    assert stored.tolist() == expected
    assert flat.tolist() == [4]
    assert not refused
    assert audit.index_held


def test_empty_native_rows():
    """Empty audits and every empty column operation retain their documented shape."""
    audit, native = _audit([])
    assert native.clean().shape == (0,)
    assert native.present([]).shape == (0,)
    assert native.images([]) == 0
    assert native.rectangles([])
    assert native.mask([]).shape == (0,)
    assert native.window([], "width", 0, 5).shape == (0,)
    assert _cppboxes._ring_boxes([], [], np.array([], dtype=np.int64)).shape == (0, 4)
    assert _cppboxes._cover_boxes([], [], np.array([], dtype=np.int64)).shape == (0, 4)
    assert audit.row_boxes().shape == (0, 4)


def test_native_windows_and_orientation_ambiguity():
    """Mixed quarter-turn occurrences refuse only an axis-dependent contradictory window."""
    hierarchy = {"cell_count": 2, "tops": [0],
                 "s_parent": [0, 0], "s_child": [1, 1], "s_code": [0, 1],
                 "s_x": [0, 100], "s_y": [0, 0]}
    array_columns = ("a_parent", "a_child", "a_code", "a_x", "a_y",
                     "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")
    hierarchy.update({key: [] for key in array_columns})
    _, native = _audit([[0, 0, 10, 20]], hierarchy, [1])
    assert native.images([0]) == 2
    assert native.window([0], "width", 10, 10, exact=True) is None
    assert native.window([0], "height", 10, 21).tolist() == [True]
    assert native.window([0], "min", 10, 10, exact=True).tolist() == [True]
    assert native.window([0], "max", 10, 20).tolist() == [False]
    assert native.window([0], "area", 200, 200, exact=True).tolist() == [True]
    assert native.squares([0]).tolist() == [False]


def test_native_gather_preserves_order_width_and_attribution():
    """Gathering repeats and reorders rows with their cell and variant columns."""
    x, y, sizes = _kernel.p7_box_rings(np.array([[0, 0, 10, 20], [-7, 50, 9, 80]]))
    table = {"x": x.astype(np.int32), "y": y.astype(np.int32), "sizes": sizes,
             "starts": _kernel.p7_starts(sizes), "cell": [3, 9], "owner": [7, 12]}
    got = _kernel.p7_gather(table, [1, 0, 1])
    assert got["cell"].tolist() == [9, 3, 9]
    assert got["owner"].tolist() == [12, 7, 12]
    assert got["starts"].tolist() == [0, 4, 8]
    assert got["x"].dtype == np.int32
    assert got["x"].tolist() == [-7, -7, 9, 9, 0, 0, 10, 10, -7, -7, 9, 9]
    with pytest.raises(IndexError):
        _kernel.p7_gather(table, [2])
    with pytest.raises(ValueError):
        _kernel.p7_choose([0], [])


@pytest.mark.parametrize("bounds,area,expected", [
    ((2.5005,), False, (2501, 2501, True)),
    ((-2.5005, None), False, (-2501, None, False)),
    ((0.0000005,), True, (1, 1, True)),
    ((None, float("inf")), False, (None, None, False)),
])
def test_scalar_window_conversion(bounds, area, expected):
    """Decimal unit conversion preserves half-away rounding and exact/open spellings."""
    assert measure_window(bounds, 1000, area) == expected


def test_native_closed_tile_membership(monkeypatch):
    """Shared tile borders belong to both neighbors, with stable stored-row order."""
    monkeypatch.setattr(np, "cumsum", _fail)
    boxes = np.array([[10, 10, 10, 10], [-20, -20, -10, -10], [0, 0, 20, 20]])
    offsets, ids = _cppboxes._boxes_by_tile(boxes, [0, 10, 20], [0, 10, 20], 0)
    assert offsets.tolist() == [0, 2, 4, 6, 8]
    assert ids.tolist() == [0, 2, 0, 2, 0, 2, 0, 2]
    offsets, ids = _cppboxes._boxes_by_tile(boxes[:0], [0], [0], 0)
    assert offsets.tolist() == [0]
    assert ids.size == 0


@pytest.mark.parametrize("shift", [0, 2**31-11, -2**31])
def test_native_sloped_cover_and_ring_boxes(shift):
    """Outward slab covers remain conservative at the int32 coordinate extremes."""
    x = np.array([0, 0, 10], dtype=np.int64) + shift
    y = np.array([0, 7, 0], dtype=np.int64)
    assert _cppboxes._cover_boxes(x, y, np.array([3])).tolist() == [[shift, 0, shift+10, 7]]
    assert _cppboxes._ring_boxes(x, y, np.array([3])).tolist() == [[shift, 0, shift+10, 7]]


def test_native_reached_cells(monkeypatch):
    """Grid painting preserves empty, complete, and sparse horizontal runs."""
    from davinci._cpphier import _reached_cells

    monkeypatch.setattr(np, "add", _fail)
    tile = (0, 0, 10, 10)
    assert _reached_cells(np.array([[30, 30, 40, 40]]), tile, 0, 0).shape == (0, 4)
    assert _reached_cells(np.array([[-1, -1, 11, 11]]), tile, 0, 0).tolist() == [[0, 0, 10, 10]]
    assert _reached_cells(np.array([[2, 2, 3, 2]]), tile, 0, 0).tolist() == [[2, 2, 4, 3]]


def test_native_hierarchy_acceptance():
    """The bounded native level pass rejects cycles and ambiguous roots in the original order."""
    columns = {"cell": [0, 1, 2]}
    edges = {"parent_cell_trans_id": [0, 1], "ref_cell_trans_id": [1, 2]}
    _kernel.p7_level_check(columns, 3, edges, 1)
    with pytest.raises(RuntimeError, match="chosen top names 2"):
        _kernel.p7_level_check(columns, 3, edges, 2)
    edges["parent_cell_trans_id"] = [0, 1, 2]
    edges["ref_cell_trans_id"] = [1, 2, 0]
    with pytest.raises(RuntimeError, match="deeper than 300 or cyclic"):
        _kernel.p7_level_check(columns, 3, edges, 2)


def test_native_variant_classification():
    """Negative turns, all mirror codes, bent placements, and last identity selection stay exact."""
    columns = {"cell": [0]*8 + [1, 1, 0],
               "angle": [0, 90, 180, 270, 0, 90, 180, -90, 45, 0, 0],
               "mag": [1]*9 + [2, 1], "mirror": [0]*4 + [1]*4 + [0]*3}
    got = _kernel.p7_variants(columns, 2)
    assert got["code"][:8].tolist() == list(range(8))
    assert got["q"][:8].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert got["ortho"].tolist() == [True]*8 + [False, False, True]
    assert got["nvid"].tolist() == [8, 9]
    assert got["ident"].tolist() == [10, -1]


def test_native_join_relations_close_only_stored_twins():
    """A flat twin leaves stored rows; a row absorbed by another operand stays absorbed."""
    _, native = _audit([[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 40, 10], [50, 0, 60, 10]])
    rows = native.clean()
    stored, flat = native.join_flags(rows, [[4, 2, 1, 2], [2, 2, 2, 2]])
    assert stored.tolist() == [False, False, False, True]
    assert flat.tolist() == [True, True, False, False]
    stored, flat = native.join_flags(rows, [])
    assert stored.tolist() == [True]*4
    assert flat.tolist() == [False]*4


def test_native_implicit_edge_variant_gather():
    """Empty polygon rows and repeated edge references use right-sided offset lookup."""
    assert _kernel.p7_edge_variants([7, 8, 9], [0, 4, 4, 7], [6, 0, 4, 0]).tolist() == [9, 7, 9, 7]
    assert _kernel.p7_edge_variants([7, 8, 9], [0, 4, 4, 7], count=7).tolist() == [7]*4 + [9]*3
    with pytest.raises(IndexError):
        _kernel.p7_edge_variants([7], [0, 4], [4])


def test_native_lower_median_including_empty_rows():
    """The lift uses the lower median and retains zero-size rows as zero-area boxes."""
    x, y, sizes = _kernel.p7_box_rings(np.array([[0, 0, 10, 20], [20, 0, 30, 10]]))
    assert _kernel.p7_median_box_area(x, y, [0, 4], sizes) == 100
    assert _kernel.p7_median_box_area(x, y, [0, 4, 8], [4, 4, 0]) == 100
    assert _kernel.p7_median_box_area([], [], [], []) == 0


def test_filters_keep_hierarchical_rows_without_array_bodies(tmp_path, monkeypatch):
    """A three-level read stays hierarchical while native row filters answer it."""
    import _gdsgen as g
    import davinci
    from davinci import _cpphier
    from davinci.settings import settings

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 10), (10, 10), (10, 0)]))
    mid = g.structure("MID", g.sref("LEAF", 0, 0) + g.sref("LEAF", 100, 0, angle=90))
    parent = g.structure("PARENT", g.sref("MID", 0, 0, reflect=True))
    top = g.structure("TOP", g.aref("PARENT", 0, 0, 2, 2, 300, 300))
    path = tmp_path / "native_rows.gds"
    path.write_bytes(g.library(leaf + mid + parent + top))
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    enabled = _cpphier.set_enabled(True)
    try:
        layout = davinci.Layout(str(path))
        layer = layout.read_layer(1, 0)
        monkeypatch.setattr(np, "flatnonzero", _fail)
        from davinci.cpproute import CppLayer

        view = _cpphier.hier_view(CppLayer.adopt(layer))
        assert isinstance(view, _cpphier.HierCppLayer)
        cases = (("squares", ()), ("with_bbox_min", (0.01,)),
                 ("without_bbox_min", (0.011, None)), ("with_bbox_max", (0.01,)),
                 ("without_bbox_max", (None, 0.01)), ("with_bbox_width", (None, 0.011)),
                 ("without_bbox_width", (0.011, None)), ("with_bbox_height", (0.01,)),
                 ("without_bbox_height", (0.011,)), ("with_area", (0.0001,)),
                 ("without_area", (0.0002,)))
        for name, args in cases:
            answer = getattr(view, name)(*args)
            assert isinstance(answer, _cpphier.HierCppLayer)
            assert answer._hier_rows().tolist() == view._hier_rows().tolist()
            assert _cpphier._HANDLE_SLOT.__get__(answer, CppLayer) is None
            assert answer.size == 8
        assert view.without_area(0.0001).is_empty()
        assert view.non_squares().is_empty()
    finally:
        _cpphier.set_enabled(enabled)
        settings.device = before


def test_native_result_buffers_outlive_handles():
    """Published columns retain their C++ owners after the producing objects are gone."""
    values = _kernel.p7_take([11, 13, 17], [2, 0])
    assert not values.flags.owndata
    assert values.base is not None
    gc.collect()
    assert values.tolist() == [17, 11]
    values[0] = 19
    assert values.tolist() == [19, 11]
    empty = _kernel.p7_constant(0, 7)
    assert empty.shape == (0,)
    assert empty.dtype == np.int64


@pytest.mark.parametrize("window,negate,expected", [
    ((None, None, False), False, [True, True, True]),
    ((10, 20, False), False, [False, True, False]),
    ((10, 20, False), True, [True, False, True]),
    ((10, 10, True), False, [False, True, False]),
])
def test_deferred_length_windows_are_native(window, negate, expected, monkeypatch):
    """Deferred-edge length masks use compiled inclusive and half-open comparisons."""
    from davinci._cppmeets import window_keeps

    monkeypatch.setattr(np, "ones", _fail)
    assert window_keeps(window, negate, np.array([5, 10, 20])).tolist() == expected


def test_plain_polygon_area_and_cut_decisions():
    """A sloped triangle retains floored half-area and projects when its bounding box is cut."""
    hierarchy = {"cell_count": 1, "tops": [0]}
    keys = ("s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
            "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")
    hierarchy.update({key: [] for key in keys})
    rows = {"x": np.array([0, 0, 3]), "y": np.array([0, 3, 0]), "sizes": [3], "cell": [0]}
    audit = _kernel.HierMergeAudit(hierarchy, rows, threads=1)
    native = _kernel.P7Rows(audit, [0])
    assert audit.row_kinds().tolist() == [2]
    assert native.window([0], "area", 4, 4, exact=True).tolist() == [True]
    assert native.squares([0]).tolist() == [False]
    stored, flat, refused = native.decide([0], [4], mode=1, share=1)
    assert stored.size == 0
    assert flat.tolist() == [0]
    assert not refused


def test_keyholed_frame_cover_stays_thin():
    """Rectangular-hole slab covers preserve the frame's area instead of filling its bounding box."""
    x = np.array([0, 0, 20, 20, 0, 4, 16, 16, 4, 4])
    y = np.array([0, 20, 20, 0, 0, 4, 4, 16, 16, 4])
    boxes = _cppboxes._cover_boxes(x, y, np.array([10]))
    cover = _kernel.Region.from_rings(0, *_cppboxes._box_rings(boxes), merge=True)
    assert cover.area() == 256


def test_meeting_and_boolean_commands_reach_native_decisions(tmp_path, monkeypatch):
    """Repeated nested rows remain stored while selections and partial booleans call native decisions."""
    import _gdsgen as g
    import davinci
    from davinci import _cpphier
    from davinci.cpproute import CppLayer, region_of
    from davinci.settings import settings

    leaves = g.boundary(1, 0, [(0, 0), (0, 10), (10, 10), (10, 0)])
    leaves += g.boundary(1, 0, [(20, 0), (20, 10), (30, 10), (30, 0)])
    leaves += g.boundary(2, 0, [(-1, -1), (-1, 11), (11, 11), (11, -1)])
    leaf = g.structure("LEAF", leaves)
    mid = g.structure("MID", g.sref("LEAF", 0, 0) + g.sref("LEAF", 100, 0, angle=90))
    parent = g.structure("PARENT", g.sref("MID", 0, 0, reflect=True))
    top = g.structure("TOP", g.aref("PARENT", 0, 0, 2, 2, 300, 300))
    path = tmp_path / "native_meets.gds"
    path.write_bytes(g.library(leaf + mid + parent + top))
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    enabled = _cpphier.set_enabled(True)
    calls = []

    class Traced:
        """Count calls into the real compiled decision handle."""

        def __init__(self, native):
            self.native = native

        def __getattr__(self, name):
            return getattr(self.native, name)

        def decide(self, *args, **kwargs):
            calls.append(kwargs.get("mode", 0))
            return self.native.decide(*args, **kwargs)

    try:
        layout = davinci.Layout(str(path))
        layer, other = layout.read_layer(1, 0), layout.read_layer(2, 0)
        view = _cpphier.hier_view(CppLayer.adopt(layer))
        assert isinstance(view, _cpphier.HierCppLayer)
        view._haudit.native = Traced(view._haudit.native)
        cases = (("interacting", 0), ("not_interacting", 20), ("not_outside", 0),
                 ("outside", 20), ("overlapping", 0), ("not_overlapping", 20))
        for name, x0 in cases:
            answer = getattr(view, name)(other)
            assert isinstance(answer, _cpphier.HierCppLayer)
            assert answer.size == 8
            assert answer._haudit.boxes[answer._hier_rows(), 0].tolist() == [x0]
            assert _cpphier._HANDLE_SLOT.__get__(answer, CppLayer) is None
        assert calls == [1]*6
        theirs = region_of(other)
        for op, x0 in (("and", 0), ("not", 20)):
            answer = view._hier_partial(other, op, theirs)
            assert isinstance(answer, _cpphier.HierCppLayer)
            assert answer.size == 8
            assert answer._haudit.boxes[answer._hier_rows(), 0].tolist() == [x0]
            assert _cpphier._HANDLE_SLOT.__get__(answer, CppLayer) is None
        assert calls == [1]*6 + [0, 0]
    finally:
        _cpphier.set_enabled(enabled)
        settings.device = before


def test_slab_intersections_do_not_overflow_at_int64_endpoints():
    """Convex rational intersections cover the full int64 rectangle without intermediate overflow."""
    low, high = -(2**63), 2**63-1
    x = np.array([low, low, high, high])
    y = np.array([low, high, high, low])
    assert _cppboxes._cover_boxes(x, y, np.array([4])).tolist() == [[low, low, high, high]]
