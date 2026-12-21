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
"""Row selection, deferred rectangle edges, hole counts and shrink routing."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_port_p7_rows import _audit
from test_py2cpp_full_py042 import read, rectangle, refused

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "_SIZED", [True])
    monkeypatch.setattr(hier, "MAX_FLAT_SHARE", 1.)


def same(column, values):
    np.testing.assert_array_equal(np.asarray(column), np.asarray(values, np.int64), strict=True)


@pytest.mark.parametrize("origin", [-(2**31), 2**31-24])
def test_zero_area_and_limit_extents(origin):
    boxes = [(origin+x, 0, origin+x+w, h) for x, w, h in [(0, 0, 3), (5, 4, 4), (12, 3, 0), (18, 2, 5)]]
    _, native = _audit(boxes)
    rows = np.array([3, 0, 1, 2, 3], np.int32)
    receiver = SimpleNamespace(_haudit=SimpleNamespace(native=native), _hier_rows=lambda: rows)
    present = hier.HierCppLayer._hier_present(receiver)
    same(present, [i for i in rows if boxes[i][0] < boxes[i][2] and boxes[i][1] < boxes[i][3]])


def measures(base):
    dims, rectangles, areas = [], [], []
    for start, end in zip(base.offsets, base.offsets[1:]):
        x, y = base.x[start:end].astype(np.int64), base.y[start:end].astype(np.int64)
        dims.append((int(x.max()-x.min()), int(y.max()-y.min())))
        area = abs(sum(int(a)*int(b)-int(c)*int(d) for a, b, c, d in zip(x, np.roll(y, -1), y, np.roll(x, -1))))
        areas.append(area)
        rectangles.append(area > 0 and area == 2*dims[-1][0]*dims[-1][1])
    return np.array(dims), np.array(rectangles), np.array(areas)


@pytest.mark.parametrize("wide,mirror", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("selection", [[], [0], [2, 1, 0, 1]])
def test_shape_and_window_commands(tmp_path, wide, mirror, selection):
    rings = [rectangle(0, 0, 4, 4), rectangle(20, 1, 28, 17), [(31, 3), (35, 11), (42, 4)]]
    _, layer = read(tmp_path / "measures.gds", rings, wide=wide, mirror=mirror)
    whole = hier.hier_view(layer)
    rows = np.array(selection, np.int64)
    view = whole._hier_subset(rows, None)
    dims, rect, areas = measures(layer._source)
    present = rows[areas[rows] > 0]
    same(view._hier_present(), present)
    seen, every = view._hier_rect_rows()
    same(seen, present)
    assert every == rect[present].all()
    square = rect[present] & (dims[present, 0] == dims[present, 1])
    lo, hi = 4, 9
    width = dims[present, 0]
    for name, args, mask in [("squares", (), square), ("non_squares", (), ~square),
                             ("with_bbox_width", (lo/1000, hi/1000), (lo <= width) & (width < hi)),
                             ("without_bbox_width", (lo/1000, hi/1000), (width < lo) | (width >= hi))]:
        before = hier._ANSWERED[name]
        same(getattr(view, name)(*args)._hier_rows(), present[mask])
        assert hier._ANSWERED[name] == before+1
    assert view._hier_usable() and hier._HANDLE_SLOT.__get__(view, CppLayer) is None
    edges = view.to_edges()
    if every:
        assert isinstance(edges, hier.HierCppEdges)
        assert edges._eaxes == (frozenset("hv") if present.size else frozenset())
    else:
        assert not isinstance(edges, hier.HierCppEdges)


@pytest.mark.parametrize("negate", [True, False])
@pytest.mark.parametrize("bounds", [(), (0,), (1,), (None, 1), (0, 0), (1, None)])
def test_hole_window_and_flat_part(tmp_path, bounds, negate):
    frame = [(0, 6), (0, 20), (20, 20), (20, 0), (0, 0), (0, 6),
             (6, 6), (14, 6), (14, 14), (6, 14), (6, 6)]
    _, layer = read(tmp_path / "hole.gds", [frame, rectangle(40, 0, 46, 8)])
    view = hier.hier_view(layer)
    name = "without_holes" if negate else "with_holes"
    got = getattr(view, name)(*bounds)

    def keep(count):
        if not bounds:
            return count >= 1
        if len(bounds) == 1:
            return count == bounds[0]
        low, high = bounds
        return (low is None or low <= count) and (high is None or count < high)

    areas = [20*20 - 8*8, 6*8]
    assert got._cpp_region().area() == 3*sum(area for count, area in zip([1, 0], areas) if keep(count) != negate)
    same(got._hier_rows(), np.asarray(view._hier_rows()) if keep(0) != negate else [])


@pytest.mark.parametrize("offset", [-8, -3, -1, 0, 1])
def test_sized_survivor_routes(tmp_path, offset):
    boxes = [(0, 0, 4, 6), (20, 0, 30, 12)]
    _, layer = read(tmp_path / "size.gds", [rectangle(*b) for b in boxes], mirror=True)
    view = hier.hier_view(layer)
    sides = [(right-left+2*offset, top-bottom+2*offset) for left, bottom, right, top in boxes]
    survivors = [(w, h) for w, h in sides if w > 0 and h > 0]
    before = hier._ANSWERED["sized: survivors on the route"]
    got = view.sized(offset/1000)
    assert hier._ANSWERED["sized: survivors on the route"] - before == int(0 < len(survivors) < len(boxes))
    if not survivors:
        same(got._hier_rows(), [])
        assert hier._HANDLE_SLOT.__get__(view, CppLayer) is None
    assert got._cpp_region().area() == 3*sum(w*h for w, h in survivors)


def test_select_and_refusal_order(tmp_path, monkeypatch):
    _, layer = read(tmp_path / "order.gds", [rectangle()])
    view = hier.hier_view(layer)
    rows = np.zeros(3, np.int64)
    keep = np.array([1, 0, 2], np.uint8)
    same(view._hier_select("squares", keep, rows)._hier_rows(), rows[keep != 0])
    refused(ValueError, "hier selection: mask count differs from rows", view._hier_select, "squares", [0], rows)
    bad = view._hier_subset(np.array([1], np.int64), None)
    refused(TypeError, "a per-row filter takes one bound (the exact form) or two (min, max) -- got 3",
            bad.with_bbox_width, "bad", 1, 2)
    refused(IndexError, "hier rows: row outside audit", bad.to_edges)
    monkeypatch.setattr(hier, "_ENABLED", [False])
    assert not bad._hier_usable()
    refused(IndexError, "hier rows: row outside audit", bad.to_edges)
    refused(TypeError, "sized takes one distance, two distances, or a distance and a mode, got 3 arguments",
            bad.sized, object(), object(), object())
