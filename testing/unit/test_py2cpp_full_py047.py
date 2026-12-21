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
"""Placed row relations, partial booleans, absorbed joins and tile ownership."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_join, _kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_port_p7_rows import _audit
from test_py2cpp_full_cy25 import _columns
from test_py2cpp_full_py042 import read, rectangle, refused

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "MAX_FLAT_SHARE", 1.)


def placed(box, i, mirror):
    x0, y0, x1, y1 = box
    y0, y1 = (-y1, -y0) if mirror else (y0, y1)
    return 200+100*i+x0, 50+y0, 200+100*i+x1, 50+y1


def cells(boxes):
    return {(x, y) for left, bottom, right, top in boxes for x in range(left, right) for y in range(bottom, top)}


def relation(box, partners, closed):
    left, bottom, right, top = box
    for x0, y0, x1, y1 in partners:
        if x0 < left and y0 < bottom and x1 > right and y1 > top:
            return 1
        w, h = min(right, x1)-max(left, x0), min(top, y1)-max(bottom, y0)
        if min(w, h) > 0 or (closed and min(w, h) == 0):
            return 4
    return 2


def region_layer(like, boxes, dtype=np.int64):
    columns = _columns([rectangle(*box) for box in boxes], dtype)
    region = _kernel.Region.from_rings(1, columns["x"], columns["y"], columns["sizes"])
    return CppLayer.born("polygon", like, region)


def operands(path, mirror):
    boxes = [(x, 0, x+4, 4) for x in (0, 10, 20, 30, 40)]
    _, read_layer = read(path, [rectangle(*box) for box in boxes], mirror=mirror, wide=mirror)
    view = hier.hier_view(read_layer)
    images = [[placed(box, i, mirror) for i in range(3)] for box in boxes]
    partners = [placed(box, i, mirror) for i in range(3) for box in [(-1, -2, 6, 6), (12, -2, 17, 7), (24, 0, 26, 4)]]
    # Only one occurrence of the last row is enclosed.
    partners.append(placed((29, -2, 35, 6), 0, mirror))
    return view, region_layer(view, partners, np.int32), images, partners


def bits_for(images, partners, closed):
    return np.array([np.bitwise_or.reduce([relation(b, partners, closed) for b in copies]) for copies in images],
                    dtype=np.uint8)


@pytest.mark.parametrize("closed", [False, True])
def test_wound_frame_and_hole(tmp_path, closed):
    boxes = [(2, 2, 4, 4), (8, 8, 10, 10), (15, 8, 17, 10), (12, 12, 16, 15), (30, 1, 32, 4)]
    _, layer = read(tmp_path / "frame.gds", [rectangle(*b) for b in boxes], copies=1)
    view = hier.hier_view(layer)
    outer = placed((0, 0, 20, 20), 0, False)
    hole = placed((6, 6, 16, 16), 0, False)
    columns = _columns([rectangle(*outer), rectangle(*hole)[::-1]], np.int32)
    region = _kernel.Region.from_spans(1, columns["x"], columns["y"], columns["sizes"].astype(np.int64),
                                       clockwise=True)
    partner = CppLayer.born("polygon", view, region)
    rows = np.asarray(view._hier_rows())
    np.testing.assert_array_equal(rows, np.arange(len(boxes), dtype=np.int64), strict=True)
    frame = cells([outer]) - cells([hole])
    flags = []
    for box in boxes:
        image = placed(box, 0, False)
        footprint = cells([image])
        if closed and relation(image, [hole], True) == 4:
            flags.append(4)
        else:
            flags.append(1 if footprint <= frame else 4 if footprint & frame else 2)
    if closed:
        got = view._hier_relate_piece(partner, rows)
        np.testing.assert_array_equal(np.asarray(got), np.array(flags, np.int64)[rows], strict=True)
    else:
        answer = view._hier_partial(partner, "and", region)
        np.testing.assert_array_equal(np.asarray(answer._hier_rows()), rows[np.array(flags)[rows] == 1], strict=True)
        want = cells([placed(b, 0, False) for b in boxes]) & frame
        assert answer._cpp_region().area() == len(want)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("supplied", [False, True])
def test_partial_boolean(tmp_path, mirror, op, supplied):
    view, other, images, partners = operands(tmp_path / "partial.gds", mirror)
    bits = bits_for(images, partners, False)
    rows = np.asarray(view._hier_rows())
    flat = ~np.isin(bits[rows], [0, 1, 2])
    kept = rows[~flat & (bits[rows] != (1 if op == "not" else 2))]
    before = hier._ANSWERED["partial rows flat"]
    got = view._hier_partial(other, op, None if supplied else other._handle, bits if supplied else None)
    np.testing.assert_array_equal(np.asarray(got._hier_rows()), kept, strict=True)
    assert hier._ANSWERED["partial rows flat"] - before == flat.sum()
    mine, theirs = cells([box for copies in images for box in copies]), cells(partners)
    want = mine & theirs if op == "and" else mine - theirs
    assert got._cpp_region().area() == len(want)


@pytest.mark.parametrize("deferred", [True, False])
def test_join_absorption_and_forget(tmp_path, monkeypatch, deferred):
    monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
    view, other, images, partners = operands(tmp_path / "join.gds", True)
    rows = np.array([3, 2, 1, 0, 1], np.int32)
    bits = bits_for(images, partners, True)
    related = view._hier_relate_piece(other, rows)
    np.testing.assert_array_equal(np.asarray(related), bits[rows].astype(np.int64), strict=True)
    assert view._hier_relate_piece(region_layer(view, []), rows) is None
    before = hier._ANSWERED["join rows flat"]
    answer = view.join(other)
    if deferred:
        assert answer._waiting() == (other,) and hier._ANSWERED["join rows flat"] == before
    expected = np.flatnonzero(bits == 2)
    np.testing.assert_array_equal(np.asarray(answer._hier_rows()), expected, strict=True)
    assert hier._ANSWERED["join rows flat"] - before == np.count_nonzero(~np.isin(bits, [0, 1, 2]))
    assert view.forget() is None and view._hier_usable()
    all_boxes = [b for copies in images for b in copies]
    assert answer._cpp_region().area() == len(cells(all_boxes) | cells(partners))
    assert hier._HANDLE_SLOT.__get__(answer, CppLayer) is None
    assert answer._handle.count() == len(all_boxes) + len(partners)
    answer.forget()
    assert not view._hier_usable()


def test_partial_refusal_order_and_twin_closure(tmp_path, monkeypatch):
    rings = [rectangle(), rectangle(), rectangle(33, 0, 37, 4)]
    _, layer = read(tmp_path / "twins.gds", rings)
    view = hier.hier_view(layer)
    rows = np.asarray(view._hier_rows())
    marks = np.array([4, 2, 1], np.uint8)
    partner = region_layer(view, [])
    monkeypatch.setattr(hier, "MAX_FLAT_SHARE", .5)
    monkeypatch.setattr(hier, "PARTIAL_GIVE_UP", 1)
    refused(IndexError, "row outside column", view._hier_partial, partner, "and", None, marks[:1])
    before = hier._REFUSED["partial boolean: most goes flat"]
    assert view._hier_partial(partner, "and", None, marks) is None and view._haudit.flat_partials == 0
    assert view._hier_partial(partner, "and", partner._handle, marks) is None and view._haudit.flat_partials == 1
    assert hier._REFUSED["partial boolean: most goes flat"] == before+2
    given_up = hier._REFUSED["partial boolean: given up on this read"]
    assert view._hier_partial(partner, "and", None, marks[:0]) is None
    assert hier._REFUSED["partial boolean: given up on this read"] == given_up+1
    view._haudit.flat_partials = 0
    monkeypatch.setattr(hier, "MAX_FLAT_SHARE", 1.)
    answer = view._hier_partial(partner, "and", None, marks)
    twin_boxes = np.asarray(view._haudit.boxes)
    flat = (twin_boxes == twin_boxes[0]).all(axis=1)
    np.testing.assert_array_equal(np.asarray(answer._hier_rows()), rows[~flat & (marks[rows] != 2)], strict=True)


def test_projection_beside_existing_part(tmp_path):
    view, _, images, _ = operands(tmp_path / "parts.gds", True)
    apart = [(601, -20, 611, -17)]
    part = region_layer(view, apart, np.int32)
    subset = view._hier_subset(np.array([0, 1], np.int64), part)
    assert subset._hier_part_with(np.empty(0, np.int64)) is part
    projected = subset._hier_part_with(np.array([1, 1], np.int64))
    assert projected._cpp_region().area() == len(cells(apart + images[1]))
    assert hier._HANDLE_SLOT.__get__(subset, CppLayer) is None


def test_region_span_refusal_and_operand_cache(tmp_path):
    view, _, _, _ = operands(tmp_path / "limits.gds", False)
    limit = 2**31
    partner = region_layer(view, [(-limit, 0, -limit+2, 2), (limit, 0, limit+2, 2)])
    saved = partner._handle, partner._mhandle
    refused(IndexError, "hier rows: row outside audit", view._hier_relate_piece, partner, [-1])
    refused(ValueError, "EdgeGrid: the region spans 2^32 or more", view._hier_relate_piece, partner, [0])
    before = hier._REFUSED["partial boolean: other not related"]
    assert view._hier_partial(partner, "and", partner._handle) is None
    assert hier._REFUSED["partial boolean: other not related"] == before+1
    assert partner._handle is saved[0] and partner._mhandle is saved[1]


@pytest.mark.parametrize("shift", [-(2**31), 2**31-50])
def test_tiles_and_refusal_order(monkeypatch, shift):
    boxes = [(shift+x, 0, shift+x+2, 4) for x in (0, 10, 20)]
    rows = np.array([2, 0, 0], np.int64)
    audit, native = _audit(boxes)
    view = SimpleNamespace(_haudit=SimpleNamespace(impl=audit, native=native))
    tiles = hier.HierCppLayer._hier_tiles
    monkeypatch.setattr(hier, "TILE_IMAGES", 100)
    partners = np.array([boxes[2], boxes[2], (shift-10, 0, shift-7, 4)], np.int64)
    batches = list(tiles(view, rows, 0, partners))
    assert len(batches) == 1
    tile, found, near = batches[0]
    expected_tile = (min(b[0] for b in boxes), 0, max(b[2] for b in boxes)+1, 5)
    assert tile == expected_tile
    np.testing.assert_array_equal(near, np.flatnonzero(partners[:, 2] >= tile[0]), strict=True)
    np.testing.assert_array_equal(found, np.asarray([boxes[r] for r in sorted(set(rows))], np.int64), strict=True)
    assert list(tiles(view, rows[:0], 0, partners)) == []
    refused(IndexError, "hier rows: row outside audit", tiles, view, [99], -1, [[1, 0]])
    refused(ValueError, "hier boxes must have four columns", tiles, view, rows, -1, [[1, 0]])
    refused(ValueError, "invalid tile settings", tiles, view, rows, -1, partners)
