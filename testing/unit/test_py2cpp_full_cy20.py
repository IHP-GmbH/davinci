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
"""Region stream admission, ownership and readback on the host."""

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci._kernel import Region
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
KEY = (27 << 16) | 4
BUILDERS = ("from_rings", "from_spans", "from_merged_rings")
EXPORTS = ("rings", "vertex_keyhole_rings", "hull_and_hole_rings")
STALE = ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
         "that is now released. Read it again to get a live layer.")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """Read the host columns regardless of the session's device."""
    monkeypatch.setattr(settings, "device", "cpu")


def _box(left=0, bottom=0, right=12, top=8):
    """A box in the product's clockwise order, starting at its lower left."""
    return [(left, bottom), (left, top), (right, top), (right, bottom)]


def _columns(rings, dtype=np.int64, size_dtype=np.int64):
    """Write each ring's ordered vertices to detached columns."""
    points = np.asarray([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return (points[:, 0].copy(), points[:, 1].copy(),
            np.array([len(ring) for ring in rings], dtype=size_dtype))


def _clockwise(ring):
    """The winding read by an unsettled stream."""
    twice_area = sum(x * v - y * u for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1]))
    return ring[::-1] if twice_area > 0 else ring


def _check_stream(actual, want_rings):
    """Compare every coordinate, row position, shape and dtype."""
    assert isinstance(actual, tuple) and len(actual) == 3
    for column, expected in zip(actual, _columns(want_rings)):
        assert isinstance(column, np.ndarray) and column.dtype == np.int64
        assert column.flags.writeable and column.flags.c_contiguous
        np.testing.assert_array_equal(column, expected)


def _check_region(region, rows):
    """Disjoint hulls have one exported ring each and no stitched cuts."""
    assert isinstance(region, Region) and region.layer_key == KEY
    assert region.count() == len(rows)
    for name in EXPORTS:
        _check_stream(getattr(region, name)(), rows)


def _strided(column):
    """Store the input at every other position of a reversed view."""
    backing = np.empty((2 * len(column),), dtype=column.dtype)
    view = backing[::-2]
    view[:] = column
    return view


@pytest.mark.parametrize("builder", BUILDERS)
def test_empty(builder):
    """Empty coordinates may have different, non-integer widths."""
    region = getattr(Region, builder)(
        KEY, np.empty(0, np.float32), np.empty(0, np.uint32), [])
    _check_region(region, [])
    assert region.build_counts() == ((0, 0) if builder == "from_spans" else None)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("dtype,left", [
    (np.int16, -13), (np.int32, -(1 << 31)), (np.int32, (1 << 31) - 13),
    (np.int64, 1 << 33), (np.dtype(">i4"), 5),
])
def test_one_rectangle(builder, dtype, left):
    """Columns may be strided, byteswapped or widened at admission."""
    ring = _box(left, -4, left + 12, 6)
    cols = tuple(map(_strided, _columns([ring], dtype, np.uint32)))
    region = getattr(Region, builder)(KEY, *cols)
    for c in cols:
        c.fill(0)
    _check_region(region, [ring])
    assert region.build_counts() == ((1, 4) if builder == "from_spans" else None)


def test_join_keeps_duplicates_and_winding():
    """An unmerged region holds a clockwise row per input, in input order."""
    first = _box()
    second = _box(21, -1, 31, 5)[::-1]
    rows = [second, first, second]
    region = Region.from_rings(KEY, *_columns(rows), merge=False)
    _check_region(region, [_clockwise(ring) for ring in rows])
    # Selection is in source order and repeated row indices name one row.
    _check_region(region.select([2, 0, 0]), [_clockwise(rows[i]) for i in (0, 2)])


@pytest.mark.parametrize("merged", [True, False])
def test_subset_keeps_merged_state(merged):
    """A relation can consume a merged subset with its source already released."""
    rows = [_box(), _box(21, 0, 23, 2)]
    selected = [ring for ring in rows
                if 5 <= (ring[2][0] - ring[0][0]) * (ring[2][1] - ring[0][1]) < 100]
    source = Region.from_rings(KEY, *_columns(rows), merge=merged)
    subset = source.with_area(5, 100)
    del source
    _assert_rectangle(subset, selected[0])
    partner = Region.from_merged_rings(KEY, *_columns(rows))
    shared = subset.rows_sharing_area(partner, False)
    if merged:
        np.testing.assert_array_equal(shared, np.arange(len(selected), dtype=np.int64))
    else:
        assert shared is None


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_span_clusters_preserve_first_appearance(dtype):
    """An isolated rectangle covers the duplicates in its cluster."""
    first, second = _box(30, 3, 34, 9), _box()[::-1]
    rows = [first, second, first, second]
    expected = [_clockwise(r) for i, r in enumerate(rows) if r not in rows[:i]]
    region = Region.from_spans(KEY, *_columns(rows, dtype, np.uint32))
    _check_region(region, expected)
    assert region.build_counts() == (len(expected), sum(map(len, expected)))


@pytest.mark.parametrize("builder", BUILDERS)
def test_unsigned_coordinates_cast_in_builder_order(builder):
    """Ring admission checks unsigned bounds, span and merged builds cast first."""
    ring = _box(-7, -4, 9, 12)
    x, y, sizes = _columns([ring])
    x, y = x.astype(np.uint64), y.astype(np.uint64)
    if builder == "from_rings":
        with pytest.raises(ValueError) as caught:
            Region.from_rings(KEY, x, y, sizes)
        assert type(caught.value) is ValueError
        assert str(caught.value) == "ring stream: a x coordinate beyond +-2**60, the geometry core's range"
    else:
        _check_region(getattr(Region, builder)(KEY, x, y, sizes), [ring])


def _assert_rectangle(region, row):
    """Match the clockwise cycle when clipping chooses a new starting corner."""
    x, y, sizes = region.rings()
    assert x.dtype == y.dtype == sizes.dtype == np.int64
    assert sizes.tolist() == [4] and region.count() == 1
    points = list(zip(x.tolist(), y.tolist()))
    start = points.index(row[0])
    assert points[start:] + points[:start] == row


def test_merged_ring_build_removes_duplicates():
    """An oppositely wound duplicate contributes the same covered rectangle."""
    ring = _box()
    region = Region.from_rings(KEY, *_columns([ring, ring[::-1]]), merge=True)
    _assert_rectangle(region, ring)
    assert region.build_counts() is None


def _stitch_box(hull, hole):
    """Walk the clockwise box, inserting its hole at the leftward row cut."""
    first = hole.index(min(hole))
    landing = (hull[0][0], hole[first][1])
    return hull[:1] + [landing] + hole[first:] + hole[:first + 1] + [landing] + hull[1:]


def test_hole_and_stranded_row():
    """Only a counter-clockwise ring with a containing hull becomes a hole."""
    hull = _box(0, 0, 18, 12)
    hole = _box(2, 3, 9, 8)[::-1]
    second = _box(20, 8, 22, 11)
    outside = _box(23, 23, 30, 30)[::-1]
    # The merged builder historically casts each column sequentially to int64.
    cols = _columns([hull, hole, outside, second], np.float64, np.uint16)
    region = Region.from_merged_rings(KEY, cols[0] + .5, cols[1], cols[2])
    assert region.count() == 2
    subset = region.select([0, 0])
    assert subset.layer_key == KEY and subset.build_counts() is None
    _check_stream(region.hull_and_hole_rings(), [hull, hole, second])
    _check_stream(subset.hull_and_hole_rings(), [hull, hole])
    expected = [_stitch_box(hull, hole), second]
    _check_stream(region.rings(), expected)
    _check_stream(region.vertex_keyhole_rings(1), expected)
    for export in EXPORTS:
        cols = getattr(region, export)()
        for c in cols:
            c.fill(-1)
        _check_stream(getattr(region, export)(),
                      [hull, hole, second] if export == "hull_and_hole_rings" else expected)


def test_span_preserves_hole_only_when_wound():
    """A settled span uses winding, an unsettled span makes each ring positive."""
    hull, hole = _box(), _box(2, 2, 7, 6)[::-1]
    cols = _columns([hull, hole], np.int32)
    for clockwise in (False, True):
        region = Region.from_spans(KEY, *cols, clockwise=clockwise)
        assert region.count() == 1 and region.build_counts() == (1, 8 if clockwise else 4)
        assert region.exact_area() == 12 * 8 - (5 * 4 if clockwise else 0)


def test_keyhole_work_bound_for_one_sloped_edge():
    """One hole on a sloped hull costs the number of vertices in both rings."""
    hull = [(0, 0), (0, 12), (14, 18), (18, 0)]
    hole = _box(3, 4, 7, 8)[::-1]
    region = Region.from_merged_rings(KEY, *_columns([hull, hole]))
    visits = len(hull) + len(hole)
    assert region.vertex_keyhole_rings(visits - 1) is None
    _check_stream(region.vertex_keyhole_rings(visits), [_stitch_box(hull, hole)])


def _extent(row):
    """Return a ring's closed bounding rectangle."""
    x, y = zip(*row)
    return min(x), min(y), max(x), max(y)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("op", [None, "near", "and", "not"])
def test_reach_splits_by_box_or_outline(dtype, op):
    """Every row here lies strictly inside or strictly outside the partner box."""
    window = _box(0, 0, 100, 100)
    rows = [_box(110, 5, 112, 15), _box(5, 5, 12, 19), _box(-9, 5, -4, 15)]
    left, bottom, right, top = _extent(window)
    within = [r for r in rows if all(left < x < right and bottom < y < top for x, y in r)]
    apart = [r for r in rows if r not in within]
    partner = Region.from_merged_rings(KEY, *_columns([window]))
    cols = _columns(rows, dtype)
    answer = Region.split_spans_by_reach(KEY, *cols, partner, len(within), op=op)
    if op == "near":
        _check_region(answer, within)
    elif op is None:
        _check_region(answer[0], apart)
        _check_region(answer[1], within)
    else:
        _check_region(answer[0], within if op == "and" else apart)
        assert answer[1] is (False if op == "and" else None)
    assert Region.split_spans_by_reach(
        KEY, *cols, partner, len(within) - 1, op=op, by_outline=False) is None


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("by_outline", [True, False])
def test_reach_crossing_boundary(op, by_outline):
    """A single vertical clipping edge cuts the subject into two rectangles."""
    row, window = _box(-4, 1, 4, 5), _box(0, -1, 10, 12)
    left, bottom, right, top = _extent(row)
    cut = _extent(window)[0]
    expected = _box(cut, bottom, right, top) if op == "and" else _box(left, bottom, cut, top)
    partner = Region.from_merged_rings(KEY, *_columns([window]))
    cols = _columns([row], np.int32)
    assert Region.split_spans_by_reach(KEY, *cols, partner, 0, op=op, by_outline=by_outline) is None
    pieces, view = Region.split_spans_by_reach(KEY, *cols, partner, 1, op=op, by_outline=by_outline)
    _assert_rectangle(pieces, expected)
    assert view is None


def _admit(builder, x, y, sizes, **kwargs):
    """Use the same stream for the build and split admission contracts."""
    if builder == "split_spans_by_reach":
        return Region.split_spans_by_reach(KEY, x, y, sizes, Region.empty(KEY), 1, **kwargs)
    return getattr(Region, builder)(KEY, x, y, sizes, **kwargs)


SPAN_BUILDERS = ("from_spans", "split_spans_by_reach")


@pytest.mark.parametrize("builder", SPAN_BUILDERS)
@pytest.mark.parametrize("x,y,sizes,error,message", [
    ([[1.5]], [0.5], [-1], ValueError, "ring stream: x must be 1-D, not 2-D"),
    ([0], [0.5], [[-1]], TypeError, "ring stream: y must hold integers, not float64"),
    (np.zeros(2, np.int32), [0], [[-1]], ValueError, "ring stream: sizes must be 1-D, not 2-D"),
    (np.zeros(2, np.int32), [0], [-1], ValueError, "ring stream: x and y have 2 and 1 vertices"),
    (np.zeros(1, np.int32), np.zeros(1, np.int64), [-1], TypeError,
     "ring stream: x and y share one width, not int32 and int64"),
    ([1 << 61], [0], [-1], ValueError, "bridge: a ring size is negative"),
    ([1 << 61], [0], [2], ValueError, "bridge: ring sizes add up to 2 vertices, the columns hold 1"),
    ([1 << 61], [0], [1 << 62] * 4, ValueError, "bridge: ring sizes overflow"),
    ([1 << 61], [0], [1], OverflowError, "bridge: a ring coordinate is beyond +-2^60, the geometry core's range"),
])
def test_span_error_order(builder, x, y, sizes, error, message):
    """Rank and dtype precede lengths, then width, tiling and the coordinate range."""
    with pytest.raises(error) as caught:
        _admit(builder, x, y, sizes)
    assert type(caught.value) is error and str(caught.value) == message


@pytest.mark.parametrize("builder", ["from_rings", *SPAN_BUILDERS])
@pytest.mark.parametrize("change,error,message", [
    ("dtype", TypeError, "ring stream: x and y share one width, not uint32 and int32"),
    ("shape", ValueError, "ring stream: x and y have 2 and 4 vertices"),
])
def test_later_array_conversion_can_change_an_earlier_column(builder, change, error, message):
    """Rank is checked on arrival, then lengths and widths after parsing sizes."""
    x, y, sizes = _columns([_box()], np.int32)

    class LateSizes:
        def __array__(self, dtype=None, copy=None):
            if change == "shape":
                set_header(x, shape=(2, 2))
            else:
                set_header(x, dtype=np.uint32)
            return np.asarray(sizes, dtype=dtype)

    with pytest.raises(error) as caught:
        _admit(builder, x, y, LateSizes())
    assert type(caught.value) is error and str(caught.value) == message


@pytest.mark.parametrize("builder,x,y,sizes,error,message", [
    ("split_spans_by_reach", [[0]], [], [-1], ValueError, "a boolean by reach is 'and' or 'not', not 'xor'"),
    ("from_rings", np.zeros(2, np.int32), np.zeros(1, np.int64), [-1], TypeError,
     "ring stream: x and y share one width, not int32 and int64"),
    ("from_rings", [1 << 61], [1 << 61], [-1], ValueError,
     "ring stream: a x coordinate beyond +-2**60, the geometry core's range"),
    ("from_merged_rings", [[1]], ["bad"], [], ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)"),
    ("from_merged_rings", [1 << 61], [0, 1], [-1], ValueError, "ring stream: x and y have 1 and 2 vertices"),
    ("from_merged_rings", [1 << 61], [0], [-1], ValueError, "bridge: a negative ring size"),
    ("from_merged_rings", [1 << 61], [0], [2], ValueError, "bridge: ring sizes do not tile the columns"),
    ("from_merged_rings", [1 << 61], [0], [1], OverflowError, "bridge: a coordinate past +-2^60"),
])
def test_builder_specific_admission(builder, x, y, sizes, error, message):
    """The three builders have distinct refusal contracts."""
    with pytest.raises(error) as caught:
        _admit(builder, x, y, sizes, **({"op": "xor"} if builder in SPAN_BUILDERS else {}))
    assert type(caught.value) is error and str(caught.value) == message


@pytest.mark.parametrize("builder", BUILDERS)
def test_readonly_admission_order(builder):
    """A ring build needs writable views after conversion, a span reads const views."""
    x, y, sizes = _columns([_box()])
    x.setflags(write=False)
    if builder == "from_spans":
        _check_region(_admit(builder, x, y, sizes), [_box()])
        return
    with pytest.raises(ValueError) as caught:
        _admit(builder, x, y, [-1])
    msg = ("ring stream: a ring size is negative" if builder == "from_rings"
           else "buffer source array is read-only")
    assert type(caught.value) is ValueError and str(caught.value) == msg
    with pytest.raises(ValueError) as caught:
        _admit(builder, x, y, sizes)
    assert type(caught.value) is ValueError and str(caught.value) == "buffer source array is read-only"


@pytest.mark.parametrize("builder", [*BUILDERS, "split_spans_by_reach"])
def test_native_read_columns(builder, tmp_path):
    """A result survives release, and every subsequent admission rejects the old pin."""
    ring = _box(4, 2, 100, 33)
    path = tmp_path / "read.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, ring))))
    layout = davinci.Layout(str(path))
    read = layout.read_layer(1)
    tokens = tuple(layout._column_token(1, 0, n) for n in ("x", "y", "sizes"))
    expected = [list(zip(read.x.tolist(), read.y.tolist()))]
    held = []
    for cols in (tokens, (tokens[0], read.y, tokens[2]), (read.x, tokens[1], read.sizes)):
        answer = _admit(builder, *cols)
        held.append(answer[0] if builder == "split_spans_by_reach" else answer)
    assert layout._forget(1, 0, "polygon")
    del read, layout
    for region in held:
        _check_region(region, expected)
    with pytest.raises(RuntimeError) as caught:
        _admit(builder, *tokens)
    assert type(caught.value) is RuntimeError and str(caught.value) == STALE
