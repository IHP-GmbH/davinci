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
"""A join whose two operands hold their merged regions reads their union as its view, within the share.

The IHP metal fill rules read ``metal_drw.join(metal_filler)``: the deck
merges the drawn metal and the fill once in the parent of its table workers,
so both regions are held. Before, the join's merged view was built from
every row of both -- 10.8 M polygons on basilisk's metal1, 48 s and +7 GiB
at the worker's peak -- because ``_joined_view``'s share guard (1/64) refused
the pair (0.053). The share is 1/8 now: the union's clusters are split by
what can share a point, so the union of two held regions that lie apart
costs about its copies.

Held here, against KLayout: with both regions held the view is the union --
the merge of every row, counts and point set -- in either operand order; a
fill past the share, a fill whose region is not held and two operands holding
no region leave the view to be merged from the rows, as before, and nothing
is merged for the join; a join whose rows are not built is never built for
this.
"""
import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cppcmds, _kernel
from davinci.cpproute import JoinedRows

pytestmark = pytest.mark.host

#: The drawn layer: a cell of 25 x 20 boxes (300 wide, pitch 1000) placed four
#: times apart -- 2,000 merged polygons.
BOXES_X, BOXES_Y, SIDE, PITCH = 25, 20, 300, 1000
PLACEMENTS = [(0, 0), (60000, 0), (0, 60000), (60000, 60000)]
SQUARE = 200


def _box(x0, y0, x1, y1):
    return kdb.Box(x0, y0, x1, y1)


def _far_squares(count):
    """``count`` squares in a strip below every placement, meeting no box."""
    return [_box(i * 500, -5000, i * 500 + SQUARE, -5000 + SQUARE) for i in range(count)]  # loop-ok: fixture


#: Squares the boxes reach: one sharing an edge with a box, one inside a
#: box, one across a box's corner, and one bridging two boxes.
SPECIAL = [
    _box(SIDE, 100, SIDE + SQUARE, 100 + SQUARE),                       # abuts the first box's right edge
    _box(PITCH + 50, 50, PITCH + 50 + SQUARE, 50 + SQUARE),             # inside the second box
    _box(2 * PITCH + SIDE - 100, SIDE - 100, 2 * PITCH + SIDE + 100, SIDE + 100),  # across a corner
    _box(3 * PITCH + SIDE - 50, 100, 4 * PITCH + 50, 100 + SQUARE),     # bridges the fourth and fifth boxes
]


def _write_layout(path, fill, third=0):
    """The boxes (8/0) in a placed cell, the fill (8/22) and a third layer (8/23) flat at top."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, filler, other = layout.layer(8, 0), layout.layer(8, 22), layout.layer(8, 23)
    top, cell = layout.create_cell("TOP"), layout.create_cell("BOXES")
    for i in range(BOXES_X):  # loop-ok: fixture
        for j in range(BOXES_Y):  # loop-ok: fixture
            cell.shapes(drw).insert(_box(i * PITCH, j * PITCH, i * PITCH + SIDE, j * PITCH + SIDE))
    for dx, dy in PLACEMENTS:  # loop-ok: fixture
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, dx, dy)))
    for square in SPECIAL + _far_squares(fill - len(SPECIAL)):  # loop-ok: fixture
        top.shapes(filler).insert(square)
    for i in range(third):  # loop-ok: fixture
        top.shapes(other).insert(_box(i * 500, -9000, i * 500 + SQUARE, -9000 + SQUARE))
    layout.write(str(path))
    return layout


def _kl_rows(layout, *layers):
    """KLayout's merged region over the top cell's shapes of ``layers``, flat."""
    top = layout.top_cell()
    region = kdb.Region()
    for layer, datatype in layers:  # loop-ok: layers
        region += kdb.Region(top.begin_shapes_rec(layout.layer(layer, datatype)))
    return region.merged()


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (no holes here), merged."""
    x, y, sizes = (np.asarray(c) for c in region.rings())
    out = kdb.Region()
    start = 0
    for n in sizes.tolist():  # loop-ok: polygons
        out.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(start, start + n)]))
        start += n
    return out.merged()


def _same(view, reference):
    """Whether a flat-engine region and a KLayout region hold the same polygons."""
    ours = _kl_of(view)
    return ours.count() == reference.count() == view.count() and (ours ^ reference).is_empty()


def _tasks():
    return _kernel._boolean_task_counts()[0]


class TestTwoHeldRegionsAreUnited:
    """The drawn layer's and the fill's regions held, the fill within the share: the view is their union."""

    @pytest.mark.parametrize("fill_first", [False, True])
    def test_the_view_is_the_union_of_the_two_held_regions(self, tmp_path, fill_first):
        gds = tmp_path / "fill.gds"
        kl = _write_layout(gds, fill=100)
        layout = davinci.Layout(str(gds))
        drw, fill = layout.read_layer(8, 0), layout.read_layer(8, 22)
        assert drw._cpp_region().count() == BOXES_X * BOXES_Y * len(PLACEMENTS)
        assert fill._cpp_region().count() == 100
        tasks = _tasks()
        joined = fill.join(drw) if fill_first else drw.join(fill)
        assert isinstance(joined._mhandle, _kernel.Region), "the view is the union, not a later merge of the rows"
        assert _tasks() > tasks, "the union ran its tasks"
        assert _same(joined._cpp_region(), _kl_rows(kl, (8, 0), (8, 22)))
        assert len(joined._cpp_rings()[2]) == BOXES_X * BOXES_Y * len(PLACEMENTS) + 100, "the rows: every operand's"

    def test_a_fill_past_the_share_is_merged_from_the_rows_as_before(self, tmp_path):
        gds = tmp_path / "big_fill.gds"
        kl = _write_layout(gds, fill=300)
        layout = davinci.Layout(str(gds))
        drw, fill = layout.read_layer(8, 0), layout.read_layer(8, 22)
        drw._cpp_region(), fill._cpp_region()
        joined = drw.join(fill)
        assert joined._mhandle is False, "300 polygons against 2,000 is past 1/8"
        assert _same(joined._cpp_region(), _kl_rows(kl, (8, 0), (8, 22)))

    def test_a_fill_holding_no_region_is_not_merged_for_the_join(self, tmp_path):
        gds = tmp_path / "unheld_fill.gds"
        kl = _write_layout(gds, fill=100)
        layout = davinci.Layout(str(gds))
        drw, fill = layout.read_layer(8, 0), layout.read_layer(8, 22)
        drw._cpp_region()
        joined = drw.join(fill)
        assert _cppcmds._held_region(fill) is None, "a region is never made for the join"
        assert joined._mhandle is False
        assert _same(joined._cpp_region(), _kl_rows(kl, (8, 0), (8, 22)))
        assert _cppcmds._held_region(fill) is None, "the view was merged from the rows"

    def test_two_operands_holding_no_region_merge_nothing(self, tmp_path):
        gds = tmp_path / "neither.gds"
        kl = _write_layout(gds, fill=100)
        layout = davinci.Layout(str(gds))
        drw, fill = layout.read_layer(8, 0), layout.read_layer(8, 22)
        joined = drw.join(fill)
        assert _cppcmds._held_region(drw) is None and _cppcmds._held_region(fill) is None
        assert joined._mhandle is False
        assert _same(joined._cpp_region(), _kl_rows(kl, (8, 0), (8, 22)))

    def test_a_join_whose_rows_are_not_built_is_not_built_for_this(self, tmp_path):
        gds = tmp_path / "chain.gds"
        kl = _write_layout(gds, fill=60, third=40)
        layout = davinci.Layout(str(gds))
        drw, fill, other = layout.read_layer(8, 0), layout.read_layer(8, 22), layout.read_layer(8, 23)
        inner = fill.join(other)
        assert isinstance(inner, JoinedRows) and not inner.rows_built()
        drw._cpp_region()
        outer = drw.join(inner)
        assert not inner.rows_built(), "a pending join is never built to be united with another operand"
        assert outer._mhandle is False
        assert _same(outer._cpp_region(), _kl_rows(kl, (8, 0), (8, 22), (8, 23)))

    def test_the_share_admits_the_fill_rules_and_refuses_operands_of_a_size(self):
        assert _cppcmds._JOIN_UNION_SHARE == 1 / 8
        assert 545_992 <= 10_273_794 * _cppcmds._JOIN_UNION_SHARE, "basilisk metal1: the fill against the drawn metal"
        assert not (3 <= 4 * _cppcmds._JOIN_UNION_SHARE), "two operands of a size are not united"
