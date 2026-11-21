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
"""Merged semantics -- every command reads a polygon layer's MERGED rows.

THE MODEL IS THE REFERENCE'S ``merged_semantics``, measured live here
against KLayout 0.30.9 on the same file: ``edges`` are the merged
polygons' boundaries, an ``area`` window is a merged polygon's, a
selection keeps or drops a merged polygon, a COUNT is over merged
argument polygons, a ``join`` is merged by the next command, and
``raw()`` restores the rows as drawn. Four more facts ride with it,
each one a GF180 regression row: a keyhole's CUT LINE is not a boundary
(``edges``, ``inside``, ``covering``, ``interacting(edges)``); two
shapes touching at ONE POINT merge into one polygon; a square whose
outline IS a ring's outer boundary is not ``inside`` the ring; and
``extents``/``extended`` hand back one polygon per input row, unmerged.
"""

import klayout.db as kdb
import pytest

import davinci


U = 1000


def _box(layer, d, x0, y0, x1, y1, top, lay):
    top.shapes(lay.layer(layer, d)).insert(kdb.Box(x0, y0, x1, y1))


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    """One layout with every fixture above on its own layer."""
    lay = kdb.Layout()
    lay.dbu = 0.001
    top = lay.create_cell("TOP")
    # 1/0: two overlapping boxes and a far box; 2/0: touches the second
    _box(1, 0, 0, 0, 1000, 1000, top, lay)
    _box(1, 0, 500, 0, 1500, 1000, top, lay)
    _box(1, 0, 5000, 0, 6000, 1000, top, lay)
    _box(2, 0, 1400, 400, 1600, 600, top, lay)
    # 3/0: two ABUTTING boxes; 4/0: a span over both
    _box(3, 0, 0, 0, 1000, 1000, top, lay)
    _box(3, 0, 1000, 0, 2000, 1000, top, lay)
    _box(4, 0, 200, 200, 1800, 800, top, lay)
    # 5/0: an L and the square in its notch
    top.shapes(lay.layer(5, 0)).insert(kdb.Polygon([
        kdb.Point(0, 0), kdb.Point(2000, 0), kdb.Point(2000, 500),
        kdb.Point(500, 500), kdb.Point(500, 2000), kdb.Point(0, 2000)]))
    _box(5, 0, 1000, 1000, 1500, 1500, top, lay)
    # 6/0: a container; 7/0: two abutting boxes it covers
    _box(6, 0, 0, 0, 2000, 1000, top, lay)
    _box(7, 0, 100, 100, 1000, 900, top, lay)
    _box(7, 0, 1000, 100, 1900, 900, top, lay)
    # 8/0: a donut in the reference's keyhole form; 9/0: a bar in its
    # material; 10/0: a ring in its material; 11/0: a box in its hole
    donut = kdb.Region(kdb.Box(0, 0, 3000, 3000)) - kdb.Region(
        kdb.Box(1000, 1000, 2000, 2000))
    for p in donut.each():
        top.shapes(lay.layer(8, 0)).insert(p)
    _box(9, 0, 200, 200, 800, 2800, top, lay)
    ring = kdb.Region(kdb.Box(100, 100, 2900, 2900)) - kdb.Region(
        kdb.Box(900, 900, 2100, 2100))
    for p in ring.each():
        top.shapes(lay.layer(10, 0)).insert(p)
    _box(11, 0, 1200, 1200, 1800, 1800, top, lay)
    # 12/0: two boxes touching at one corner; 13/0: four bars closing
    # a loop at their corners
    _box(12, 0, 0, 0, 1000, 1000, top, lay)
    _box(12, 0, 1000, 1000, 2000, 2000, top, lay)
    for b in [(0, 0, 1000, 100), (1000, 100, 1100, 1000),
              (100, 1000, 1100, 1100), (0, 100, 100, 1000)]:
        _box(13, 0, *b, top, lay)
    # 14/0: a square whose outline IS the outer boundary of the ring on
    # 15/0 (the EF.01 case)
    _box(14, 0, 0, 0, 700, 700, top, lay)
    sq_ring = kdb.Region(kdb.Box(0, 0, 700, 700)) - kdb.Region(
        kdb.Box(100, 100, 600, 600))
    for p in sq_ring.each():
        top.shapes(lay.layer(15, 0)).insert(p)
    path = str(tmp_path_factory.mktemp("merged") / "merged.gds")
    lay.write(path)
    return path


@pytest.fixture
def dv(paths):
    """The davinci layers, one read each."""
    lo = davinci.Layout(paths)
    return {n: lo.read_layer(n, 0) for n in range(1, 16)}


@pytest.fixture(scope="module")
def kl(paths):
    """The same layers as KLayout regions, merged semantics on."""
    lo = kdb.Layout()
    lo.read(paths)
    top = lo.top_cell()
    out = {}
    for n in range(1, 16):                           # loop-ok: fixed
        # INSERTED, not wrapped: a region built over a shape iterator
        # reads the layout lazily and is empty once the layout object
        # is gone, which it is the moment this fixture returns.
        region = kdb.Region()
        region.insert(top.begin_shapes_rec(lo.layer(n, 0)))
        out[n] = region
    return out


def _region_of(layer):
    """A davinci polygon layer as a raw KLayout region of its rows."""
    x, y, sizes, _ = layer.row_vertices()
    region = kdb.Region()
    off = 0
    for n in [int(v) for v in sizes]:               # loop-ok: rows
        pts = [kdb.Point(int(x[off + i]), int(y[off + i]))
               for i in range(n)]
        off += n
        region.insert(kdb.Polygon(pts, True))
    region.merged_semantics = False
    return region


def _same_ground(got, want):
    assert (_region_of(got).merged() ^ want.merged()).area() == 0


class TestTheMergedRows:
    """Two overlapping boxes are ONE polygon to every command."""

    def test_edges_are_the_merged_boundaries(self, dv, kl):
        assert dv[1].to_edges().size == kl[1].edges().count() == 8
        assert dv[1].raw().to_edges().size == 12

    def test_the_area_counts_an_overlap_once(self, dv, kl):
        assert int(dv[1].area().value) == kl[1].area() == 2500000
        assert int(dv[1].raw().area().value) == 3000000

    def test_an_area_window_measures_merged_polygons(self, dv, kl):
        want = kl[1].with_area(0, 1000001, False)
        got = dv[1].with_area(0, 1.000001)
        assert got.size == want.count() == 1
        _same_ground(got, want)
        assert dv[1].raw().with_area(0, 1.000001).size == 3

    def test_a_selection_keeps_the_merged_polygon(self, dv, kl):
        want = kl[1].interacting(kl[2])
        got = dv[1].interacting(dv[2])
        assert got.size == want.count() == 1
        _same_ground(got, want)
        assert dv[1].not_interacting(dv[2]).size == 1
        assert dv[1].outside(dv[2]).size == 1

    def test_a_join_is_merged_by_the_next_command(self, dv, kl):
        j = dv[1].join(dv[2])
        assert j.size == 4
        assert j.merged().size == 2
        assert j.interacting(dv[2]).size == (kl[1] + kl[2]).interacting(
            kl[2]).count() == 1
        assert j.to_edges().size == (kl[1] + kl[2]).edges().count() == 12

    def test_if_any_names_rows_of_the_merged_view(self, dv):
        sel = dv[1].interacting(dv[2])
        assert dv[1].if_any(sel, dv[1].with_area(0, 1.000001)).size == 2


class TestTheCountedArgument:
    """A count is over MERGED argument polygons, as the reference counts."""

    def test_two_abutting_boxes_count_once(self, dv, kl):
        assert dv[4].interacting(dv[3], 2, 2).size == kl[4].interacting(
            kl[3], 2, 2).count() == 0
        assert dv[4].interacting(dv[3], 1, 1).size == kl[4].interacting(
            kl[3], 1, 1).count() == 1

    def test_a_raw_argument_counts_each_row(self, dv, kl):
        raw = kl[3].dup()
        raw.merged_semantics = False
        assert dv[4].interacting(dv[3].raw(), 2, 2).size == kl[4].interacting(
            raw, 2, 2).count() == 1

    def test_covering_counts_merged_rows_too(self, dv, kl):
        assert dv[6].covering(dv[7]).size == kl[6].covering(kl[7]).count() == 1
        assert dv[6].covering(dv[7], 2, 2).size == kl[6].covering(
            kl[7], 2, 2).count() == 0
        assert dv[6].covering(dv[7].raw(), 2, 2).size == 1


class TestTheKeyholeCutLine:
    """A donut's cut line is not a boundary."""

    def test_the_edges_of_a_donut(self, dv, kl):
        assert dv[8].to_edges().size == kl[8].edges().count() == 8
        assert dv[8].with_holes().size == kl[8].with_holes(1, False).count() == 1

    def test_a_bar_in_the_material_is_inside(self, dv, kl):
        assert dv[9].inside(dv[8]).size == kl[9].inside(kl[8]).count() == 1
        assert dv[9].interacting(dv[8].to_edges()).size == kl[9].interacting(
            kl[8].edges()).count() == 0
        assert dv[8].covering(dv[9]).size == kl[8].covering(kl[9]).count() == 1

    def test_a_ring_in_the_material_is_inside_and_covered(self, dv, kl):
        assert dv[10].inside(dv[8]).size == kl[10].inside(kl[8]).count() == 1
        assert dv[8].covering(dv[10]).size == kl[8].covering(kl[10]).count() == 1
        assert dv[8].not_covering(dv[10]).size == 0

    def test_a_box_in_the_hole_is_not(self, dv, kl):
        assert dv[11].inside(dv[8]).size == kl[11].inside(kl[8]).count() == 0
        assert dv[8].covering(dv[11]).size == kl[8].covering(kl[11]).count() == 0


class TestTheKissingCorner:
    """Two shapes touching at one point merge, as the reference merges."""

    def test_two_boxes_are_one_polygon(self, dv, kl):
        got, want = dv[12].merged(), kl[12].merged()
        assert got.size == want.count() == 1
        assert [int(s) for s in got.sizes] == [8]
        _same_ground(got, want)
        assert dv[12].with_area(0, 1.000001).size == kl[12].with_area(
            0, 1000001, False).count() == 0
        assert dv[12].to_edges().size == kl[12].edges().count() == 8

    def test_a_sizing_keeps_them_apart(self, dv, kl):
        """The reference's sizing hands the two boxes back as two."""
        got = dv[12].sized(0.1).sized(-0.1)
        assert got.size == kl[12].sized(100).sized(-100).count() == 2
        assert got.extents().size == 2
        assert got.with_area(0, 1.000001).size == kl[12].sized(100).sized(
            -100).with_area(0, 1000001, False).count() == 2

    def test_a_loop_of_bars_is_one_polygon_with_a_hole(self, dv, kl):
        got, want = dv[13].merged(), kl[13].merged()
        assert got.size == want.count() == 1
        _same_ground(got, want)
        assert dv[13].with_holes().size == kl[13].with_holes(
            1, False).count() == 1


class TestTheSquareOnARing:
    """A square whose outline IS a ring's outer boundary is not inside it."""

    def test_inside_and_covering(self, dv, kl):
        assert dv[14].inside(dv[15]).size == kl[14].inside(kl[15]).count() == 0
        assert dv[14].not_inside(dv[15]).size == 1
        assert dv[15].covering(dv[14]).size == kl[15].covering(kl[14]).count() == 0


class TestTheUnmergedGenerators:
    """``extents`` and ``extended`` hand back one polygon per input row."""

    def test_extents_per_merged_polygon(self, dv, kl):
        assert dv[5].extents().size == kl[5].extents().count() == 2
        assert dv[1].extents().size == kl[1].extents().count() == 2
        assert dv[1].raw().extents().size == 3

    def test_edge_extents_and_extensions(self, dv, kl):
        e, ke = dv[6].to_edges(), kl[6].edges()
        assert e.extents().size == ke.extents().count() == 4
        assert e.extended_in(0.1).size == ke.extended_in(100).count() == 4
        assert e.extended_out(0.1).size == ke.extended_out(100).count() == 4
