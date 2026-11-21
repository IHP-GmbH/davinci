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
"""``count`` and ``hier_count`` -- the two raw-object counts.

The reference's own contrast is the test: ``count`` is the FLAT number
(each placement of a cell counting its rows again) and ``hier_count``
the per-cell number (each cell once), and their ratio is its indicator
of hierarchical compression. Every answer here is KLayout's in process
-- the flat count from a flat ``Region``, the hierarchical one from a
``DeepShapeStore`` region, which is the representation davinci's
per-cell store mirrors. Neither count merges, so an overlapping pair
stays two.
"""

import klayout.db as kdb
import pytest

import davinci


def _hier_layout(tmp_path, placements):
    """A two-cell layout: SUB holds two boxes, placed N times.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    placements : int
        How many times SUB is placed under TOP.

    Returns
    -------
    tuple
        ``(davinci layer, flat Region, deep Region, keep)`` for layer
        1/0; TOP also holds one box of its own. ``keep`` is the source
        layout and the deep store, and it rides along because BOTH
        regions are lazy over them: a region whose source layout or
        store has died reads empty (flat) or crashes (deep) --
        measured, both.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    sub = layout.create_cell("SUB")
    lay = layout.layer(1, 0)
    sub.shapes(lay).insert(kdb.Box(0, 0, 100, 100))
    sub.shapes(lay).insert(kdb.Box(200, 0, 300, 100))
    for i in range(placements):                      # loop-ok: fixtures
        top.insert(kdb.CellInstArray(sub.cell_index(),
                                     kdb.Trans(kdb.Vector(i * 1000, 0))))
    top.shapes(lay).insert(kdb.Box(50000, 0, 50100, 100))
    path = str(tmp_path / "hier.gds")
    layout.write(path)
    flat = kdb.Region(top.begin_shapes_rec(lay))
    dss = kdb.DeepShapeStore()
    deep = kdb.Region(top.begin_shapes_rec(lay), dss)
    return (davinci.Layout(path).read_layer(1, 0), flat, deep,
            (layout, dss))


def _flat_layout(tmp_path, boxes):
    """One flat cell with the given boxes on layer 1/0."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
    for box in boxes:                                # loop-ok: fixtures
        top.shapes(lay).insert(box)
        region.insert(box)
    path = str(tmp_path / "flat.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


class TestAgainstKLayout:
    """Both counts, against the reference's two representations."""

    @pytest.mark.parametrize("placements", [1, 3, 7])
    def test_the_two_counts_split_exactly_as_the_reference(
            self, tmp_path, placements):
        """count is the flat number, hier_count the per-cell one."""
        layer, flat, deep, _keep = _hier_layout(tmp_path, placements)
        assert layer.count() == flat.count() == 2 * placements + 1
        assert layer.hier_count() == deep.hier_count() == 3
        assert deep.count() == layer.count()

    def test_on_a_flat_layer_the_two_agree(self, tmp_path):
        """The reference's flat-mode answer: hier_count == count."""
        layer, region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 100), kdb.Box(200, 0, 300, 100),
            kdb.Box(400, 0, 500, 100)])
        assert layer.count() == layer.hier_count() == region.count() == 3

    def test_raw_objects_not_merged_regions(self, tmp_path):
        """An overlapping pair counts two -- the reference's words."""
        layer, region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 100), kdb.Box(50, 0, 150, 100)])
        assert layer.count() == region.count() == 2
        assert layer.merged().count() == 1

    def test_a_generated_layer_is_flat_so_the_two_agree(self, tmp_path):
        """A boolean's answer has no hierarchy left to compress."""
        layer, _region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 100), kdb.Box(200, 0, 300, 100)])
        merged = layer.merged()
        assert merged.count() == merged.hier_count() == 2

    def test_the_counts_agree_with_the_deep_scalars(self, tmp_path):
        """A deep layer used to refuse every flat command while
        answering both counts; the scalar area now answers too, from
        the same stored-space arithmetic, and the three must agree
        with the reference's flat numbers."""
        layer, flat, deep, _keep = _hier_layout(tmp_path, 7)
        assert layer.count() == flat.count() == 15
        assert layer.hier_count() == deep.hier_count() == 3
        assert 2 * int(layer.area().value) == int(flat.area()) * 2


class TestOtherReceivers:
    """Counts are for every kind, not polygons alone."""

    def test_an_edge_layer_counts_its_edges(self, tmp_path):
        layer, region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 100), kdb.Box(200, 0, 300, 100)])
        edges = layer.to_edges()
        assert edges.count() == edges.hier_count() == 8
        assert region.edges().count() == 8

    def test_an_edge_pair_layer_counts_its_pairs(self, tmp_path):
        layer, region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 5000), kdb.Box(200, 0, 300, 5000)])
        pairs = layer.width(0.15)
        want = region.width_check(150)
        assert pairs.count() == want.count() == 2
        assert pairs.hier_count() == 2

    def test_a_selection_counts_its_own_rows(self, tmp_path):
        layer, _region = _flat_layout(tmp_path, [
            kdb.Box(0, 0, 100, 100), kdb.Box(200, 0, 300, 100),
            kdb.Box(400, 0, 500, 100)])
        assert layer.select([0, 2]).count() == 2
        assert layer.select([0, 2]).hier_count() == 2


class TestDegenerates:
    """Empty layers."""

    def test_an_empty_selection_counts_zero(self, tmp_path):
        layer, _region = _flat_layout(tmp_path, [kdb.Box(0, 0, 10, 10)])
        empty = layer.select([])
        assert empty.count() == 0
        assert empty.hier_count() == 0

    def test_an_absent_layer_counts_zero(self, tmp_path):
        layer, _region = _flat_layout(tmp_path, [kdb.Box(0, 0, 10, 10)])
        absent = layer.layout.read_layer(99, 0)
        assert absent.count() == 0
        assert absent.hier_count() == 0
