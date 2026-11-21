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
"""``perimeter`` -- the total, split from ``with_perimeter`` by arity.

The no-argument form is the reference's scalar and the windowed form
its filter, exactly as ``area`` already splits. The scalar's own
convention is pinned where it can be told apart: the reference sums
PER-POLYGON once-rounded totals -- two triangles of 27 313.71 dbu each
total 54 628, where rounding the grand total would give 54 627 -- and
its raw mode counts an unmerged overlap twice, which is davinci's
only mode under the caller-merges invariant.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS; return davinci's layer and the region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of list
        Corner lists, in dbu.

    Returns
    -------
    tuple
        ``(davinci layer, klayout region)`` -- the region RAW, since
        davinci's scalar merges nothing.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
    region.merged_semantics = False
    for points in polygons:                          # loop-ok: fixtures
        poly = kdb.Polygon([kdb.Point(*p) for p in points])
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class TestAgainstKLayout:
    """The scalar total, against the reference's raw region."""

    def test_plain_boxes(self, tmp_path):
        layer, region = _written(tmp_path, "boxes", [
            _rect(0, 0, 1000, 2000), _rect(5000, 0, 6000, 500)])
        assert layer.perimeter().value == region.perimeter() == 9000

    def test_per_row_rounds_then_the_sum(self, tmp_path):
        """The reference's composition, on the case that tells it
        apart: 27313.71 twice is 54628, not the grand round's 54627."""
        tri1 = [(0, 0), (8000, 0), (8000, 8000)]
        tri2 = [(20000, 0), (28000, 0), (28000, 8000)]
        layer, region = _written(tmp_path, "tris", [tri1, tri2])
        assert layer.perimeter().value == region.perimeter() == 54628

    def test_raw_rows_count_an_overlap_twice(self, tmp_path):
        """The reference's raw mode is ``raw()`` here: every row alone,
        the overlap's walls counted twice. The layer itself answers as
        the reference's merged semantics does -- the merged outline."""
        layer, region = _written(tmp_path, "raw", [
            _rect(0, 0, 100, 100), _rect(50, 0, 150, 100)])
        assert layer.raw().perimeter().value == region.perimeter() == 800
        assert layer.perimeter().value == 500
        merged = kdb.Region()
        for p in region.each():                      # loop-ok: fixtures
            merged.insert(p)
        assert layer.merged().perimeter().value == merged.perimeter() \
            == 500

    def test_the_exact_scale_rides_along(self, tmp_path):
        """The answer is dbu beside its scale, never a float."""
        layer, _region = _written(tmp_path, "scale", [
            _rect(0, 0, 1000, 1000)])
        total = layer.perimeter()
        assert total.value == 4000
        assert float(total.microns) == 4.0


class TestTheAritySplit:
    """One name, two commands, told apart exactly as ``area`` is."""

    def test_bounds_delegate_to_the_filter(self, tmp_path):
        layer, _region = _written(tmp_path, "arity", [
            _rect(0, 0, 1000, 1000), _rect(3000, 0, 4000, 2000)])
        assert layer.perimeter(4.0).size == 1
        assert layer.perimeter(4.0, 7.0).size == 2
        assert layer.perimeter(None, 4.001).size == 1
        got = layer.perimeter(4.0)
        want = layer.with_perimeter(4.0)
        assert got.size == want.size
        assert int(got.area().value) == int(want.area().value)

    def test_three_bounds_are_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "three", [
            _rect(0, 0, 1000, 1000)])
        with pytest.raises(TypeError):
            layer.perimeter(1.0, 2.0, 3.0)


class TestTheKeyholeBoundary:
    """The group-2 finding, FIXED by ruling: the cut is not boundary."""

    def test_a_generated_donut_measures_its_boundary(self, tmp_path):
        """16 000 on both engines. The scalar once read 18 000 --
        the keyhole cut twice -- and was ruled a defect (2026-09-05):
        the winding scan cancels the cut per ring."""
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 3000, 3000))
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(1000, 1000,
                                                      2000, 2000))
        path = str(tmp_path / "donut.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        donut = opened.read_layer(1, 0) - opened.read_layer(2, 0)
        want = kdb.Region(kdb.Box(0, 0, 3000, 3000)) \
            - kdb.Region(kdb.Box(1000, 1000, 2000, 2000))
        assert want.perimeter() == 16000
        assert donut.perimeter().value == 16000


class TestDegeneratesAndRefusals:
    """Empty input and wrong receivers."""

    def test_an_empty_layer_totals_zero(self, tmp_path):
        layer, _region = _written(tmp_path, "empty", [
            _rect(0, 0, 10, 10)])
        assert layer.select([]).perimeter().value == 0

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "edge", [
            _rect(0, 0, 10, 10)])
        with pytest.raises(TypeError, match="polygon"):
            layer.to_edges().perimeter()

    def test_an_edge_pair_receiver_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "pairs", [
            _rect(0, 0, 100, 5000)])
        with pytest.raises(TypeError, match="polygon"):
            layer.width(0.15).perimeter()
