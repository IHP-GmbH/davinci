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
"""``with_relative_height`` / ``without_relative_height`` -- bbox tallness.

HEIGHT OVER WIDTH, AXIS-ORDERED: the one thing separating this filter
from the isotropic ``bbox_aspect_ratio``, and the first thing pinned --
a wide bar and a tall bar of the same shape must land on opposite
sides. Every answer is the reference's ``Region.with_relative_height``
in process; the exact form and the window are both CLOSED at both ends
(the ratio family's convention, unlike the length filters), and the
degenerate one-dbu-wide guard reads 0 exactly as the reference's
``if (d < 1) return false`` does.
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
        ``(davinci layer, klayout region)``.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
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


#: Boxes whose relative heights are 2, 0.5, 3, 1/3 and 1.
BOXES = [_rect(0, 0, 1000, 2000),          # rh 2.0
         _rect(2000, 0, 4000, 1000),       # rh 0.5
         _rect(5000, 0, 5500, 1500),       # rh 3.0
         _rect(7000, 0, 8500, 500),        # rh 1/3
         _rect(9000, 0, 9700, 700)]        # rh 1.0


def _counts(layer, region, *bounds):
    """Both engines' with/without counts for one bounds spelling."""
    if len(bounds) == 1:
        kl = (region.with_relative_height(float(bounds[0]), False).count(),
              region.with_relative_height(float(bounds[0]), True).count())
    else:
        # the reference's two-bound RBA form takes doubles only, so an
        # open davinci bound is stood in for by one past every fixture
        lo = 0.0 if bounds[0] is None else float(bounds[0])
        hi = 1e9 if bounds[1] is None else float(bounds[1])
        kl = (region.with_relative_height(lo, hi, False).count(),
              region.with_relative_height(lo, hi, True).count())
    dv = (layer.with_relative_height(*bounds).size,
          layer.without_relative_height(*bounds).size)
    return dv, kl


class TestAgainstKLayout:
    """The reference's filter, exact and windowed, both halves."""

    @pytest.mark.parametrize("bounds", [(1,), (2,), (0.5,), (3,),
                                        (0.5, 2), (1, 3), (0.4, None),
                                        (None, 1)],
                             ids=lambda b: "-".join(str(v) for v in b))
    def test_every_window(self, tmp_path, bounds):
        """Five tallnesses through eight specs, both halves."""
        layer, region = _written(tmp_path, "rh", BOXES)
        dv, kl = _counts(layer, region, *bounds)
        assert dv == kl
        assert dv[0] + dv[1] == len(BOXES)

    def test_it_is_axis_ordered_not_isotropic(self, tmp_path):
        """A tall 1x2 bar passes (2); the same bar lying down does not."""
        layer, region = _written(tmp_path, "axis", [
            _rect(0, 0, 1000, 2000),       # tall: rh 2
            _rect(3000, 0, 5000, 1000)])   # wide: rh 0.5
        got = layer.with_relative_height(2.0)
        assert got.size == 1
        assert region.with_relative_height(2.0, False).count() == 1
        # the isotropic sibling reads BOTH bars as 2.0
        assert layer.with_bbox_aspect_ratio(2.0).size == 2

    def test_the_bbox_is_measured_not_the_outline(self, tmp_path):
        """An L fills half its box; the box still sets the ratio."""
        ell = [(0, 0), (1000, 0), (1000, 200), (200, 200),
               (200, 2000), (0, 2000)]
        layer, region = _written(tmp_path, "ell", [ell])
        dv, kl = _counts(layer, region, 2.0)
        assert dv == kl == (1, 0)


class TestTheClosedWindow:
    """Both ends inclusive, at either arity -- the ratio convention."""

    def test_both_ends_are_inclusive(self, tmp_path):
        """(0.5, 2) keeps the 0.5 bar AND the 2.0 bar."""
        layer, region = _written(tmp_path, "incl", BOXES)
        dv, kl = _counts(layer, region, 0.5, 2)
        assert dv == kl == (3, 2)

    def test_one_dbu_around_the_bound(self, tmp_path):
        """2000/1000 sits in (2); 2001/1000 and 1999/1000 do not."""
        layer, region = _written(tmp_path, "edge", [
            _rect(0, 0, 1000, 2000),
            _rect(3000, 0, 4000, 2001),
            _rect(6000, 0, 7000, 1999)])
        dv, kl = _counts(layer, region, 2.0)
        assert dv == kl == (1, 2)
        dv, kl = _counts(layer, region, 2.0, None)
        assert dv == kl == (2, 1)
        dv, kl = _counts(layer, region, None, 2.0)
        assert dv == kl == (2, 1)


class TestDegenerates:
    """The reference's under-one-dbu guard, empties, and self-merge."""

    def test_the_narrowest_admissible_width_is_one_dbu(self, tmp_path):
        """A one-dbu-wide bar is the guard's boundary: it divides.

        The reference's ``if (d < 1) return false`` admits width 1
        exactly, so a 1 x 1000 sliver reads 1000 -- pinned against it.
        A width of 0 cannot arrive through a file (a zero-area outline
        does not survive the read), so the guard's zero side is a
        definition, not a reachable surface.
        """
        layer, region = _written(tmp_path, "sliver", [
            [(0, 0), (0, 1000), (1, 1000)],     # bbox 1 x 1000
            _rect(2000, 0, 3000, 1000)])
        dv, kl = _counts(layer, region, 1000.0)
        assert dv == kl == (1, 1)          # 1000/1 passes 1000.0

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _region = _written(tmp_path, "empty", BOXES)
        empty = layer.select([])
        assert empty.with_relative_height(1.0).size == 0
        assert empty.without_relative_height(1.0).size == 0

    def test_a_ratio_nothing_has_keeps_nothing(self, tmp_path):
        """The all-zeros trap: assert the complement fires instead."""
        layer, region = _written(tmp_path, "none", BOXES)
        dv, kl = _counts(layer, region, 7.5)
        assert dv == kl == (0, 5)


class TestRefusals:
    """Polygons only, one or two bounds."""

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "ref", BOXES)
        with pytest.raises(TypeError):
            layer.to_edges().with_relative_height(1.0)

    def test_a_wrong_arity_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "arity", BOXES)
        with pytest.raises(TypeError):
            layer.with_relative_height()
        with pytest.raises(TypeError):
            layer.without_relative_height(1, 2, 3)
