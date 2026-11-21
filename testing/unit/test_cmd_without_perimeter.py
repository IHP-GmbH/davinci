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
"""``without_perimeter`` -- the complement of ``with_perimeter``.

INCLUSIVITY IS THE WHOLE TEST. An earlier engine's ``without_perimeter``
was the one filter whose boundary convention measurably diverged from
the reference, so every case here sits a polygon exactly ON a bound and
one dbu either side, and holds both halves against
``Region.with_perimeter(..., inverse)`` in process: the window is
half-open (``min <= p < max``), its complement keeps the ``max`` edge
and drops the ``min`` edge, and one bound complements the EXACT match.
"""

import klayout.db as kdb
import pytest

import davinci


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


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


def _counts(layer, region, *bounds):
    """Both engines' without/with counts for one bounds spelling.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The davinci polygons; bounds in MICRONS.
    region : klayout.db.Region
        The same polygons; bounds converted to dbu here.
    *bounds
        Microns, ``None`` for an open bound.

    Returns
    -------
    tuple of tuple
        ``((dv_without, kl_without), (dv_with, kl_with))``.
    """
    dbu = [None if b is None else int(round(b * 1000)) for b in bounds]
    if len(bounds) == 1:
        kl = (region.with_perimeter(dbu[0], True).count(),
              region.with_perimeter(dbu[0], False).count())
    else:
        kl = (region.with_perimeter(dbu[0], dbu[1], True).count(),
              region.with_perimeter(dbu[0], dbu[1], False).count())
    return ((layer.without_perimeter(*bounds).size, kl[0]),
            (layer.with_perimeter(*bounds).size, kl[1]))


#: Perimeters, in dbu: 3998, 4000, 4002, 6000.
BOXES = [_rect(0, 0, 1000, 999),
         _rect(2000, 0, 3000, 1000),
         _rect(4000, 0, 5001, 1000),
         _rect(7000, 0, 9000, 1000)]


class TestTheBoundary:
    """On the bound, one dbu inside, one dbu outside -- both halves."""

    def test_the_exact_form_complements_the_exact_match(self, tmp_path):
        """(4.0) drops ONLY the 4000 box; its neighbours survive."""
        layer, region = _written(tmp_path, "exact", BOXES)
        (dwo, kwo), (dw, kw) = _counts(layer, region, 4.0)
        assert (dwo, dw) == (kwo, kw) == (3, 1)

    def test_the_min_edge_is_dropped_the_max_edge_kept(self, tmp_path):
        """[4.0, 6.0): without keeps 3998 and 6000, drops 4000, 4002."""
        layer, region = _written(tmp_path, "window", BOXES)
        (dwo, kwo), (dw, kw) = _counts(layer, region, 4.0, 6.0)
        assert (dwo, dw) == (kwo, kw) == (2, 2)

    @pytest.mark.parametrize("bounds,keep", [((3.999,), 4),
                                             ((4.001,), 4),
                                             ((3.998,), 3),
                                             ((4.002,), 3),
                                             ((None, 4.0), 3),
                                             ((4.0, None), 1),
                                             ((None, 4.001), 2),
                                             ((3.998, 4.003), 1)],
                             ids=lambda v: str(v))
    def test_one_dbu_around_every_bound(self, tmp_path, bounds, keep):
        """Each spelling keeps exactly the rows the reference keeps."""
        layer, region = _written(tmp_path, "dbu", BOXES)
        (dwo, kwo), _ = _counts(layer, region, *bounds)
        assert dwo == kwo == keep

    def test_the_two_halves_partition(self, tmp_path):
        """with + without cover every row exactly once, at both arities."""
        layer, region = _written(tmp_path, "part", BOXES)
        for bounds in ((4.0,), (4.0, 6.0),
                       (None, 5.0), (5.0, None)):    # loop-ok: fixed
            (dwo, kwo), (dw, kw) = _counts(layer, region, *bounds)
            assert dwo + dw == len(BOXES)
            assert (dwo, dw) == (kwo, kw)


class TestBeyondBoxes:
    """A sloped outline's once-rounded total, and a donut's two rings."""

    def test_a_sloped_perimeter_rounds_once_like_the_with_half(self, tmp_path):
        """The 45-degree square: exact total 45254.83..., reads 45255."""
        diamond = [(5000, 0), (13000, 8000), (5000, 16000),
                   (-3000, 8000)]
        layer, region = _written(tmp_path, "slope", [diamond])
        (dwo, kwo), (dw, kw) = _counts(layer, region, 45.255)
        assert (dwo, dw) == (kwo, kw) == (0, 1)
        (dwo2, kwo2), _ = _counts(layer, region, 45.254)
        assert dwo2 == kwo2 == 1

    def test_a_hole_measures_its_boundary_not_its_cut(self, tmp_path):
        """A donut reads 16 000 on BOTH engines -- the cut is not
        boundary.

        davinci stores a hole as a CUT stitched from the outer ring to
        the inner; the measure once read the ring as stored and said
        18 000 here. Ruled a defect (2026-09-05): the cut is an
        artifact of the spelling, not part of the shape, so the
        per-ring winding scan now cancels it and both engines agree.
        """
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 3000, 3000))
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(1000, 1000,
                                                      2000, 2000))
        path = str(tmp_path / "donut2.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        donut_l = opened.read_layer(1, 0) - opened.read_layer(2, 0)
        donut_r = kdb.Region(kdb.Box(0, 0, 3000, 3000)) \
            - kdb.Region(kdb.Box(1000, 1000, 2000, 2000))

        assert donut_r.with_perimeter(16000, False).count() == 1
        assert donut_l.with_perimeter(16.0).size == 1
        assert donut_l.with_perimeter(18.0).size == 0
        assert donut_l.without_perimeter(16.0).size == 0
        assert donut_l.without_perimeter(18.0).size == 1


class TestDegenerates:
    """Empty layers and the value nothing has."""

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _region = _written(tmp_path, "empty", BOXES)
        empty = layer.select([])
        assert empty.without_perimeter(4.0).size == 0

    def test_a_value_nothing_has_keeps_every_row(self, tmp_path):
        """The all-zeros trap inverted: the complement keeps ALL."""
        layer, region = _written(tmp_path, "all", BOXES)
        (dwo, kwo), (dw, kw) = _counts(layer, region, 9.999)
        assert (dwo, dw) == (kwo, kw) == (4, 0)


class TestRefusals:
    """Polygons only, one or two bounds."""

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "ref", BOXES)
        with pytest.raises(TypeError):
            layer.to_edges().without_perimeter(4.0)

    def test_a_wrong_arity_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "arity", BOXES)
        with pytest.raises(TypeError):
            layer.without_perimeter()
        with pytest.raises(TypeError):
            layer.without_perimeter(1.0, 2.0, 3.0)
