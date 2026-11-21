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
"""A generated ring carries no collinear vertex -- ``merged``, the booleans, ``sized``.

The reference compresses every polygon it constructs, and a merge, a
boolean or a sizing constructs its answer. The union here keeps the
vertex where two input edges met along a line -- a merge SEAM -- and an
offset moves such a joint without removing it, so a deck's ``V4.b1``
derivation read a merged 4x4 via array as a 22-vertex blob and its gap
boxes as 8-vertex polygons, and ``non_rectangles`` -- a four-vertex
test, the reference's own -- reported 28 markers on an array the DRM
allows, where the reference reports none (measured 2026-09-05).

Every generating command now drops its rings' straight joints as they
become a layer; a READ row and the feet of a hole's cut line are left
alone. EVERY ANSWER HERE IS MEASURED against KLayout 0.30.9 in process:
vertex counts, and geometry through the reference's own XOR.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import acute_limit

U = 1000                        # dbu per micron
VIA = 190                       # the V4.a via, in dbu
#: (rows, cols, x space, y space, violates V4.b1) -- the oracle's arrays.
ARRAYS = [("A_4x4_022_022", 4, 4, 220, 220, True),
          ("B_4x4_022_029", 4, 4, 220, 290, False),
          ("C_4x4_029_022", 4, 4, 290, 220, False),
          ("D_3x3_022_022", 3, 3, 220, 220, False),
          ("E_5x5_029_029", 5, 5, 290, 290, False),
          ("F_4x5_025_025", 4, 5, 250, 250, True),
          ("G_3x6_022_022", 3, 6, 220, 220, False),
          ("H_4x4_022_0286", 4, 4, 220, 286, True),
          ("I_4x4_022_0288", 4, 4, 220, 288, False),
          ("J_4x4_022_030", 4, 4, 220, 300, False),
          ("K_6x4_022_022", 6, 4, 220, 220, True),
          ("L_4x3_022_022", 4, 3, 220, 220, False)]


def _rect(x0, y0, x1, y1):
    """A rectangle's corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _written(tmp_path, name, polygons, layer=1):
    """Write point lists to a GDS as drawn; return davinci's layer and the region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of list
        Point lists in dbu, written WITHOUT compression so a drawn
        collinear vertex reaches the file.
    layer : int, optional
        Layer number.

    Returns
    -------
    tuple
        ``(layer, region)`` -- the layer read back by davinci, unmerged,
        and the same shapes as a KLayout region.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    lay = layout.layer(layer, 0)
    top = layout.create_cell("TOP")
    region = kdb.Region()
    for points in polygons:                          # loop-ok: fixtures
        poly = kdb.Polygon([kdb.Point(*p) for p in points], True)
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(layer, 0), region


def _region_of(layer):
    """A davinci polygon layer as a KLayout region, rings as stored."""
    x, y, sizes, _ = layer.row_vertices()
    region = kdb.Region()
    off = 0
    for n in [int(v) for v in sizes]:               # loop-ok: rows
        pts = [kdb.Point(int(x[off + i]), int(y[off + i]))
               for i in range(n)]
        off += n
        region.insert(kdb.Polygon(pts, True))
    return region


def _sizes(layer):
    """The vertex count of every row."""
    return [int(v) for v in layer.row_vertices()[2]]


def _ring_sizes(layer):
    """The vertex count of every ring, holes split out of their keyhole.

    The split leaves the cut line's foot on the outer ring as a
    collinear vertex -- the storage's artefact, not the shape's -- so
    the split rings are compressed before they are counted. Each row is
    split ALONE (no row merges with another) by the reference's own
    merge of that one row, which also compresses its rings.
    """
    out = []
    for poly in _region_of(layer).each():            # loop-ok: rows
        out += _kl_ring_sizes(kdb.Region(poly).merged())
    return sorted(out)


def _kl_ring_sizes(region):
    """The reference's hull and hole point counts, one number per ring."""
    out = []
    for p in region.each():                          # loop-ok: rows
        out.append(p.num_points_hull())
        out += [p.num_points_hole(k) for k in range(p.holes())]
    return sorted(out)


def _same(got, want):
    """Assert a davinci layer IS a KLayout region: rows, rings, geometry.

    Parameters
    ----------
    got : davinci.layer.Layer
        The engine's answer.
    want : klayout.db.Region
        The reference's.

    Notes
    -----
    RINGS, NOT ROWS, carry the vertex count: a hole is a separate
    contour there and a cut line stitched into its outer here, so the
    keyhole is split before the counts are compared.
    """
    assert got.size == want.count()
    assert _ring_sizes(got) == _kl_ring_sizes(want)
    assert (_region_of(got).merged() ^ want.merged()).area() == 0


def _sz(region, d):
    """The reference's ``sized`` with ``acute_limit``, in dbu."""
    return region.sized(d, 3)


def _v4b1(via, region, xs):
    """The V4.b1 derivation, both engines, over one array's vias.

    Parameters
    ----------
    via : davinci.layer.Layer
        The vias, read.
    region : klayout.db.Region
        The same vias.
    xs : int
        The array's x spacing in dbu, which the span uses.

    Returns
    -------
    tuple
        The two final marker layers ``(davinci, klayout)`` and the two
        step lists, each ``[(count, vertex counts)]`` per step.
    """
    b1, span, mrg = 145, (4 * VIA + 3 * 220 - 50) // 2, 143
    del xs
    d1 = via.merged().sized(b1 / U, acute_limit).sized(-b1 / U, acute_limit)
    d2 = d1.sized(-span / U, acute_limit).sized(span / U, acute_limit)
    d_in = via.merged().inside(d2)
    d_big = d_in.sized(mrg / U, acute_limit).sized(-mrg / U, acute_limit)
    d3 = d_big - d_in
    d4 = d3.non_rectangles()
    k1 = _sz(_sz(region, b1), -b1)
    k2 = _sz(_sz(k1, -span), span)
    k_in = region.inside(k2)
    k_big = _sz(_sz(k_in, mrg), -mrg)
    k3 = k_big - k_in
    k4 = k3.non_rectangles()
    steps = list(zip((d1, d2, d_in, d_big, d3), (k1, k2, k_in, k_big, k3)))
    return d4, k4, steps


class TestTheViaArrayDerivation:
    """A deck's ``V4.b1`` via-array chain, step for step, against the reference."""

    @pytest.mark.parametrize("array", ARRAYS, ids=lambda a: a[0])
    def test_every_step_and_the_verdict(self, tmp_path, array):
        """Same polygon count, same vertex counts, same geometry, same verdict."""
        name, rows, cols, xs, ys, violates = array
        vias = [_rect(c * (VIA + xs), r * (VIA + ys),
                      c * (VIA + xs) + VIA, r * (VIA + ys) + VIA)
                for r in range(rows) for c in range(cols)]
        via, region = _written(tmp_path, name, vias)
        d4, k4, steps = _v4b1(via, region, xs)
        for got, want in steps:                      # loop-ok: fixed
            _same(got, want)
        _same(d4, k4)
        assert (d4.size > 0) == violates == (k4.count() > 0)


class TestWhatCompresses:
    """The generating commands, and the two carriers that must not."""

    def test_merged_drops_a_drawn_collinear_vertex(self, tmp_path):
        """As read, five vertices and a non-rectangle; merged, a box."""
        five = [(0, 0), (1000, 0), (2000, 0), (2000, 1000), (0, 1000)]
        layer, region = _written(tmp_path, "five", [five])
        assert _sizes(layer) == [5]
        assert layer.raw().non_rectangles().size == 1   # as drawn
        assert layer.non_rectangles().size == 0         # as every command reads it
        merged = layer.merged()
        assert _sizes(merged) == [4]
        assert merged.rectangles().size == 1
        _same(merged, region.merged())

    def test_a_boolean_and_a_sizing_compress(self, tmp_path):
        """Two abutting boxes are one four-vertex box, however they meet."""
        boxes = [_rect(0, 0, 1000, 1000), _rect(1000, 0, 2000, 1000)]
        layer, region = _written(tmp_path, "abut", boxes)
        rows = [np.array([k], dtype=np.int64) for k in (0, 1)]
        left, right = layer.select(rows[0]), layer.select(rows[1])
        assert _sizes(left | right) == [4]
        assert _sizes(layer.sized(0.1).sized(-0.1)) == [4]
        assert _sizes(layer.merged() - right) == [4]
        _same(layer.merged(), region.merged())

    def test_join_and_a_raw_zero_offset_keep_rows_as_they_are(self, tmp_path):
        """The two carriers of existing rows hand them back untouched."""
        five = [(0, 0), (1000, 0), (2000, 0), (2000, 1000), (0, 1000)]
        layer, _region = _written(tmp_path, "keep", [five])
        assert _sizes(layer.join(layer)) == [5, 5]
        assert _sizes(layer.raw().sized(0)) == [5]
        assert _sizes(layer.sized(0)) == [4]

    def test_merged_is_idempotent(self, tmp_path):
        """A second merge changes no vertex."""
        boxes = [_rect(0, 0, 1000, 1000), _rect(500, 0, 2000, 1000),
                 _rect(0, 1000, 700, 1500)]
        layer, _region = _written(tmp_path, "idem", boxes)
        once, twice = layer.merged(), layer.merged().merged()
        assert once.row_vertices()[0].tolist() == twice.row_vertices()[0].tolist()
        assert once.row_vertices()[1].tolist() == twice.row_vertices()[1].tolist()


class TestTheKeyhole:
    """A hole's cut line survives, and the ring still reads as a hole."""

    def test_a_plate_with_a_slit_keeps_its_hole(self, tmp_path):
        """The hole is made of two abutting slits, so its ring has a seam."""
        plate = [_rect(0, 0, 10000, 6000)]
        slits = [_rect(4000, 2000, 5000, 4000), _rect(5000, 2000, 6000, 4000)]
        layer, region = _written(tmp_path, "plate", plate)
        cut, cut_r = _written(tmp_path, "slits", slits, layer=2)
        holed, holed_r = layer - cut, region - cut_r
        assert holed.size == 1
        assert holed.holes().size == 1
        assert _sizes(holed.holes()) == [4]
        assert int(holed.holes().area().value) == 2000 * 2000
        _same(holed, holed_r)
        # the keyhole ring: the outer's 4, the hole's 4, and the cut
        # line's two feet -- one a new point on the outer, seen twice,
        # one a hole vertex, seen a second time -- and NOT the seam
        # between the two slits: the ring is the single-slit ring
        assert _sizes(holed) == [11]
        assert _ring_sizes(holed) == [4, 4]

    def test_the_checks_still_read_the_split_rings(self, tmp_path):
        """A width check over the keyhole finds the reference's pairs."""
        plate = [_rect(0, 0, 10000, 6000)]
        slits = [_rect(4000, 2000, 5000, 4000), _rect(5000, 2000, 6000, 4000)]
        layer, region = _written(tmp_path, "plate2", plate)
        cut, cut_r = _written(tmp_path, "slits2", slits, layer=2)
        holed, holed_r = layer - cut, region - cut_r
        got = holed.width(2.5)
        want = holed_r.width_check(2500)
        assert got.size == want.count() == 2
        a = got.edge_pair_array
        firsts = {(int(a.a_x1[i]), int(a.a_y1[i]), int(a.a_x2[i]),
                   int(a.a_y2[i])) for i in range(got.size)}  # loop-ok: rows
        assert firsts == {(p.first.x1, p.first.y1, p.first.x2, p.first.y2)
                          for p in want.each()}
