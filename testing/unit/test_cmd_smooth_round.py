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
"""``smoothed`` and ``rounded_corners`` -- group 6b, both oracled.

``smoothed`` is the reference's ``smooth_contour`` made EXACT -- its
0.8 is 4/5 cross-multiplied, its distances compare as squares -- so
agreement with ``Region.smoothed`` is pinned as equality away from the
ties its double epsilon would blur.

``rounded_corners`` mirrors the reference's float64 construction
(user ruling 2026-09-06) and its agreement is MEASURED here, not
assumed: on this machine both engines form the same float64
transcendentals through the same libm and round once, half away from
zero, so the pins are exact equalities. THE FRAGILITY, NAMED: an
environment rebuild that changes libm's last ulp -- a new distro, a
different math library under either engine -- can move an arc vertex landing
within an ulp of a half-dbu boundary by ONE DBU. If these tests ever
flip by single dbus on single arc vertices after a rebuild, that is
the documented rounding artifact of a transcendental: re-measure,
re-pin at the observed tolerance, and do not read it as a geometry
regression.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, polys):
    """Write polygons to a GDS; return davinci's layer and the region."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
    for pts in polys:                                # loop-ok: fixtures
        poly = kdb.Polygon([kdb.Point(*p) for p in pts])
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


def _rings(layer):
    """A davinci polygon layer as a set of canonical vertex tuples."""
    x, y, sizes, _ = layer.row_vertices()
    out, off = set(), 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        pts = [(int(x[off + i]), int(y[off + i])) for i in range(n)]
        k = min(range(n), key=lambda i: pts[i])
        out.add(tuple(pts[k:] + pts[:k]))
        off += n
    return out


def _kl_rings(region):
    """A KLayout region as the same canonical set."""
    out = set()
    for p in region.each():                          # loop-ok: rows
        pts = [(q.x, q.y) for q in p.each_point_hull()]
        k = min(range(len(pts)), key=lambda i: pts[i])
        out.add(tuple(pts[k:] + pts[:k]))
    return out


#: A staircase whose jogs are 30 dbu -- small against d=50, so the
#: smoothing has something to remove -- plus one clean box.
STAIR = [(0, 0), (2000, 0), (2000, 970), (1500, 970), (1500, 1000),
         (1000, 1000), (1000, 1030), (0, 1030)]
BOX = [(5000, 0), (6000, 0), (6000, 1000), (5000, 1000)]


class TestSmoothed:
    """The exact port, against the reference."""

    @pytest.mark.parametrize("d", [30, 50, 100])
    def test_the_staircase_matches_the_reference(self, tmp_path, d):
        layer, region = _written(tmp_path, f"st{d}", [STAIR, BOX])
        got = layer.smoothed(d / 1000)
        want = region.smoothed(d)
        assert _rings(got) == _kl_rings(want)

    def test_it_removes_vertices_and_holds_the_deviation(self, tmp_path):
        layer, region = _written(tmp_path, "dev", [STAIR])
        got = layer.smoothed(0.05)
        want = region.smoothed(50)
        assert _rings(got) == _kl_rings(want)
        x, _y, sizes, _ = got.row_vertices()
        assert int(sizes[0]) < len(STAIR)     # something happened

    def test_hv_keep_changes_the_answer(self, tmp_path):
        """A 45-degree jog smooths freely; hv_keep pins the manhattan
        vertices around it."""
        zig = [(0, 0), (2000, 0), (2000, 960), (1960, 1000), (0, 1000)]
        layer, region = _written(tmp_path, "hv", [zig])
        loose = layer.smoothed(0.06)
        kept = layer.smoothed(0.06, True)
        want_l = region.smoothed(60)
        want_k = region.smoothed(60, True)
        assert _rings(loose) == _kl_rings(want_l)
        assert _rings(kept) == _kl_rings(want_k)
        assert _rings(loose) != _rings(kept)  # the option discriminates

    def test_a_hole_smooths_as_its_own_contour(self, tmp_path):
        plate = [(0, 0), (4000, 0), (4000, 4000), (0, 4000)]
        layer, region = _written(tmp_path, "hole", [plate])
        inner = [(1000, 1000), (3000, 1000), (3000, 2970),
                 (2500, 2970), (2500, 3000), (1000, 3000)]
        hole_l, hole_r = _written(tmp_path, "hole2", [inner])
        donut = layer - hole_l
        want = (region - hole_r).smoothed(50)
        got = donut.smoothed(0.05)
        assert int(got.area().value) == want.area()

    def test_below_any_jog_nothing_changes(self, tmp_path):
        """d smaller than every feature: identity, both engines."""
        layer, region = _written(tmp_path, "tiny", [STAIR])
        got = layer.smoothed(0.01)
        want = region.smoothed(10)
        assert _rings(got) == _kl_rings(want)

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _region = _written(tmp_path, "em", [BOX])
        assert layer.select([]).smoothed(0.05).size == 0

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "er", [BOX])
        with pytest.raises(TypeError):
            layer.to_edges().smoothed(0.05)


class TestRoundedCorners:
    """The float mirror, measured against the reference."""

    @pytest.mark.parametrize("inner,outer,n", [(200, 300, 32),
                                               (100, 100, 16),
                                               (0, 300, 64)])
    def test_a_box_matches_the_reference(self, tmp_path, inner,
                                         outer, n):
        layer, region = _written(tmp_path, f"b{inner}{n}", [BOX])
        got = layer.rounded_corners(inner / 1000, outer / 1000, n)
        want = region.rounded_corners(inner, outer, n)
        assert _rings(got) == _kl_rings(want)

    def test_an_l_rounds_both_ways(self, tmp_path):
        """The L has a concave corner: inner and outer both fire."""
        ell = [(0, 0), (2000, 0), (2000, 800), (1000, 800),
               (1000, 2000), (0, 2000)]
        layer, region = _written(tmp_path, "ell", [ell])
        got = layer.rounded_corners(0.2, 0.3, 32)
        want = region.rounded_corners(200, 300, 32)
        assert _rings(got) == _kl_rings(want)

    def test_the_radii_discriminate(self, tmp_path):
        ell = [(0, 0), (2000, 0), (2000, 800), (1000, 800),
               (1000, 2000), (0, 2000)]
        layer, _region = _written(tmp_path, "disc", [ell])
        a = layer.rounded_corners(0.2, 0.3, 32)
        b = layer.rounded_corners(0.1, 0.3, 32)
        c = layer.rounded_corners(0.2, 0.3, 16)
        assert _rings(a) != _rings(b)         # inner radius matters
        assert _rings(a) != _rings(c)         # n matters

    def test_a_narrow_bar_shrinks_its_radius(self, tmp_path):
        """The reference's automatic shrink where edges are short."""
        bar = [(0, 0), (300, 0), (300, 2000), (0, 2000)]
        layer, region = _written(tmp_path, "bar", [bar])
        got = layer.rounded_corners(0.0, 0.4, 32)
        want = region.rounded_corners(0, 400, 32)
        assert _rings(got) == _kl_rings(want)

    def test_a_hole_rounds_too(self, tmp_path):
        layer, region = _written(tmp_path, "rh", [
            [(0, 0), (4000, 0), (4000, 4000), (0, 4000)]])
        hole_l, hole_r = _written(tmp_path, "rh2", [
            [(1000, 1000), (3000, 1000), (3000, 3000), (1000, 3000)]])
        donut = layer - hole_l
        got = donut.rounded_corners(0.2, 0.3, 32)
        want = (region - hole_r).rounded_corners(200, 300, 32)
        assert int(got.area().value) == want.area()

    def test_a_bad_point_count_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "bad", [BOX])
        with pytest.raises(TypeError, match="circle points"):
            layer.rounded_corners(0.1, 0.1, 2)
        with pytest.raises(TypeError, match="circle points"):
            layer.rounded_corners(0.1, 0.1, 32.5)
