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
"""``fill`` / ``fill_with_left`` -- footprints on a step lattice.

THE ORACLE IS THE REFERENCE'S OWN FILL TOOL, run in process:
``Cell.fill_region`` places fill cells into a scratch KLayout layout,
and the INSTANCE POSITIONS read back from that layout are compared --
as exact position sets -- against the boxes davinci returns. The
reference gives its DRC script nothing back at all (it stamps an
output layout davinci does not have, by scope ruling), so returning
the placements as geometry IS the command here, and the left-over
region of ``fill_with_left`` is held against the reference's
``remaining_parts`` output region geometrically.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, polygons, exclude=()):
    """Write polygons to a GDS; return davinci layers and regions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of klayout.db.Polygon
        Layer 1/0 shapes -- the fill region.
    exclude : list of klayout.db.Polygon, optional
        Layer 2/0 shapes -- the exclude region.

    Returns
    -------
    tuple
        ``(fill layer, exclude layer or None, fill Region,
        exclude Region)``.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    region, excl = kdb.Region(), kdb.Region()
    for poly in polygons:                            # loop-ok: fixtures
        top.shapes(layout.layer(1, 0)).insert(poly)
        region.insert(poly)
    for poly in exclude:                             # loop-ok: fixtures
        top.shapes(layout.layer(2, 0)).insert(poly)
        excl.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    opened = davinci.Layout(path)
    return (opened.read_layer(1, 0),
            opened.read_layer(2, 0) if exclude else None, region, excl)


def _kl_fill(region, box, rs, cs, origin, exclude=None, left=False):
    """The reference's fill, as instance positions and the left region.

    Parameters
    ----------
    region : klayout.db.Region
        The fill region, dbu.
    box : tuple of int
        ``(x0, y0, x1, y1)`` footprint, dbu.
    rs, cs : tuple of int
        Step vectors, dbu.
    origin : tuple of int or None
        Fixed origin, or None for the reference's per-polygon mode.
    exclude : klayout.db.Region, optional
        The exclude region.
    left : bool, optional
        Collect the remaining parts.

    Returns
    -------
    tuple
        ``(set of (x, y) positions, Region or None)``.
    """
    scratch = kdb.Layout()
    scratch.dbu = 0.001
    top = scratch.create_cell("SCRATCH_TOP")
    cell = scratch.create_cell("UNIT")
    cell.shapes(scratch.layer(1, 0)).insert(
        kdb.Box(box[0], box[1], box[2], box[3]))
    remaining = kdb.Region() if left else None
    top.fill_region(region, cell.cell_index(),
                    kdb.Box(box[0], box[1], box[2], box[3]),
                    kdb.Vector(*rs), kdb.Vector(*cs),
                    kdb.Point(*origin) if origin is not None else None,
                    remaining, kdb.Vector(0, 0), remaining, kdb.Box(),
                    exclude if exclude is not None else kdb.Region())
    got = set()
    for inst in top.each_inst():                     # loop-ok: fixtures
        for t in inst.cell_inst.each_trans():        # loop-ok: fixtures
            got.add((t.disp.x, t.disp.y))
    return got, remaining


def _positions(layer, box):
    """A davinci placement layer as the set of anchor positions."""
    x, y, sizes, _ = layer.row_vertices()
    out = set()
    off = 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        xs = [int(x[off + i]) for i in range(n)]
        ys = [int(y[off + i]) for i in range(n)]
        out.add((min(xs) - box[0], min(ys) - box[1]))
        off += n
    return out


def _region_of(layer):
    """A davinci polygon layer as a KLayout region."""
    x, y, sizes, _ = layer.row_vertices()
    region = kdb.Region()
    off = 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        pts = [kdb.Point(int(x[off + i]), int(y[off + i]))
               for i in range(n)]
        off += n
        region.insert(kdb.Polygon(pts, True))
    return region


BOX = (0, 0, 1000, 1000)              # a 1 x 1 um footprint, dbu
BOX_UM = (0.0, 0.0, 1.0, 1.0)


class TestFixedOrigin:
    """The deterministic lattice, against the reference's placements."""

    def test_a_plate_fills_exactly_as_the_reference(self, tmp_path):
        """A 5.5 x 3.5 plate at 2 um pitch, origin (0, 0)."""
        layer, _e, region, _x = _written(tmp_path, "plate", [
            kdb.Polygon(kdb.Box(0, 0, 5500, 3500))])
        got = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0))
        assert len(want) == 6              # the fixture can fire
        assert _positions(got, BOX) == want

    def test_the_origin_shifts_the_answer(self, tmp_path):
        """origin (0.5, 0.5) places a different, smaller lattice."""
        layer, _e, region, _x = _written(tmp_path, "shift", [
            kdb.Polygon(kdb.Box(0, 0, 5500, 3500))])
        moved = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.5, 0.5))
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (500, 500))
        assert _positions(moved, BOX) == want
        base = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        assert _positions(moved, BOX) != _positions(base, BOX)

    def test_default_steps_are_the_footprint_pitch(self, tmp_path):
        """No steps: cells tile seamlessly at the footprint size."""
        layer, _e, region, _x = _written(tmp_path, "dflt", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        got = layer.fill(BOX_UM, origin=(0.0, 0.0))
        want, _ = _kl_fill(region, BOX, (1000, 0), (0, 1000), (0, 0))
        assert len(want) == 8
        assert _positions(got, BOX) == want

    def test_a_skewed_lattice(self, tmp_path):
        """hstep (2, 0.5): each row shifts up -- both engines agree."""
        layer, _e, region, _x = _written(tmp_path, "skew", [
            kdb.Polygon(kdb.Box(0, 0, 8000, 6000))])
        got = layer.fill(BOX_UM, (2.0, 0.5), 2.0, origin=(0.0, 0.0))
        want, _ = _kl_fill(region, BOX, (2000, 500), (0, 2000), (0, 0))
        assert len(want) > 4
        assert _positions(got, BOX) == want

    def test_an_l_shape_only_hosts_where_it_fits(self, tmp_path):
        """The notch of an L stays unfilled on both engines."""
        ell = kdb.Polygon([kdb.Point(0, 0), kdb.Point(6000, 0),
                           kdb.Point(6000, 1500), kdb.Point(1500, 1500),
                           kdb.Point(1500, 6000), kdb.Point(0, 6000)])
        layer, _e, region, _x = _written(tmp_path, "ell", [ell])
        got = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0))
        assert _positions(got, BOX) == want

    def test_the_exclude_region_blocks_placements(self, tmp_path):
        """An exclude patch removes exactly the reference's cells."""
        layer, excl_l, region, excl = _written(
            tmp_path, "excl", [kdb.Polygon(kdb.Box(0, 0, 5500, 3500))],
            exclude=[kdb.Polygon(kdb.Box(1800, 0, 2600, 3500))])
        got = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0),
                         exclude=excl_l)
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0),
                           exclude=excl)
        bare, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0))
        assert want < bare                 # the option changes the answer
        assert _positions(got, BOX) == want


class TestAutoOrigin:
    """The reference's per-island anchor, mirrored."""

    def test_an_offset_plate_anchors_at_its_own_corner(self, tmp_path):
        """A plate at (317, 411): auto origin fills from its corner."""
        layer, _e, region, _x = _written(tmp_path, "auto", [
            kdb.Polygon(kdb.Box(317, 411, 5817, 3911))])
        got = layer.fill(BOX_UM, 2.0, 2.0)
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), None)
        assert len(want) == 6
        assert _positions(got, BOX) == want

    def test_two_islands_anchor_independently(self, tmp_path):
        """Each island's lattice starts at its own lowest vertex."""
        layer, _e, region, _x = _written(tmp_path, "isl", [
            kdb.Polygon(kdb.Box(100, 100, 2300, 1300)),
            kdb.Polygon(kdb.Box(5050, 950, 8050, 2150))])
        got = layer.fill(BOX_UM, 1.0, 1.0)
        want, _ = _kl_fill(region, BOX, (1000, 0), (0, 1000), None)
        assert _positions(got, BOX) == want

    def test_auto_differs_from_a_fixed_origin(self, tmp_path):
        """The offset plate under origin (0,0) loses placements."""
        layer, _e, _r, _x = _written(tmp_path, "diff", [
            kdb.Polygon(kdb.Box(317, 411, 2517, 1611))])
        auto = layer.fill(BOX_UM, 1.1, 1.1)
        fixed = layer.fill(BOX_UM, 1.1, 1.1, origin=(0.0, 0.0))
        assert len(_positions(auto, BOX)) > len(_positions(fixed, BOX))


class TestWithLeft:
    """The uncovered remainder, against the reference's region."""

    def test_the_left_region_is_the_references(self, tmp_path):
        layer, _e, region, _x = _written(tmp_path, "left", [
            kdb.Polygon(kdb.Box(0, 0, 5500, 3500))])
        placed, left = layer.fill_with_left(BOX_UM, 2.0, 2.0,
                                            origin=(0.0, 0.0))
        want, remaining = _kl_fill(region, BOX, (2000, 0), (0, 2000),
                                   (0, 0), left=True)
        assert _positions(placed, BOX) == want
        assert (_region_of(left).merged() ^ remaining.merged()).area() \
            == 0

    def test_fill_and_the_pair_agree_on_placements(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "agree", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        alone = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        paired, _left = layer.fill_with_left(BOX_UM, 2.0, 2.0,
                                             origin=(0.0, 0.0))
        assert _positions(alone, BOX) == _positions(paired, BOX)

    def test_margin_grows_the_subtraction_not_the_placement(self, tmp_path):
        """The reference's margin: same cells, bigger holes in left."""
        layer, _e, _r, _x = _written(tmp_path, "margin", [
            kdb.Polygon(kdb.Box(0, 0, 5500, 3500))])
        p0, l0 = layer.fill_with_left(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        p1, l1 = layer.fill_with_left(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0),
                                      margin=0.2)
        assert _positions(p0, BOX) == _positions(p1, BOX)
        assert int(l1.area().value) < int(l0.area().value)


class TestMulti:
    """The repeated auto fill: strictly more coverage, then a fixpoint."""

    def test_multi_places_at_least_as_much(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "multi", [
            kdb.Polygon(kdb.Box(0, 0, 3299, 1099))])
        once = layer.fill(BOX_UM, 1.1, 1.1)
        more = layer.fill(BOX_UM, 1.1, 1.1, multi=True)
        assert more.size >= once.size
        assert more.size > 0

    def test_multi_never_overlaps_its_own_placements(self, tmp_path):
        """Raw and merged area agree: no two placements overlap."""
        layer, _e, _r, _x = _written(tmp_path, "novl", [
            kdb.Polygon(kdb.Box(0, 0, 3299, 1099))])
        more = layer.fill(BOX_UM, 1.1, 1.1, multi=True)
        raw = _region_of(more)
        raw.merged_semantics = False
        assert raw.area() == _region_of(more).merged().area()


class TestDegenerates:
    """Empty rooms and rooms too small to host anything."""

    def test_an_empty_layer_places_nothing(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "empty", [
            kdb.Polygon(kdb.Box(0, 0, 500, 500))])
        got = layer.select([]).fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        assert got.size == 0

    def test_a_room_smaller_than_the_footprint_places_nothing(
            self, tmp_path):
        layer, _e, region, _x = _written(tmp_path, "small", [
            kdb.Polygon(kdb.Box(0, 0, 900, 900))])
        got = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
        want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0))
        assert _positions(got, BOX) == want == set()

    def test_an_exactly_fitting_room_hosts_one(self, tmp_path):
        """The boundary: a 1 x 1 room hosts the 1 x 1 footprint; one
        dbu less on either axis hosts none -- both engines."""
        for w, n in ((1000, 1), (999, 0)):           # loop-ok: fixed
            layer, _e, region, _x = _written(tmp_path, f"fit{w}", [
                kdb.Polygon(kdb.Box(0, 0, w, 1000))])
            got = layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0))
            want, _ = _kl_fill(region, BOX, (2000, 0), (0, 2000), (0, 0))
            assert _positions(got, BOX) == want
            assert len(want) == n


class TestRefusals:
    """The reference's own three step refusals, and the surface's."""

    def test_a_non_positive_main_step_is_refused(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "step0", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        with pytest.raises(ValueError, match="positive x component"):
            layer.fill(BOX_UM, -2.0, 2.0)
        with pytest.raises(ValueError, match="positive x component"):
            layer.fill(BOX_UM, (0.0, 1.0), 2.0)

    def test_a_non_positive_cross_product_is_refused(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "cross", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        with pytest.raises(ValueError, match="cross product"):
            layer.fill(BOX_UM, (2.0, 2.0), (1.0, 1.0))

    def test_a_degenerate_footprint_is_refused(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "deg", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        with pytest.raises(ValueError, match="area"):
            layer.fill((0.0, 0.0, 0.0, 1.0), 2.0, 2.0)

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "edge", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        with pytest.raises(TypeError, match="polygon"):
            layer.to_edges().fill(BOX_UM, 2.0, 2.0)

    def test_multi_with_a_fixed_origin_is_refused(self, tmp_path):
        layer, _e, _r, _x = _written(tmp_path, "mfix", [
            kdb.Polygon(kdb.Box(0, 0, 4000, 2000))])
        with pytest.raises(TypeError, match="multi"):
            layer.fill(BOX_UM, 2.0, 2.0, origin=(0.0, 0.0), multi=True)
