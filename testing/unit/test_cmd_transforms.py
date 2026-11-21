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
"""``moved``/``move``, ``snapped``/``snap``, ``transformed``,
``rotated``/``rotate``, ``scaled``, ``global_transform`` -- group 7.

EVERY ANSWER IS THE REFERENCE'S, from ``Region.moved`` /
``Region.snapped`` / ``Region.transformed`` in process. Quarter-turn
rotations at magnification one are EXACT here -- integer swaps, no
float, no fragility -- and are pinned as equalities. The transcendental
cases (an arbitrary angle, a fractional magnification) run the one
sanctioned float path with the reference's own rounding; their
agreement with the reference is MEASURED by these tests and pinned as
equalities only because both engines round the same float64 products
through the same libm on this machine -- an environment rebuild that
changes libm's last ulp could move a coordinate landing within an ulp
of a half-dbu boundary by ONE DBU, which would be a rounding artifact
and not a geometry defect. ``test_the_transcendental_fragility_note``
is the sentinel that says so in its own name.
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


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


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


def _same(got, want):
    """Geometric equality of a davinci layer and a KLayout region."""
    assert int(got.area().value) == want.area()
    assert (_region_of(got).merged() ^ want.merged()).area() == 0


#: A box and a 3-4-5 triangle, off the origin so signs matter.
POLYS = [_rect(100, 200, 1100, 900),
         [(2000, -500), (2300, -500), (2300, -100)]]


class TestMoved:
    """Translation, both spellings, both receivers."""

    def test_it_matches_the_reference(self, tmp_path):
        layer, region = _written(tmp_path, "mv", POLYS)
        got = layer.moved(0.35, -0.15)
        want = region.moved(350, -150)
        _same(got, want)

    def test_move_is_moved(self, tmp_path):
        layer, _region = _written(tmp_path, "mvv", POLYS)
        a = layer.moved(0.1, 0.2)
        b = layer.move(0.1, 0.2)
        assert (_region_of(a) ^ _region_of(b)).area() == 0

    def test_edges_move_too(self, tmp_path):
        layer, region = _written(tmp_path, "mve", POLYS)
        got = layer.to_edges().moved(-0.07, 0.03)
        want = region.merged().edges().moved(-70, 30)
        arr = got.edge_array
        rows = {(int(arr.x1[i]), int(arr.y1[i]),
                 int(arr.x2[i]), int(arr.y2[i]))
                for i in range(got.size)}            # loop-ok: rows
        krows = {(e.x1, e.y1, e.x2, e.y2)
                 for e in want.each()}               # loop-ok: rows
        assert rows == krows

    def test_a_zero_move_is_identity(self, tmp_path):
        layer, _region = _written(tmp_path, "mv0", POLYS)
        got = layer.moved(0.0, 0.0)
        assert (_region_of(got) ^ _region_of(layer)).area() == 0


class TestSnapped:
    """The grid snap, both spellings, the reference's own rounding."""

    @pytest.mark.parametrize("grids", [(50,), (50, 30), (100,),
                                       (0, 50)],
                             ids=lambda g: str(g))
    def test_it_matches_the_reference(self, tmp_path, grids):
        offgrid = [_rect(103, 207, 1105, 894),
                   _rect(-311, -222, -13, -49)]
        layer, region = _written(tmp_path, "sn", offgrid)
        got = layer.snapped(*[g / 1000 for g in grids])
        want = region.snapped(grids[0], grids[-1])
        _same(got, want)

    def test_snap_is_snapped(self, tmp_path):
        layer, _region = _written(tmp_path, "snn", [_rect(3, 7, 1001,
                                                          507)])
        a = layer.snapped(0.05)
        b = layer.snap(0.05)
        assert (_region_of(a) ^ _region_of(b)).area() == 0

    def test_half_a_grid_snaps_up_on_either_sign(self, tmp_path):
        """The reference's own asymmetry: 25 -> 50 and -25 -> 0."""
        layer, region = _written(tmp_path, "half", [
            _rect(25, 25, 1025, 1025), _rect(-1025, -1025, -25, -25)])
        got = layer.snapped(0.05)
        want = region.snapped(50, 50)
        _same(got, want)

    def test_a_zero_grid_leaves_the_axis_alone(self, tmp_path):
        layer, region = _written(tmp_path, "zx", [_rect(103, 207,
                                                        1103, 907)])
        got = layer.snapped(0.0, 0.05)
        want = region.snapped(0, 50)
        _same(got, want)


class TestTransformed:
    """Quarter turns exactly; the float path measured and pinned."""

    @pytest.mark.parametrize("deg", [90, 180, 270, 0])
    def test_quarter_turns_are_exact(self, tmp_path, deg):
        layer, region = _written(tmp_path, f"q{deg}", POLYS)
        got = layer.rotated(deg)
        want = region.transformed(kdb.ICplxTrans(1.0, deg, False, 0, 0))
        _same(got, want)

    def test_rotate_is_rotated(self, tmp_path):
        layer, _region = _written(tmp_path, "rr", POLYS)
        a, b = layer.rotated(90), layer.rotate(90)
        assert (_region_of(a) ^ _region_of(b)).area() == 0

    def test_the_mirror_keeps_the_winding_lawful(self, tmp_path):
        """A mirrored layer still merges and measures -- the store's
        winding was restored, or the union would misread it."""
        layer, region = _written(tmp_path, "mir", POLYS)
        got = layer.transformed(mirror=True)
        want = region.transformed(kdb.ICplxTrans(1.0, 0.0, True, 0, 0))
        _same(got, want)
        assert int(got.merged().area().value) == want.merged().area()

    def test_displacement_applies_last(self, tmp_path):
        layer, region = _written(tmp_path, "dl", POLYS)
        got = layer.transformed(rotation=90, dx=1.0, dy=-0.5)
        want = region.transformed(kdb.ICplxTrans(1.0, 90.0, False,
                                                 1000, -500))
        _same(got, want)

    def test_an_integer_magnification_matches(self, tmp_path):
        layer, region = _written(tmp_path, "m2", POLYS)
        got = layer.scaled(2)
        want = region.transformed(kdb.ICplxTrans(2.0))
        _same(got, want)

    def test_the_transcendental_fragility_note(self, tmp_path):
        """An arbitrary angle and a fractional scale, against the
        reference. PINNED AS EQUALITY, measured on this machine: both
        engines form the same float64 products through the same libm
        and round half away from zero once. If an environment rebuild
        ever flips this test by single dbus on single vertices, that
        is the documented rounding artifact of a transcendental --
        re-measure and re-pin at the observed tolerance rather than
        treating it as a geometry regression."""
        layer, region = _written(tmp_path, "fr", POLYS)
        got = layer.transformed(rotation=33.5, magnification=1.25)
        want = region.transformed(kdb.ICplxTrans(1.25, 33.5, False,
                                                 0, 0))
        assert (_region_of(got) ^ want).area() == 0

    def test_options_change_the_answer(self, tmp_path):
        layer, _region = _written(tmp_path, "opt", POLYS)
        base = _region_of(layer.transformed())
        assert (_region_of(layer.transformed(rotation=90)) ^ base) \
            .area() != 0
        assert (_region_of(layer.transformed(magnification=2)) ^ base) \
            .area() != 0
        assert (_region_of(layer.transformed(mirror=True)) ^ base) \
            .area() != 0
        assert (_region_of(layer.transformed(dx=0.1)) ^ base) \
            .area() != 0


class TestGlobalTransform:
    """The layout-level transform, applied to reads made after it.

    THE WRAPPER IS THE SUBJECT: ``davinci.Layout`` is what a run
    holds, and ``global_transform`` lives there -- ``Layer.layout``
    hands back the CORE object on purpose (reports check identity
    against it), so these tests hold the wrapper as a deck would.
    """

    @staticmethod
    def _opened(tmp_path, name):
        """The fixture's file as a HELD wrapper plus the region."""
        layer, region = _written(tmp_path, name, POLYS)
        del layer
        path = str(tmp_path / f"{name}.gds")
        return davinci.Layout(path), region

    def test_reads_after_it_are_transformed(self, tmp_path):
        """One read per layer per layout is the engine's contract, so
        the transformed and the cleared reads use fresh opens."""
        layout, region = self._opened(tmp_path, "gt")
        layout.global_transform(rotation=90, dy=0.1)
        got = layout.read_layer(1, 0)
        want = region.transformed(kdb.ICplxTrans(1.0, 90.0, False,
                                                 0, 100))
        _same(got, want)
        fresh, _region = self._opened(tmp_path, "gt2")
        fresh.global_transform(rotation=90, dy=0.1)
        fresh.global_transform()
        back = fresh.read_layer(1, 0)
        _same(back, region)

    def test_the_reference_example_composes(self, tmp_path):
        """rotate(90) then shift up 100 um -- the doc's own case."""
        layout, region = self._opened(tmp_path, "gtex")
        layout.global_transform(rotation=90, dy=100.0)
        got = layout.read_layer(1, 0)
        want = region.transformed(kdb.ICplxTrans(1.0, 90.0, False,
                                                 0, 100000))
        _same(got, want)
        layout.global_transform()

    def test_labels_refuse_under_a_global_transform(self, tmp_path):
        layout, _region = self._opened(tmp_path, "gtl")
        layout.global_transform(rotation=90)
        with pytest.raises(NotImplementedError, match="text receiver"):
            layout.read_labels(1, 0)
        layout.global_transform()


class TestRefusals:
    """The grammar's edges."""

    def test_a_zero_magnification_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "z", POLYS)
        with pytest.raises(TypeError, match="positive"):
            layer.transformed(magnification=0)

    def test_a_wrong_snap_arity_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "sa", POLYS)
        with pytest.raises(TypeError, match="one grid or two"):
            layer.snapped()
        with pytest.raises(TypeError, match="one grid or two"):
            layer.snapped(0.1, 0.2, 0.3)

    def test_an_edge_pair_receiver_refuses_moved(self, tmp_path):
        layer, _region = _written(tmp_path, "tx", POLYS)
        with pytest.raises(TypeError):
            layer.width(0.5).moved(0.1, 0.1)
