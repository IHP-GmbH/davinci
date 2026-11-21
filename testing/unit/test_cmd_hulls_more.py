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
"""``hulls``, ``extended_out``, ``in_and_out``, ``inside_outside_part``,
``is_edge_pairs`` -- the small half of group 6, against the reference.

``hulls`` is ``holes``' twin, keeping the union's OTHER verdict, and
the donut is its witness: the plate comes back whole, the hole gone,
which is also where the keyhole store makes the merge the algorithm.
``extended_out`` is ``extended(0, 0, d, 0)`` by the reference's own
equivalence. The two tuple commands answer exactly their standalone
halves. ``is_edge_pairs`` answers the kind, the ``?`` dropped as
``is_empty`` dropped it.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, layers):
    """Write polygons to a GDS; return davinci layers and regions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    layers : dict
        ``{layer: [(hull, holes), ...]}`` point lists, dbu.

    Returns
    -------
    tuple of dict
        ``(davinci layers, klayout regions)`` by layer number.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    regions = {}
    for number, polygons in layers.items():          # loop-ok: fixtures
        lay = layout.layer(number, 0)
        region = kdb.Region()
        for hull, holes in polygons:                 # loop-ok: fixtures
            poly = kdb.Polygon([kdb.Point(*p) for p in hull])
            for hole in holes:                       # loop-ok: fixtures
                poly.insert_hole([kdb.Point(*p) for p in hole])
            top.shapes(lay).insert(poly)
            region.insert(poly)
        regions[number] = region
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    opened = davinci.Layout(path)
    return {n: opened.read_layer(n, 0) for n in layers}, regions


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _region_of(layer):
    """A davinci polygon layer as a KLayout region, ring by ring."""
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
    """Assert a davinci layer covers exactly a KLayout region."""
    assert int(got.area().value) == want.area()
    assert (_region_of(got).merged() ^ want).area() == 0


class TestHulls:
    """The union's outer boundaries, holes gone."""

    def test_the_donut_comes_back_whole(self, tmp_path):
        layers, regions = _written(tmp_path, "donut", {1: [
            (_rect(0, 0, 3000, 3000), [_rect(1000, 1000, 2000, 2000)])]})
        got = layers[1].hulls()
        want = regions[1].merged().hulls()
        assert want.area() == 3000 * 3000    # the hole really is gone
        assert got.size == want.count() == 1
        _same(got, want)

    def test_a_generated_donut_loses_its_keyhole_cut(self, tmp_path):
        """The boolean's keyhole resolves to a clean hull."""
        layers, regions = _written(tmp_path, "gen", {
            1: [(_rect(0, 0, 3000, 3000), [])],
            2: [(_rect(1000, 1000, 2000, 2000), [])]})
        donut = layers[1] - layers[2]
        got = donut.hulls()
        want = (regions[1] - regions[2]).hulls()
        assert got.size == want.count() == 1
        _same(got, want)
        x, _y, sizes, _ = got.row_vertices()
        assert int(sizes[0]) == 4            # a plain box, cut gone

    def test_a_holeless_layer_is_unchanged(self, tmp_path):
        layers, regions = _written(tmp_path, "plain", {1: [
            (_rect(0, 0, 1000, 1000), []),
            (_rect(2000, 0, 3000, 500), [])]})
        got = layers[1].hulls()
        want = regions[1].merged().hulls()
        assert got.size == want.count() == 2
        _same(got, want)

    def test_two_hole_islands(self, tmp_path):
        layers, regions = _written(tmp_path, "two", {1: [
            (_rect(0, 0, 3000, 3000), [_rect(500, 500, 1200, 1200),
                                       _rect(1800, 1800, 2500, 2500)]),
            (_rect(5000, 0, 6000, 1000), [])]})
        got = layers[1].hulls()
        want = regions[1].merged().hulls()
        assert got.size == want.count() == 2
        _same(got, want)

    def test_holes_and_hulls_partition_the_plate(self, tmp_path):
        """hulls area == merged area + holes area, the split's proof."""
        layers, _regions = _written(tmp_path, "part", {1: [
            (_rect(0, 0, 3000, 3000), [_rect(1000, 1000, 2000, 2000)])]})
        hulls = layers[1].hulls()
        holes = layers[1].holes()
        merged = layers[1].merged()
        assert int(hulls.area().value) == \
            int(merged.area().value) + int(holes.area().value)

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layers, _regions = _written(tmp_path, "ref", {1: [
            (_rect(0, 0, 100, 100), [])]})
        with pytest.raises(TypeError):
            layers[1].to_edges().hulls()


class TestExtendedOut:
    """The reference's own equivalence, and the sided-ness."""

    def test_it_is_extended_0_0_d_0(self, tmp_path):
        layers, regions = _written(tmp_path, "eq", {1: [
            (_rect(0, 0, 1000, 1000), [])]})
        edges = layers[1].to_edges()
        got = edges.extended_out(0.2)
        alias = edges.extended(0, 0, 0.2, 0)
        assert int(got.area().value) == int(alias.area().value)
        want = regions[1].merged().edges().extended_out(200)
        _same(got, want)

    def test_out_and_in_sit_on_opposite_sides(self, tmp_path):
        """extended_out hugs the outside: it leaves the material."""
        layers, _regions = _written(tmp_path, "side", {1: [
            (_rect(0, 0, 1000, 1000), [])]})
        edges = layers[1].to_edges()
        out = edges.extended_out(0.2)
        inner = edges.extended_in(0.2)
        assert int((out & layers[1]).area().value) == 0
        assert int((inner - layers[1]).area().value) == 0


class TestTheTuplePairs:
    """in_and_out and inside_outside_part, halves and partitions."""

    def test_in_and_out_is_in_and_not_in(self, tmp_path):
        layers, _regions = _written(tmp_path, "iao", {
            1: [(_rect(0, 0, 1000, 1000), []),
                (_rect(2000, 0, 3000, 1000), [])],
            2: [(_rect(0, 0, 1000, 1000), [])]})
        inside, outside = layers[1].in_and_out(layers[2])
        assert inside.size == layers[1].in_(layers[2]).size == 1
        assert outside.size == layers[1].not_in(layers[2]).size == 1
        assert inside.size + outside.size == layers[1].size

    def test_inside_outside_part_is_its_halves(self, tmp_path):
        layers, regions = _written(tmp_path, "iop", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(500, -100, 1500, 1100), [])]})
        edges = layers[1].to_edges()
        got_in, got_out = edges.inside_outside_part(layers[2])
        want_in = regions[1].merged().edges().inside_part(regions[2])
        want_out = regions[1].merged().edges().outside_part(regions[2])
        a_in = edges.inside_part(layers[2])
        a_out = edges.outside_part(layers[2])

        def rows(layer):
            arr = layer.edge_array
            return {(int(arr.x1[i]), int(arr.y1[i]),
                     int(arr.x2[i]), int(arr.y2[i]))
                    for i in range(layer.size)}      # loop-ok: rows

        def kl_rows(edges_):
            return {(e.x1, e.y1, e.x2, e.y2)
                    for e in edges_.each()}          # loop-ok: rows

        assert rows(got_in) == rows(a_in) == kl_rows(want_in)
        assert rows(got_out) == rows(a_out) == kl_rows(want_out)
        assert len(kl_rows(want_in)) > 0     # the fixture can fire


class TestIsEdgePairs:
    """The kind predicate, over all four kinds."""

    def test_the_four_kinds_answer(self, tmp_path):
        layers, _regions = _written(tmp_path, "kinds", {1: [
            (_rect(0, 0, 1000, 5000), [])]})
        poly = layers[1]
        assert not poly.is_edge_pairs()
        assert not poly.to_edges().is_edge_pairs()
        assert poly.width(1.5).is_edge_pairs()
        assert poly.width(1.5).select([0]).is_edge_pairs()
