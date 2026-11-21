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
"""``xor`` -- the area covered by exactly one of two layers.

EVERY ANSWER HERE IS THE REFERENCE'S, computed by KLayout in process on
the same shapes: the polygon form against ``Region ^ Region``, the edge
form against ``Edges ^ Edges``, compared as covered geometry and, where
the two engines' output conventions agree, as exact polygon sets.

THE POLYGON ANSWER IS RAW: ``(a - b)`` JOINED with ``(b - a)``. The two
halves never overlap, so their union is their concatenation, and nothing
merges the pieces afterwards (a command that reads merged polygons merges
them itself). Where the piece counts DIVERGE from the reference's the
divergence is pinned, not skipped, with both engines' numbers asserted so
a change on either side fails:

* ABUT -- two result pieces sharing a full edge stay TWO, on both
  engines: the reference's boolean sweep leaves merely-abutting output
  pieces separate, and the join never fuses them.
* PINCH / PLUG -- two pieces sharing only a VERTEX, or a plug filling the
  hole of the other half, are two pieces here and ONE outline to the
  reference's single sweep (a self-touching outline, or the filled
  plate).

In every class the covered area is identical to the last dbu, and the
geometric XOR of the two engines' answers is empty.
"""

import klayout.db as kdb
import pytest

import davinci


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _written(tmp_path, name, layers):
    """Write polygons to a GDS; return davinci's layers and the regions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    layers : dict
        ``{layer number: [(hull, holes), ...]}`` point lists, in dbu.

    Returns
    -------
    tuple of dict
        ``(davinci layers, klayout regions)``, both by layer number.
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


def _edges_of(layer):
    """A davinci edge layer as a set of ``(x1, y1, x2, y2)`` rows."""
    a = layer.edge_array
    return {(int(a.x1[i]), int(a.y1[i]), int(a.x2[i]), int(a.y2[i]))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_edges(edges):
    """A KLayout ``Edges`` as the same set."""
    return {(e.x1, e.y1, e.x2, e.y2)
            for e in edges.each()}                   # loop-ok: rows


def _covers_the_same(got, want):
    """Assert a davinci layer covers exactly a KLayout region's area.

    Parameters
    ----------
    got : davinci.layer.Layer
        The engine's answer.
    want : klayout.db.Region
        The reference's.
    """
    assert int(got.area().value) == want.area()
    assert (_region_of(got).merged() ^ want).area() == 0


class TestAgainstKLayout:
    """The reference's `^` on shapes where the conventions agree."""

    def test_the_overlap_band(self, tmp_path):
        """Two overlapping boxes: two disjoint exclusive parts."""
        layers, regions = _written(tmp_path, "band", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(0, 500, 1000, 1500), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert want.count() == 2          # the fixture can fire
        assert got.size == want.count()
        _covers_the_same(got, want)

    def test_disjoint_layers_pass_both_through(self, tmp_path):
        """No overlap at all: the xor is the join of both, merged."""
        layers, regions = _written(tmp_path, "disjoint", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(5000, 0, 6000, 1000), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert got.size == want.count() == 2
        _covers_the_same(got, want)

    def test_containment_leaves_a_donut(self, tmp_path):
        """A box inside a bigger one: the ring between the outlines."""
        layers, regions = _written(tmp_path, "donut", {
            1: [(_rect(0, 0, 3000, 3000), [])],
            2: [(_rect(1000, 1000, 2000, 2000), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert want.area() == 3000 * 3000 - 1000 * 1000
        assert got.size == want.count() == 1
        _covers_the_same(got, want)

    def test_a_hole_against_the_plug_that_fills_it(self, tmp_path):
        """A donut xor its plug covers the full plate: donut + plug, raw.

        The reference's sweep answers ONE filled plate; the join answers
        the two halves as they are -- the donut and the plug -- which
        cover the same plate to the last dbu.
        """
        layers, regions = _written(tmp_path, "plug", {
            1: [(_rect(0, 0, 3000, 3000),
                 [_rect(1000, 1000, 2000, 2000)])],
            2: [(_rect(1000, 1000, 2000, 2000), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert want.area() == 3000 * 3000
        assert (got.size, want.count()) == (2, 1)
        assert got.merged().size == 1                  # the plate
        _covers_the_same(got, want)

    def test_it_is_commutative(self, tmp_path):
        """`a.xor(b)` and `b.xor(a)` are the same geometry."""
        layers, _regions = _written(tmp_path, "comm", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(500, -200, 1500, 700), [])]})
        ab, ba = layers[1].xor(layers[2]), layers[2].xor(layers[1])
        assert int(ab.area().value) == int(ba.area().value)
        assert (_region_of(ab).merged() ^ _region_of(ba).merged()) \
            .area() == 0

    def test_the_identity_or_minus_and(self, tmp_path):
        """`a.xor(b)` covers exactly `(a | b) - (a & b)`."""
        layers, _regions = _written(tmp_path, "ident", {
            1: [(_rect(0, 0, 1000, 1000), []),
                (_rect(2000, 0, 2500, 500), [])],
            2: [(_rect(500, 500, 1500, 1500), [])]})
        a, b = layers[1], layers[2]
        got = a.xor(b)
        other = (a | b) - (a & b)
        assert int(got.area().value) == int(other.area().value)
        assert (_region_of(got).merged() ^
                _region_of(other).merged()).area() == 0


class TestEdges:
    """The edge form, against the reference's ``Edges ^ Edges``."""

    def test_overlapping_collinear_edges(self, tmp_path):
        """The parts on exactly one side survive, pointing their way."""
        layers, regions = _written(tmp_path, "eband", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(500, 0, 1500, 1000), [])]})
        got = layers[1].to_edges().xor(layers[2].to_edges())
        want = regions[1].merged().edges() ^ regions[2].merged().edges()
        assert want.count() > 0           # the fixture can fire
        assert _edges_of(got) == _kl_edges(want)

    def test_identical_edge_sets_cancel_to_nothing(self, tmp_path):
        """xor with an identical edge set is empty."""
        layers, _regions = _written(tmp_path, "eself", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(0, 0, 1000, 1000), [])]})
        got = layers[1].to_edges().xor(layers[2].to_edges())
        assert got.size == 0

    def test_disjoint_edge_sets_pass_both_through(self, tmp_path):
        """Nothing coincident: every edge of both sides survives."""
        layers, regions = _written(tmp_path, "edisj", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(5000, 0, 6000, 1000), [])]})
        got = layers[1].to_edges().xor(layers[2].to_edges())
        want = regions[1].merged().edges() ^ regions[2].merged().edges()
        assert want.count() == 8          # the fixture can fire
        assert _edges_of(got) == _kl_edges(want)


class TestTheConventions:
    """The two adjudicated count divergences, pinned on both engines."""

    def test_abutting_results_stay_two_pieces_on_both(self, tmp_path):
        """Result pieces sharing a full edge: two pieces on both engines.

        The reference's boolean sweep leaves merely-abutting output
        pieces separate, and the join of the two halves never fuses
        them either; merged, they are the one rectangle they cover.
        """
        layers, regions = _written(tmp_path, "abut", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(1000, 0, 2000, 1000), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert (got.size, want.count()) == (2, 2)
        assert got.merged().size == 1
        _covers_the_same(got, want)

    def test_the_pinched_xor_is_two_pieces_here_one_there(self, tmp_path):
        """Exclusive parts meeting at two corners: 2 pieces here, 1 there.

        Two overlapping boxes whose exclusive parts touch only at the
        intersection's opposite corners. The reference writes ONE
        self-touching outline with the intersection as a HOLE; the join
        keeps the two exclusive L-shapes, which MERGE into that same one
        outline (two shapes touching at a point merge into one polygon,
        the kissing-corner rows of the GF180 campaign). Identical area.
        """
        layers, regions = _written(tmp_path, "pinch", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(500, 500, 1500, 1500), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert (got.size, want.count()) == (2, 1)
        assert got.merged().size == 1
        assert [p.holes() for p in want.each()] == [1]
        _covers_the_same(got, want)


class TestTheBoundary:
    """Exactly touching, one dbu apart, one dbu overlapping."""

    @pytest.mark.parametrize("gap,parts,merged", [(1, 2, 2), (0, 2, 1),
                                                  (-1, 2, 2)],
                             ids=["one-dbu-apart", "touching",
                                  "one-dbu-overlap"])
    def test_the_seam_one_dbu_either_side(self, tmp_path, gap, parts,
                                          merged):
        """The xor area tracks the overlap to the last dbu.

        Touching, the two halves are the two boxes, two pieces that
        merge into one; apart or overlapping, two either way.
        """
        layers, regions = _written(tmp_path, f"seam{gap}", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(1000 + gap, 0, 2000 + gap, 1000), [])]})
        got = layers[1].xor(layers[2])
        want = regions[1] ^ regions[2]
        assert got.size == parts
        assert got.merged().size == merged
        assert int(got.area().value) == want.area() \
            == 2_000_000 - (2000 if gap == -1 else 0)
        _covers_the_same(got, want)


class TestDegenerates:
    """Empty operands, self, and a zero-width sliver."""

    def test_xor_with_self_is_empty(self, tmp_path):
        layers, _regions = _written(tmp_path, "self", {
            1: [(_rect(0, 0, 1000, 1000), [])]})
        assert layers[1].xor(layers[1]).size == 0

    def test_an_empty_argument_returns_the_receiver_merged(self, tmp_path):
        layers, regions = _written(tmp_path, "emptyb", {
            1: [(_rect(0, 0, 1000, 1000), []),
                (_rect(500, 0, 1500, 1000), [])],
            2: [(_rect(9000, 9000, 9100, 9100), [])]})
        empty = layers[2].select([])
        got = layers[1].xor(empty)
        assert got.size == 1              # the two boxes merge
        assert int(got.area().value) == regions[1].merged().area()

    def test_an_empty_receiver_returns_the_argument_merged(self, tmp_path):
        layers, regions = _written(tmp_path, "emptya", {
            1: [(_rect(9000, 9000, 9100, 9100), [])],
            2: [(_rect(0, 0, 1000, 1000), [])]})
        empty = layers[1].select([])
        got = empty.xor(layers[2])
        assert got.size == 1
        assert int(got.area().value) == regions[2].area()

    def test_two_empties_are_empty(self, tmp_path):
        layers, _regions = _written(tmp_path, "empty2", {
            1: [(_rect(0, 0, 100, 100), [])]})
        empty = layers[1].select([])
        assert empty.xor(empty).size == 0

    def test_a_coincident_pair_of_polygons_cancels(self, tmp_path):
        """Two identical polygons on the two layers xor to nothing."""
        layers, _regions = _written(tmp_path, "coinc", {
            1: [(_rect(0, 0, 777, 777), [])],
            2: [(_rect(0, 0, 777, 777), [])]})
        assert layers[1].xor(layers[2]).size == 0


class TestRefusals:
    """What xor will not do, and the reference will not either."""

    def test_a_polygon_receiver_refuses_an_edge_argument(self, tmp_path):
        layers, _regions = _written(tmp_path, "mixp", {
            1: [(_rect(0, 0, 1000, 1000), [])]})
        with pytest.raises(TypeError, match="same type on both sides"):
            layers[1].xor(layers[1].to_edges())

    def test_an_edge_receiver_refuses_a_polygon_argument(self, tmp_path):
        """The reference raises here too -- and `-` would CLIP instead,
        so silently accepting this pair would run the wrong command."""
        layers, _regions = _written(tmp_path, "mixe", {
            1: [(_rect(0, 0, 1000, 1000), [])]})
        with pytest.raises(TypeError, match="same type on both sides"):
            layers[1].to_edges().xor(layers[1])

    def test_a_non_layer_is_refused(self, tmp_path):
        layers, _regions = _written(tmp_path, "nonl", {
            1: [(_rect(0, 0, 1000, 1000), [])]})
        with pytest.raises(TypeError, match="needs a Layer"):
            layers[1].xor(7)

    def test_an_edge_pair_receiver_is_refused(self, tmp_path):
        """The reference documents xor for polygon and edge layers."""
        layers, _regions = _written(tmp_path, "epair", {
            1: [(_rect(0, 0, 1000, 1000), [])],
            2: [(_rect(0, 0, 1000, 1000), [])]})
        pairs = layers[1].width(1.2)
        with pytest.raises(TypeError, match="polygon or edge"):
            pairs.xor(pairs)
