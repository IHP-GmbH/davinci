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
"""``andnot`` -- AND and NOT of one operand pair, as two layers.

The reference's contract is the PAIR: a two-element answer for the
``(and_result, not_result) = l1.andnot(l2)`` destructuring, each element
exactly what the standalone boolean returns. So every case here holds
both elements against KLayout's ``&`` and ``-`` on the same shapes AND
against davinci's own standalone booleans -- an ``andnot`` whose halves
drifted from ``a & b`` / ``a - b`` would be two new commands, not one.

The reference allows an edge receiver a REGION argument -- the clip
pair -- and a polygon receiver only a polygon argument. Both directions
of that asymmetry are pinned.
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
        ``{layer number: [corner lists]}``, in dbu.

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
        for points in polygons:                      # loop-ok: fixtures
            poly = kdb.Polygon([kdb.Point(*p) for p in points])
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
    """Assert a davinci layer covers exactly a KLayout region's area."""
    assert int(got.area().value) == want.area()
    assert (_region_of(got).merged() ^ want).area() == 0


def _like_the_standalone(pair, left, right):
    """Assert the two halves ARE `left & right` and `left - right`.

    Parameters
    ----------
    pair : tuple of davinci.layer.Layer
        What ``andnot`` returned.
    left, right : davinci.layer.Layer
        The operands, replayed through the standalone booleans.
    """
    got_and, got_not = pair
    want_and, want_not = left & right, left - right
    assert int(got_and.area().value) == int(want_and.area().value)
    assert int(got_not.area().value) == int(want_not.area().value)
    assert got_and.size == want_and.size
    assert got_not.size == want_not.size


class TestAgainstKLayout:
    """Both halves, against the reference's `&` and `-`."""

    def test_the_overlap_pair(self, tmp_path):
        """A plain overlap: the intersection and the exclusive rest."""
        layers, regions = _written(tmp_path, "pair", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(600, 0, 1600, 1000)]})
        got_and, got_not = layers[1].andnot(layers[2])
        want_and = regions[1] & regions[2]
        want_not = regions[1] - regions[2]
        assert want_and.area() > 0        # the fixture can fire
        assert want_not.area() > 0
        _covers_the_same(got_and, want_and)
        _covers_the_same(got_not, want_not)
        assert got_and.size == want_and.count() == 1
        assert got_not.size == want_not.count() == 1

    def test_it_destructures_as_the_reference_shows(self, tmp_path):
        """A two-element answer, AND first -- the documented order."""
        layers, regions = _written(tmp_path, "destr", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(500, 0, 1500, 1000)]})
        pair = layers[1].andnot(layers[2])
        assert isinstance(pair, tuple) and len(pair) == 2
        and_result, not_result = pair
        assert int(and_result.area().value) \
            == (regions[1] & regions[2]).area()
        assert int(not_result.area().value) \
            == (regions[1] - regions[2]).area()

    def test_it_is_directional(self, tmp_path):
        """`a.andnot(b)` and `b.andnot(a)` differ in the NOT half."""
        layers, regions = _written(tmp_path, "direc", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(500, 0, 2500, 1000)]})
        _ab_and, ab_not = layers[1].andnot(layers[2])
        _ba_and, ba_not = layers[2].andnot(layers[1])
        assert int(ab_not.area().value) == (regions[1] - regions[2]).area()
        assert int(ba_not.area().value) == (regions[2] - regions[1]).area()
        assert int(ab_not.area().value) != int(ba_not.area().value)

    def test_the_halves_are_the_standalone_booleans(self, tmp_path):
        """No drift between the pair and `a & b` / `a - b`."""
        layers, _regions = _written(tmp_path, "same", {
            1: [_rect(0, 0, 1000, 1000), _rect(2000, 0, 3000, 500)],
            2: [_rect(500, 200, 2500, 800)]})
        _like_the_standalone(layers[1].andnot(layers[2]),
                             layers[1], layers[2])


class TestEdgeReceivers:
    """Edge against edge, and the clip pair the reference allows."""

    def test_edge_against_edge(self, tmp_path):
        """Coincident parts in the AND half, the rest in the NOT."""
        layers, regions = _written(tmp_path, "ee", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(500, 0, 1500, 1000)]})
        ea = layers[1].to_edges()
        eb = layers[2].to_edges()
        got_and, got_not = ea.andnot(eb)
        ka = regions[1].merged().edges()
        kb = regions[2].merged().edges()
        assert (ka & kb).count() > 0      # the fixture can fire
        assert _edges_of(got_and) == _kl_edges(ka & kb)
        assert _edges_of(got_not) == _kl_edges(ka - kb)

    def test_edge_against_region_is_the_clip_pair(self, tmp_path):
        """A region argument splits the edges INTO and OUT OF it."""
        layers, regions = _written(tmp_path, "er", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(500, -100, 1500, 1100)]})
        edges = layers[1].to_edges()
        got_and, got_not = edges.andnot(layers[2])
        ka = regions[1].merged().edges()
        want_and = ka & regions[2]
        want_not = ka - regions[2]
        assert want_and.count() > 0       # the fixture can fire
        assert _edges_of(got_and) == _kl_edges(want_and)
        assert _edges_of(got_not) == _kl_edges(want_not)


class TestTheBoundary:
    """One dbu around the seam, in the AND half's area."""

    @pytest.mark.parametrize("gap,and_area", [(1, 0), (0, 0),
                                              (-1, 1000)],
                             ids=["one-dbu-apart", "touching",
                                  "one-dbu-overlap"])
    def test_the_seam_one_dbu_either_side(self, tmp_path, gap, and_area):
        """The AND half's area tracks the overlap to the last dbu."""
        layers, regions = _written(tmp_path, f"seam{gap}", {
            1: [_rect(0, 0, 1000, 1000)],
            2: [_rect(1000 + gap, 0, 2000 + gap, 1000)]})
        got_and, got_not = layers[1].andnot(layers[2])
        assert int(got_and.area().value) \
            == (regions[1] & regions[2]).area() == and_area
        assert int(got_not.area().value) \
            == (regions[1] - regions[2]).area() == 1_000_000 - and_area


class TestDegenerates:
    """Empty operands and self."""

    def test_with_self_everything_is_and(self, tmp_path):
        layers, regions = _written(tmp_path, "self", {
            1: [_rect(0, 0, 1000, 1000)]})
        got_and, got_not = layers[1].andnot(layers[1])
        assert int(got_and.area().value) == regions[1].area()
        assert got_not.size == 0

    def test_an_empty_argument_keeps_everything_in_not(self, tmp_path):
        layers, regions = _written(tmp_path, "emptyb", {
            1: [_rect(0, 0, 1000, 1000)]})
        empty = layers[1].select([])
        got_and, got_not = layers[1].andnot(empty)
        assert got_and.size == 0
        assert int(got_not.area().value) == regions[1].area()

    def test_an_empty_receiver_returns_two_empties(self, tmp_path):
        layers, _regions = _written(tmp_path, "emptya", {
            1: [_rect(0, 0, 1000, 1000)]})
        empty = layers[1].select([])
        got_and, got_not = empty.andnot(layers[1])
        assert got_and.size == 0 and got_not.size == 0


class TestRefusals:
    """The reference's own asymmetry, both directions."""

    def test_a_polygon_receiver_refuses_an_edge_argument(self, tmp_path):
        """`requires_region` in the reference: polygons take polygons."""
        layers, _regions = _written(tmp_path, "pe", {
            1: [_rect(0, 0, 1000, 1000)]})
        with pytest.raises(TypeError, match="andnot"):
            layers[1].andnot(layers[1].to_edges())

    def test_an_edge_receiver_refuses_an_edge_pair_argument(self, tmp_path):
        """`requires_edges_or_region`: an edge-pair layer is neither."""
        layers, _regions = _written(tmp_path, "eep", {
            1: [_rect(0, 0, 1000, 1000)]})
        pairs = layers[1].width(1.2)
        with pytest.raises(TypeError, match="edge or polygon"):
            layers[1].to_edges().andnot(pairs)

    def test_a_non_layer_is_refused(self, tmp_path):
        layers, _regions = _written(tmp_path, "nl", {
            1: [_rect(0, 0, 1000, 1000)]})
        with pytest.raises(TypeError, match="andnot"):
            layers[1].andnot("m2")

    def test_an_edge_pair_receiver_is_refused(self, tmp_path):
        """The reference allows edges or regions as the receiver."""
        layers, _regions = _written(tmp_path, "epr", {
            1: [_rect(0, 0, 1000, 1000)]})
        pairs = layers[1].width(1.2)
        with pytest.raises(TypeError, match="polygon or edge"):
            pairs.andnot(pairs)
