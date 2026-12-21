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
"""A two-layer separation across a gap is not hidden by the partner layer's twin of the receiver's own edge.

The IHP deck's M1.e checks metal1 against its own wide parts (``wide =
metal1.sized(-0.15).sized(0.15)``), so along every wide stretch the two
layers share an edge: the same segment, the same direction. For a pair of
a metal1 edge and a wide edge across a gap, the wide layer's twin of the
metal1 edge meets both connectors of the marker, and the connector rule of
shielding (spec s.6.2) hid the pair. KLayout 0.30.14 does so flat, and deep
wherever the hierarchy leaves the twin edge whole: on FMD_QNC_07a
(TO_Apr2025) a 14.69 um gap of 0.185-0.19 um between two wide metal1
shapes was reported by KLayout deep alone, the twin edge there cut at a
cell boundary. The owner's ruling (05 Dec 2026): the violation is reported.

Amendment A2 (pair_rules.hpp): a shield running along a marker part in the
part's own direction, the other part on the part's empty side, bounds
material BEHIND the part and hides nothing. A shield standing in the gap
still hides the whole marker, as before.

A shape's own boundary drawn on the other layer never pairs with the
shape: a two-layer separation measures between two different shapes (the
owner, 07 Dec 2026, on IHP NBL.c, where pwell_block is drawn on nBuLay and
the twin edges, no longer shields, let the shape's own notch through). An
intruder edge that runs along a subject's own edge, the same direction, is
left out of that subject's pool, as partner and as shield; for every other
subject it pairs as before. Enclosure checks keep such edges: a shape
enclosed by its own twin is enclosed by nothing.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci

A, B = (8, 0), (9, 0)

# The two wide metal1 shapes of FMD_QNC_07a around the gap, in dbu (1 nm), the top one's
# bottom edge tilted by 5 dbu over 14.69 um; their 45-degree chamfers are the reason the
# wide layer is not the identical polygon (KLayout removes identical shapes before shielding).
LINE = [(515005, 590450), (517685, 593130), (532375, 593130), (535055, 590450), (535055, 588000), (515005, 588000)]
PLATE = [(515185, 593320), (517690, 593320), (532380, 593315), (534880, 593315), (534880, 596000), (515185, 596000)]
# The pair KLayout deep reports: the plate's tilted edge (metal1) against the line's top (wide).
M1E_PAIR = (532380, 593315, 517690, 593320, 517685, 593130, 532375, 593130)
# The same gap with the roles swapped: the line's top (metal1) against the plate's wide twin.
M1E_PAIR_SWAPPED = (517685, 593130, 532375, 593130, 532380, 593315, 517690, 593320)


def _box(x1, y1, x2, y2):
    return [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]


def _write(path, shapes):
    """A GDS with the polygons of ``shapes`` ({layer: [points, ...]}) in one cell, dbu 1 nm."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    for layer, polygons in shapes.items():  # loop-ok: fixture
        index = ly.layer(*layer)
        for points in polygons:  # loop-ok: fixture
            top.shapes(index).insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    ly.write(path)
    return path


def _pairs(got, longer_than=0):
    """The edge pairs of a check as 8-tuples in dbu (a then b), those whose a edge is longer than ``longer_than``."""
    arr = got.edge_pair_array
    cols = np.column_stack([np.asarray(getattr(arr, c), dtype=np.int64)
                            for c in ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")])
    length = np.hypot(cols[:, 2] - cols[:, 0], cols[:, 3] - cols[:, 1])
    return {tuple(int(v) for v in row) for row in cols[length > longer_than].tolist()}


@pytest.fixture
def m1e(tmp_path):
    """FMD_QNC_07a's gap: layer A the two shapes, layer B their wide parts, computed as the deck does."""
    layout = davinci.Layout(_write(str(tmp_path / "m1e.gds"), {A: [LINE, PLATE]}))
    a = layout.read_layer(*A)
    return a, a.sized(-0.15).sized(0.15)


class TestTheM1eGap:
    """The deck's expression and its plainer forms report the 14.69 um pair."""

    def test_the_deck_expression_reports_the_gap(self, m1e):
        a, wide = m1e
        got = a.separation(wide, 0.22, davinci.projection_limits(1.001, None))
        assert _pairs(got, longer_than=5000) == {M1E_PAIR, M1E_PAIR_SWAPPED}

    def test_without_the_projection_window(self, m1e):
        a, wide = m1e
        assert {M1E_PAIR, M1E_PAIR_SWAPPED} <= _pairs(a.separation(wide, 0.22))

    def test_transparent_gives_the_same_long_pairs(self, m1e):
        a, wide = m1e
        shielded = _pairs(a.separation(wide, 0.22, davinci.projection_limits(1.001, None)), longer_than=5000)
        transparent = _pairs(a.separation(wide, 0.22, davinci.projection_limits(1.001, None), davinci.transparent),
                             longer_than=5000)
        assert shielded == transparent


class TestTheRuleOnBoxes:
    """Manhattan twins: the twin edge never hides, a longer twin edge never hides, a shape in the gap does."""

    LOW = _box(0, 0, 20000, 3000)
    HIGH = _box(0, 3190, 20000, 6000)
    # edges run with their material on the right (hulls clockwise): a bottom edge leftwards, a top edge rightwards
    LONG_PAIRS = {(20000, 3190, 0, 3190, 0, 3000, 20000, 3000),      # A high's bottom against B low's top
                  (0, 3000, 20000, 3000, 20000, 3190, 0, 3190)}      # A low's top against B high's bottom

    def test_twin_edges_do_not_hide(self, tmp_path):
        layout = davinci.Layout(_write(str(tmp_path / "twins.gds"), {A: [self.LOW, self.HIGH], B: [self.LOW, self.HIGH]}))
        got = layout.read_layer(*A).separation(layout.read_layer(*B), 0.22)
        assert _pairs(got) == self.LONG_PAIRS

    def test_a_twin_edge_reaching_beyond_the_pair_does_not_hide(self, tmp_path):
        wider_high = _box(-5000, 3190, 25000, 6000)
        layout = davinci.Layout(_write(str(tmp_path / "wider.gds"), {A: [self.LOW, self.HIGH], B: [self.LOW, wider_high]}))
        got = layout.read_layer(*A).separation(layout.read_layer(*B), 0.22)
        # the high A box's bottom against the low twin's top; the low A box's top against the
        # wider B box's bottom, whose near part reaches sqrt(220^2 - 190^2) = 111 dbu past the A
        # box on both sides (the euclidean disk at the A edge's ends)
        assert _pairs(got) == {(20000, 3190, 0, 3190, 0, 3000, 20000, 3000),
                               (0, 3000, 20000, 3000, 20111, 3190, -111, 3190)}

    def test_a_shape_standing_in_the_gap_still_hides(self, tmp_path):
        in_the_gap = _box(-100, 3050, 20100, 3140)
        layout = davinci.Layout(_write(str(tmp_path / "gap.gds"),
                                       {A: [self.LOW, self.HIGH], B: [self.LOW, self.HIGH, in_the_gap]}))
        got = _pairs(layout.read_layer(*A).separation(layout.read_layer(*B), 0.22))
        assert not (got & self.LONG_PAIRS), "the shape in the gap hides the 0.19 um pairs"
        # what is reported instead: the 0.05 um pairs on both sides of the shape in the gap
        assert got == {(20000, 3190, 0, 3190, -100, 3140, 20100, 3140),
                       (0, 3000, 20000, 3000, 20100, 3050, -100, 3050)}


class TestTheShapesOwnBoundary:
    """A shape never pairs with its own boundary on the other layer; other shapes still pair."""

    # a U: a 0.19 um slot open at the bottom, its two sides facing each other
    U = [(0, 0), (0, 10000), (10000, 10000), (10000, 0), (4190, 0), (4190, 6000), (4000, 6000), (4000, 0)]
    BELOW = _box(0, -290, 10000, -100)   # a box 0.1 um under the U
    CAP = _box(2000, 9000, 8000, 12000)  # a box across the U's top: merged into the twin, the polygons differ

    def test_the_slot_of_the_identical_twin_is_no_pair(self, tmp_path):
        layout = davinci.Layout(_write(str(tmp_path / "twin_u.gds"), {A: [self.U], B: [self.U]}))
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        assert _pairs(a.separation(b, 0.22)) == set()
        assert _pairs(a.separation(b, 0.22, davinci.euclidean, davinci.without_touching_edges)) == set()
        # the slot IS a space violation of the shape itself
        assert len(a.space(0.22)) == 1

    def test_a_twin_that_is_another_polygon_elsewhere_is_no_pair_either(self, tmp_path):
        # the twin layer's polygon differs (a cap merged on top), yet its slot sides are the U's own
        # boundary: the notch stays the U's own, as on OpenTestChip's pwell_block / nBuLay
        layout = davinci.Layout(_write(str(tmp_path / "twin_u_cap.gds"), {A: [self.U], B: [self.U, self.CAP]}))
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        assert _pairs(a.separation(b, 0.22)) == set()
        assert _pairs(b.separation(a, 0.22)) == set()

    def test_other_shapes_of_the_twin_layer_still_pair(self, tmp_path):
        layout = davinci.Layout(_write(str(tmp_path / "twin_u_box.gds"), {A: [self.U], B: [self.U, self.BELOW]}))
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        got = _pairs(a.separation(b, 0.22))
        # the U's two bottom edges against the box's top, nothing across the slot
        assert len(got) == 2
        assert all(p[1] == 0 and p[3] == 0 and p[5] == -100 and p[7] == -100 for p in got)
        assert _pairs(b.separation(a, 0.22)) == {(p[4], p[5], p[6], p[7], p[0], p[1], p[2], p[3]) for p in got}

    def test_an_edge_a_dbu_off_the_boundary_is_another_shapes_edge(self, tmp_path):
        # the twin's left slot side moved by one dbu: not the U's boundary, so it pairs across the slot
        other = [(0, 0), (0, 10000), (10000, 10000), (10000, 0), (4190, 0), (4190, 6000), (4001, 6000), (4001, 0)]
        layout = davinci.Layout(_write(str(tmp_path / "near_twin.gds"), {A: [self.U], B: [other]}))
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        got = _pairs(a.separation(b, 0.22))
        assert got and all(p[0] == 4190 and p[2] == 4190 and p[4] == 4001 and p[6] == 4001 for p in got)

    def test_enclosure_keeps_the_twin(self, tmp_path):
        # a box enclosed by its identical twin is enclosed by nothing: every edge is a pair
        box = _box(0, 0, 3000, 3000)
        layout = davinci.Layout(_write(str(tmp_path / "twin_box.gds"), {A: [box], B: [box]}))
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        assert len(a.enclosed(b, 0.1, davinci.projection)) == 4
