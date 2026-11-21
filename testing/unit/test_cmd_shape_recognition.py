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
"""THE OCTAGON RECOGNISER, which is two commands the decks reach for.

The decks recognise an allowed passivation opening by
shape, and `get_octagon` is the whole of that check:

    maybe = polys.with_bbox_aspect_ratio(1).select { |p| p.num_points == 8 }
    maybe = maybe.interacting(maybe.edges.with_angle(0, absolute), 2, 2)
    maybe = maybe.interacting(maybe.edges.with_angle(90, absolute), 2, 2)
    maybe.interacting(maybe.edges.with_angle(44.5, 45.5, absolute), 4, 4)

Two things in it had no engine behind them. `interacting` refused an
EDGE argument, and the `absolute` marker reached the exact angle form
but not the WINDOW -- so the four diagonals of an octagon measured two,
because half of them run at -45.

EVERY NUMBER BELOW IS KLAYOUT 0.30.9'S, taken by running the four lines
above as a DRC script over the same three shapes (a regular octagon, a
64-gon and a square, all with a square bounding box).
"""

import math

import davinci
import pytest

import _gdsgen


DBU = 1000                      # one nm, the decks' own


def _regular(sides, radius, cx, cy, phase=0.0):
    """One regular polygon's vertices, in dbu.

    Parameters
    ----------
    sides : int
        Vertex count.
    radius : float
        Circumradius in microns.
    cx, cy : float
        Centre, in microns.
    phase : float, optional
        Rotation in radians. ``pi/sides`` puts a flat, not a vertex, on
        the x-axis -- which is what makes the octagon's edges land on
        0, 45, 90 and 135 degrees.

    Returns
    -------
    list of tuple
        ``(x, y)`` pairs at ``DBU`` resolution.
    """
    return [(round(DBU * (cx + radius * math.cos(phase + 2 * math.pi * i
                                                 / sides))),
             round(DBU * (cy + radius * math.sin(phase + 2 * math.pi * i
                                                 / sides))))
            for i in range(sides)]


@pytest.fixture
def shapes(tmp_path):
    """One layer holding an octagon, a 64-gon and a square.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    davinci.layer.Layer
        Layer 1/0 of the written layout: three rows, in that order.
    """
    rings = [_regular(8, 10.0, 0.0, 0.0, math.pi / 8),
             _regular(64, 10.0, 40.0, 0.0),
             [(80000, -10000), (100000, -10000),
              (100000, 10000), (80000, 10000)]]
    body = b"".join(_gdsgen.boundary(1, 0, r) for r in rings)
    path = tmp_path / "shapes.gds"
    path.write_bytes(_gdsgen.library(_gdsgen.structure("SHAPES", body)))
    return davinci.Layout(str(path)).read_layer(1, 0)


def _by_vertices(layer, count):
    """The rows whose ring carries exactly ``count`` vertices.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.
    count : int
        The wanted vertex count.

    Returns
    -------
    davinci.layer.Layer
        A reference over the rows that match.
    """
    sizes = [int(n) for n in layer.sizes]
    return layer.select([i for i, n in enumerate(sizes) if n == count])


class TestTheAbsoluteWindow:
    """`with_angle(lo, hi, absolute)`, which is the reference's third
    arity and the one the octagon's diagonals need."""

    def test_the_marker_reaches_the_window(self, shapes):
        """KLayout: 2 edges without the marker, 4 with it.

        The octagon's diagonals run at 45, 135, -45 and -135 degrees.
        An edge is measured without its direction, so those are +45,
        +45, -45, -45 -- and only the magnitude test takes all four.
        """
        edges = shapes.to_edges()
        assert edges.with_angle(44.5, 45.5).size == 2
        assert edges.with_angle(44.5, 45.5, True).size == 4

    def test_the_two_argument_arities_are_unchanged(self, shapes):
        """A bool second argument is still the marker, not a bound."""
        edges = shapes.to_edges()
        assert edges.with_angle(0, True).size == 4     # KLayout: 4
        assert edges.with_angle(0).size == 4

    def test_a_fourth_argument_is_refused(self, shapes):
        with pytest.raises(TypeError, match="one angle, two"):
            shapes.to_edges().with_angle(0, 45, True, True)

    def test_the_third_argument_must_be_the_marker(self, shapes):
        with pytest.raises(TypeError, match="third argument"):
            shapes.to_edges().with_angle(0, 45, 90)


class TestAnEdgeArgument:
    """`interacting` takes an edge collection, on a polygon receiver."""

    def test_the_counted_form_counts_edges(self, shapes):
        """KLayout: the octagon has exactly 2 horizontal edges."""
        octagon = _by_vertices(shapes, 8)
        assert octagon.size == 1
        horizontal = octagon.to_edges().with_angle(0, True)
        assert horizontal.size == 2
        assert octagon.interacting(horizontal, 2, 2).size == 1
        assert octagon.interacting(horizontal, 3, 3).size == 0

    def test_the_whole_recogniser_matches_the_reference(self, shapes):
        """The four deck lines, end to end. KLayout: one octagon."""
        maybe = _by_vertices(shapes.bbox_aspect_ratio(1, 1), 8)
        maybe = maybe.interacting(maybe.to_edges().with_angle(0, True), 2, 2)
        maybe = maybe.interacting(maybe.to_edges().with_angle(90, True), 2, 2)
        diagonals = maybe.to_edges().with_angle(44.5, 45.5, True)
        assert diagonals.size == 4
        assert maybe.interacting(diagonals, 4, 4).size == 1

    def test_the_un_counted_form_takes_edges_too(self, shapes):
        edges = shapes.to_edges().with_angle(0, True)
        assert shapes.interacting(edges).size == 2     # octagon and square
        assert shapes.not_interacting(edges).size == 1  # the 64-gon

    def test_the_area_family_still_refuses_an_edge(self, shapes):
        """An edge encloses no area, so `overlapping` has nothing to
        ask -- which is the reference's own signature."""
        edges = shapes.to_edges()
        with pytest.raises(TypeError, match="not 'polygon'"):
            shapes.overlapping(edges)
        with pytest.raises(TypeError, match="not 'polygon'"):
            shapes.outside(edges)


class TestOutputThroughAReference:
    """A reference onto a GENERATED polygon layer reports its own rows.

    IHP `Sdiod.d` is `(contbar & schottky_nbl1).without_bbox_min(v)` --
    a reference onto a boolean result -- and reporting it raised
    `ValueError: rows must lie inside the layer`. `add_output` folded
    the reference's `index_ref` into `rows` and THEN took the generated
    path, which resolves the reference's rows itself, so the index was
    applied twice: one row selected out of ten, at owner position 368,
    checked against an array of length one.

    The raise is the visible half. The other half is silent: where every
    folded index happens to fall inside the shorter array, the wrong
    polygons are reported and nothing says so.
    """

    def _report(self, shapes, tmp_path):
        import davinci.report as report_module
        return report_module.report(str(tmp_path / "r.lyrdb"),
                                    shapes.layout, "shape_recognition")

    def test_a_reference_onto_a_boolean_result_reports(self, shapes,
                                                       tmp_path):
        """The selection is one row out of a three-row generated layer,
        and its owner position is 2 -- past the reference's own length.
        """
        generated = shapes | shapes           # generated, owns its rows
        picked = generated.squares()          # the square, owner row 2
        assert picked.size == 1
        assert int(picked.index_ref[0]) == 2
        rep = self._report(shapes, tmp_path)
        assert rep.add_output(picked, category="ref") == 1

    def test_the_reported_shape_is_the_selected_one(self, shapes,
                                                    tmp_path):
        out = str(tmp_path / "s.lyrdb")
        import davinci.report as report_module
        generated = shapes | shapes
        picked = generated.squares()
        rep = report_module.report(out, shapes.layout, "shape_recognition")
        rep.add_output(picked, category="ref")
        rep.save()
        text = open(out, encoding="utf-8").read()
        assert text.count("<item>") == 1
        # the square spans x 80..100 um; neither round shape does
        assert "100" in text

    def test_a_caller_row_still_composes(self, shapes, tmp_path):
        generated = shapes | shapes
        rep = self._report(shapes, tmp_path)
        assert rep.add_output(generated, category="all") == 3
