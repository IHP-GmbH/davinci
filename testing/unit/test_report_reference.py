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
"""A REFERENCE ONTO A GENERATED POLYGON LAYER, REPORTED ONCE.

The IHP deck derives `cont_sq = (cont - edgeseal).squares()` -- a
reference onto a boolean result -- and every Cont rule selects from it
again before writing: `cont_sq.without_bbox_width(0.16)` is Cnt.a, and
Sdiod.d is `(contbar & schottky_nbl1).without_bbox_min(0.30)`. Reporting
such a layer raised `ValueError: rows must lie inside the layer`, because
`add_output` folded the reference's `index_ref` into `rows` and THEN took
the generated-array path, which resolves the reference's rows itself --
the index was applied twice.

The three shapes are an octagon, a 64-gon and a square, so that the
square is the LAST row and its owner position lies past the length of
any reference that picks it alone.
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
        Rotation in radians.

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

    def test_a_selection_of_a_selection_reports(self, shapes, tmp_path):
        """The deck's own chain: a reference selected from a reference,
        both onto the generated layer -- `cont_sq.without_bbox_width`.
        """
        generated = shapes | shapes
        picked = generated.squares().with_bbox_width(20.0)
        assert picked.size == 1
        rep = self._report(shapes, tmp_path)
        assert rep.add_output(picked, category="ref_of_ref") == 1

    def test_a_caller_row_still_composes(self, shapes, tmp_path):
        generated = shapes | shapes
        rep = self._report(shapes, tmp_path)
        assert rep.add_output(generated, category="all") == 3
