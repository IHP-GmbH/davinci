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
"""``extent_refs`` -- bbox-relative points, lines and partial boxes.

EVERY ANSWER IS THE REFERENCE'S, from ``Region.extent_refs`` and
``Region.extent_refs_edges`` in process with the same six arguments the
DRC layer would pass: a point or line spec is enlarged by one dbu each
way for polygon output and not for edge output, a finite box is not
enlarged at all, the coordinates round half away from zero against
each row's own box (odd extents are the witness), and the LINE names
are DIRECTED clockwise -- ``bottom`` runs right to left -- which only
the edge output can show and is pinned there.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, boxes):
    """Write boxes to a GDS; return davinci's layer and the region."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
    for box in boxes:                                # loop-ok: fixtures
        top.shapes(lay).insert(box)
        region.insert(box)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


def _rows(layer):
    """A davinci polygon layer as a set of bbox tuples."""
    x, y, sizes, _ = layer.row_vertices()
    out, off = set(), 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        xs = [int(x[off + i]) for i in range(n)]
        ys = [int(y[off + i]) for i in range(n)]
        out.add((min(xs), min(ys), max(xs), max(ys)))
        off += n
    return out


def _kl_rows(region):
    """A KLayout region as the same set of bbox tuples."""
    return {(p.bbox().left, p.bbox().bottom, p.bbox().right,
             p.bbox().top) for p in region.each()}   # loop-ok: rows


def _edge_rows(layer):
    """A davinci edge layer as directed 4-tuples."""
    a = layer.edge_array
    return {(int(a.x1[i]), int(a.y1[i]), int(a.x2[i]), int(a.y2[i]))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_edge_rows(edges):
    """A KLayout ``Edges`` as the same set."""
    return {(e.x1, e.y1, e.x2, e.y2)
            for e in edges.each()}                   # loop-ok: rows


#: Two boxes, one with ODD extents so the rounding has a tie to break.
BOXES = [kdb.Box(0, 0, 1000, 500), kdb.Box(2000, 100, 2701, 434)]


class TestAgainstKLayout:
    """Points, boxes and lines, polygon and edge output."""

    @pytest.mark.parametrize("fx,fy", [(0.5, 0.5), (0.0, 0.0),
                                       (1.0, 1.0), (0.25, 0.75),
                                       (0.5, 0.0)],
                             ids=lambda v: str(v))
    def test_a_point_spec_both_outputs(self, tmp_path, fx, fy):
        layer, region = _written(tmp_path, "pt", BOXES)
        got = layer.extent_refs(fx, fy)
        want = region.extent_refs(fx, fy, fx, fy, 1, 1)
        assert _rows(got) == _kl_rows(want)
        got_e = layer.extent_refs(fx, fy, davinci.as_dots)
        want_e = region.extent_refs_edges(fx, fy, fx, fy)
        assert _edge_rows(got_e) == _kl_edge_rows(want_e)

    def test_a_partial_box_is_not_enlarged(self, tmp_path):
        layer, region = _written(tmp_path, "bx", BOXES)
        got = layer.extent_refs(0.25, 0.25, 0.75, 0.75)
        want = region.extent_refs(0.25, 0.25, 0.75, 0.75, 0, 0)
        assert _rows(got) == _kl_rows(want)
        assert len(_kl_rows(want)) == 2      # the fixture can fire

    @pytest.mark.parametrize("name,quad", [
        ("left", (0.0, 0.0, 0.0, 1.0)), ("bottom", (1.0, 0.0, 0.0, 0.0)),
        ("right", (1.0, 1.0, 1.0, 0.0)), ("top", (0.0, 1.0, 1.0, 1.0)),
        ("center", (0.5, 0.5, 0.5, 0.5)), ("bl", (0.0, 0.0, 0.0, 0.0)),
        ("tc", (0.5, 1.0, 0.5, 1.0))],
        ids=lambda v: v if isinstance(v, str) else "")
    def test_every_named_spec_is_its_numbers(self, tmp_path, name, quad):
        """The name and its four coordinates answer identically."""
        layer, region = _written(tmp_path, f"nm_{name}", BOXES)
        got = layer.extent_refs(name)
        zero_area = quad[0] == quad[2] or quad[1] == quad[3]
        grow = 1 if zero_area else 0
        want = region.extent_refs(*quad, grow, grow)
        assert _rows(got) == _kl_rows(want)
        by_num = layer.extent_refs(*quad)
        assert _rows(by_num) == _rows(got)

    def test_the_colon_spelling_is_accepted(self, tmp_path):
        layer, _region = _written(tmp_path, "col", BOXES)
        assert _rows(layer.extent_refs(":center")) == \
            _rows(layer.extent_refs("center"))

    def test_the_line_specs_are_directed_clockwise(self, tmp_path):
        """bottom runs right to left -- only edges can show it."""
        layer, region = _written(tmp_path, "dir", [kdb.Box(0, 0,
                                                           1000, 500)])
        got = layer.extent_refs("bottom", davinci.as_dots)
        want = region.extent_refs_edges(1.0, 0.0, 0.0, 0.0)
        assert _edge_rows(got) == _kl_edge_rows(want) \
            == {(1000, 0, 0, 0)}

    def test_middle_is_the_center_spec(self, tmp_path):
        layer, _region = _written(tmp_path, "mid", BOXES)
        assert _rows(layer.middle()) == _rows(layer.extent_refs("center"))

    def test_two_floats_are_a_point_four_are_a_box(self, tmp_path):
        """The arity changes the answer's shape."""
        layer, _region = _written(tmp_path, "ar", [kdb.Box(0, 0,
                                                           1000, 500)])
        point = layer.extent_refs(0.5, 0.5)
        box = layer.extent_refs(0.25, 0.25, 0.75, 0.75)
        assert _rows(point) == {(499, 249, 501, 251)}
        assert _rows(box) == {(250, 125, 750, 375)}

    def test_an_edge_receiver_uses_its_own_boxes(self, tmp_path):
        """extent_refs runs on edge layers too, per their bboxes."""
        layer, region = _written(tmp_path, "er", [kdb.Box(0, 0,
                                                          1000, 500)])
        got = layer.to_edges().extent_refs(0.5, 0.5)
        # each edge's own bbox centre, as 2x2 markers: one per edge
        assert got.size == 4


class TestRefusals:
    """The grammar's edges."""

    def test_an_unknown_name_is_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "un", BOXES)
        with pytest.raises(TypeError, match="unknown reference"):
            layer.extent_refs("north_by_northwest")

    def test_five_coordinates_are_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "fv", BOXES)
        with pytest.raises(TypeError, match="at most four"):
            layer.extent_refs(0.1, 0.2, 0.3, 0.4, 0.5)

    def test_two_output_modes_are_refused(self, tmp_path):
        layer, _region = _written(tmp_path, "om", BOXES)
        with pytest.raises(TypeError, match="one output mode"):
            layer.extent_refs("center", davinci.as_dots,
                              davinci.as_boxes)
