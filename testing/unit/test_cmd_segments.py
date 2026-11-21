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
"""``start_segments`` / ``end_segments`` -- the anchored edge parts.

EVERY ANSWER IS THE REFERENCE'S, from ``Edges.start_segments`` and
``Edges.end_segments`` in process, compared as exact directed edge
sets: the fixed endpoint is shared with the source edge, the moving one
is ``p +- d * l/|d|`` rounded as a coordinate, and the part length is
the LARGER of the fixed length and the fractional reading -- the same
maximum ``centers`` takes, from the same selector. The sloped edge is
the rounding's witness: a 3-4-5 edge's endpoints land where the
reference's double construction lands them, reproduced here without a
float.
"""

import klayout.db as kdb
import pytest

import davinci


def _edges_layer(tmp_path, name, segs):
    """The same edges as a davinci layer and a KLayout collection.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    segs : list of tuple
        ``(x1, y1, x2, y2)`` per edge, dbu.

    Returns
    -------
    tuple
        ``(davinci edge layer, klayout.db.Edges)``.
    """
    import numpy as np

    from davinci.arrays.edge import EdgeArray
    from davinci.layer import Layer

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 10, 10))
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    host = davinci.Layout(path).read_layer(1, 0)
    arr = np.array(segs, dtype=np.int32).reshape(-1, 4)
    layer = Layer.from_edge_array(host, EdgeArray(
        np.zeros(len(segs), dtype=np.int64),
        arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]))
    kl = kdb.Edges()
    for x1, y1, x2, y2 in segs:                      # loop-ok: fixtures
        kl.insert(kdb.Edge(x1, y1, x2, y2))
    return layer, kl


def _rows(layer):
    """A davinci edge layer as a set of DIRECTED 4-tuples."""
    a = layer.edge_array
    return {(int(a.x1[i]), int(a.y1[i]), int(a.x2[i]), int(a.y2[i]))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_rows(edges):
    """A KLayout ``Edges`` as the same set."""
    return {(e.x1, e.y1, e.x2, e.y2)
            for e in edges.each()}                   # loop-ok: rows


SEGS = [(0, 0, 1000, 0),          # horizontal
        (2000, 0, 2000, 700),     # vertical
        (3000, 0, 3300, 400),     # the 3-4-5 slope
        (5000, 5000, 5000, 5000)]  # degenerate


class TestAgainstKLayout:
    """Both commands, every argument shape, exact directed edges."""

    @pytest.mark.parametrize("length,fraction", [(100, 0.0), (0, 0.5),
                                                 (100, 0.5), (0, 1.0),
                                                 (0, 0.0), (250, 0.1)],
                             ids=lambda v: str(v))
    def test_start_segments(self, tmp_path, length, fraction):
        layer, kl = _edges_layer(tmp_path, "st", SEGS)
        got = layer.start_segments(length / 1000, fraction)
        want = kl.start_segments(length, fraction)
        assert _rows(got) == _kl_rows(want)

    @pytest.mark.parametrize("length,fraction", [(100, 0.0), (0, 0.5),
                                                 (100, 0.5), (0, 1.0),
                                                 (250, 0.1)],
                             ids=lambda v: str(v))
    def test_end_segments(self, tmp_path, length, fraction):
        layer, kl = _edges_layer(tmp_path, "en", SEGS)
        got = layer.end_segments(length / 1000, fraction)
        want = kl.end_segments(length, fraction)
        assert _rows(got) == _kl_rows(want)

    def test_the_two_arguments_change_the_answer(self, tmp_path):
        """Length-wins and fraction-wins land different endpoints."""
        layer, _kl = _edges_layer(tmp_path, "arg", [(0, 0, 1000, 0)])
        by_len = layer.start_segments(0.3, 0.1)      # 300 > 100
        by_frac = layer.start_segments(0.1, 0.8)     # 800 > 100
        assert _rows(by_len) == {(0, 0, 300, 0)}
        assert _rows(by_frac) == {(0, 0, 800, 0)}

    def test_the_anchors_differ_between_the_two(self, tmp_path):
        """start shares p1, end shares p2 -- directions pinned."""
        layer, _kl = _edges_layer(tmp_path, "anch", [(0, 0, 1000, 0)])
        assert _rows(layer.start_segments(0.2)) == {(0, 0, 200, 0)}
        assert _rows(layer.end_segments(0.2)) == {(800, 0, 1000, 0)}


class TestDegenerates:
    """Point edges, zero arguments, and the overlong part."""

    def test_a_point_edge_answers_its_own_point(self, tmp_path):
        layer, kl = _edges_layer(tmp_path, "pt", [(7, 7, 7, 7)])
        for cmd in ("start_segments", "end_segments"):   # loop-ok: fixed
            got = getattr(layer, cmd)(0.5, 0.5)
            want = getattr(kl, cmd)(500, 0.5)
            assert _rows(got) == _kl_rows(want) == {(7, 7, 7, 7)}

    def test_zero_length_zero_fraction_is_the_anchor_point(self, tmp_path):
        layer, kl = _edges_layer(tmp_path, "zz", [(0, 0, 1000, 0)])
        got = layer.start_segments(0.0, 0.0)
        want = kl.start_segments(0, 0.0)
        assert _rows(got) == _kl_rows(want) == {(0, 0, 0, 0)}

    def test_a_part_longer_than_the_edge_overshoots_as_the_reference(
            self, tmp_path):
        """The reference does not clamp; neither does this."""
        layer, kl = _edges_layer(tmp_path, "ov", [(0, 0, 100, 0)])
        got = layer.end_segments(0.25)
        want = kl.end_segments(250, 0.0)
        assert _rows(got) == _kl_rows(want) == {(-150, 0, 100, 0)}

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _kl = _edges_layer(tmp_path, "em", SEGS)
        empty = layer.select([])
        assert empty.start_segments(0.1).size == 0


class TestRefusals:
    """Edges only."""

    def test_a_polygon_receiver_is_refused(self, tmp_path):
        layer, _kl = _edges_layer(tmp_path, "rp", SEGS)
        host = layer.layout.read_layer(2, 0)
        with pytest.raises(TypeError, match="edge layer"):
            host.start_segments(0.1)
        with pytest.raises(TypeError, match="edge layer"):
            host.end_segments(0.1)
