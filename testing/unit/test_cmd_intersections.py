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
"""``intersections`` -- the AND parts plus the crossing points.

EVERY ANSWER IS THE REFERENCE'S ``Edges.intersections`` in process,
compared as exact directed edge sets with the dots included as
degenerate rows: a true crossing dots, a T-joint dots, an endpoint
touch of NON-parallel edges dots, a collinear overlap lands in the AND
part and never dots, and a sloped crossing's dot is the ROUNDED
intersection point -- the reference's own construction, reproduced
without a float.
"""

import klayout.db as kdb
import pytest

import davinci


def _edges_layer(tmp_path, name, segs):
    """The same edges as a davinci layer and a KLayout collection."""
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
    """A davinci edge layer as a set of directed 4-tuples."""
    a = layer.edge_array
    return {(int(a.x1[i]), int(a.y1[i]), int(a.x2[i]), int(a.y2[i]))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_rows(edges):
    """A KLayout ``Edges`` as the same set."""
    return {(e.x1, e.y1, e.x2, e.y2)
            for e in edges.each()}                   # loop-ok: rows


def _both(tmp_path, name, a_segs, b_segs):
    """Two edge layers and their reference twins."""
    a, ka = _edges_layer(tmp_path, name + "_a", a_segs)
    b, kb = _edges_layer(tmp_path, name + "_b", b_segs)
    return a, b, ka, kb


class TestAgainstKLayout:
    """Crossings, joints, touches and overlaps, both engines."""

    def test_a_true_crossing_dots(self, tmp_path):
        a, b, ka, kb = _both(tmp_path, "x",
                             [(0, 500, 1000, 500)],
                             [(500, 0, 500, 1000)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _kl_rows(want) == {(500, 500, 500, 500)}
        assert _rows(got) == _kl_rows(want)

    def test_a_collinear_overlap_is_and_not_a_dot(self, tmp_path):
        a, b, ka, kb = _both(tmp_path, "co",
                             [(0, 0, 1000, 0)],
                             [(400, 0, 1500, 0)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _kl_rows(want) == {(400, 0, 1000, 0)}
        assert _rows(got) == _kl_rows(want)

    def test_a_t_joint_dots(self, tmp_path):
        a, b, ka, kb = _both(tmp_path, "t",
                             [(0, 500, 1000, 500)],
                             [(300, 500, 300, 1500)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _kl_rows(want) == {(300, 500, 300, 500)}
        assert _rows(got) == _kl_rows(want)

    def test_an_endpoint_touch_of_nonparallel_edges_dots(self, tmp_path):
        a, b, ka, kb = _both(tmp_path, "e",
                             [(0, 0, 500, 0)],
                             [(500, 0, 500, 800)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _kl_rows(want) == {(500, 0, 500, 0)}
        assert _rows(got) == _kl_rows(want)

    def test_a_collinear_endpoint_touch_never_dots(self, tmp_path):
        """Connected near-parallel pairs go to the cluster instead."""
        a, b, ka, kb = _both(tmp_path, "ct",
                             [(0, 0, 500, 0)],
                             [(500, 0, 1200, 0)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _kl_rows(want) == set()
        assert _rows(got) == set()

    def test_a_sloped_crossing_rounds_like_the_reference(self, tmp_path):
        """The 3-4-5 diagonal against a vertical: the dot is rounded."""
        a, b, ka, kb = _both(tmp_path, "s",
                             [(0, 0, 300, 400)],
                             [(150, 0, 150, 1000)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _rows(got) == _kl_rows(want)
        assert len(_kl_rows(want)) == 1      # the fixture can fire

    def test_mixed_content_all_at_once(self, tmp_path):
        a, b, ka, kb = _both(
            tmp_path, "mix",
            [(0, 500, 1000, 500), (2000, 0, 3000, 0),
             (4000, 0, 4300, 400)],
            [(500, 0, 500, 1000), (2400, 0, 3500, 0),
             (4150, 0, 4150, 1000)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _rows(got) == _kl_rows(want)
        assert len(_kl_rows(want)) == 3


class TestDegenerates:
    """Disjoint, empty, and duplicate crossings."""

    def test_disjoint_edges_answer_nothing(self, tmp_path):
        a, b, ka, kb = _both(tmp_path, "d",
                             [(0, 0, 100, 0)], [(0, 500, 100, 500)])
        assert _rows(a.intersections(b)) == \
            _kl_rows(ka.intersections(kb)) == set()

    def test_an_empty_side_answers_nothing(self, tmp_path):
        a, b, _ka, _kb = _both(tmp_path, "em",
                               [(0, 0, 100, 0)], [(0, 500, 100, 500)])
        assert a.intersections(b.select([])).size == 0

    def test_two_crossings_on_one_point_dot_once(self, tmp_path):
        """The reference collects dots as a SET -- deduplicated."""
        a, b, ka, kb = _both(tmp_path, "dup",
                             [(0, 500, 1000, 500), (0, 0, 1000, 1000)],
                             [(500, 0, 500, 1000)])
        got = a.intersections(b)
        want = ka.intersections(kb)
        assert _rows(got) == _kl_rows(want)
        assert len(_kl_rows(want)) == 1      # (500,500) once


class TestRefusals:
    """Edges on both sides."""

    def test_a_polygon_receiver_is_refused(self, tmp_path):
        a, _b, _ka, _kb = _both(tmp_path, "rp",
                                [(0, 0, 100, 0)], [(0, 0, 100, 0)])
        host = a.layout.read_layer(2, 0)
        with pytest.raises(TypeError, match="edge layer"):
            host.intersections(a)

    def test_a_polygon_argument_is_refused(self, tmp_path):
        a, _b, _ka, _kb = _both(tmp_path, "ra",
                                [(0, 0, 100, 0)], [(0, 0, 100, 0)])
        host = a.layout.read_layer(2, 0)
        with pytest.raises(TypeError, match="same type"):
            a.intersections(host)
