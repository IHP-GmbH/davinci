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
"""``intersections`` on the C++ route, against recorded answers.

EVERY EXPECTED SET BELOW IS KLAYOUT 0.30.9'S ``Edges.intersections`` on
the same edges (default merged semantics), recorded as literals so the
test does not depend on KLayout being installed. The route must give
exactly that directed edge set.

The cases separate the one rule release 1.2.0's Python body got wrong: a crossing
point that lies ON the coincident (AND) part, its ends included, is not
written as a dot. An edge set asked against itself is its own AND part,
so a closed outline answers its edges and no corner dot; across two
layers, where the AND part is empty, a corner touch, a T-joint and a
crossing each give one dot.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci.arrays.edge import EdgeArray
from davinci.layer import Layer

SQUARE = [(0, 0, 1000, 0), (1000, 0, 1000, 1000),
          (1000, 1000, 0, 1000), (0, 1000, 0, 0)]
L_SHAPE = [(0, 0, 1000, 0), (1000, 0, 1000, 400), (1000, 400, 400, 400),
           (400, 400, 400, 1000), (400, 1000, 0, 1000), (0, 1000, 0, 0)]

#: name -> (receiver edges, argument edges or None for the receiver
#: itself, KLayout 0.30.9's answer)
CASES = {
    "outline_square_same": (SQUARE, None, set(SQUARE)),
    "outline_L_same": (L_SHAPE, None, set(L_SHAPE)),
    "corner_two_layers": (
        [(0, 0, 1000, 0)], [(1000, 0, 1000, 1000)], {(1000, 0, 1000, 0)}),
    "corner_one_layer_same": (
        [(0, 0, 1000, 0), (1000, 0, 1000, 1000)], None,
        {(0, 0, 1000, 0), (1000, 0, 1000, 1000)}),
    "cross_two_layers": (
        [(0, 500, 1000, 500)], [(500, 0, 500, 1000)], {(500, 500, 500, 500)}),
    "cross_one_layer_same": (
        [(0, 500, 1000, 500), (500, 0, 500, 1000)], None,
        {(0, 500, 1000, 500), (500, 0, 500, 1000)}),
    "t_joint_two_layers": (
        [(0, 0, 1000, 0)], [(500, 0, 500, 1000)], {(500, 0, 500, 0)}),
    "t_joint_one_layer_same": (
        [(0, 0, 1000, 0), (500, 0, 500, 1000)], None,
        {(0, 0, 1000, 0), (500, 0, 500, 1000)}),
    "endpoint_on_interior_slanted": (
        [(0, 0, 1000, 1000)], [(500, 500, 1000, 0)], {(500, 500, 500, 500)}),
    "endpoint_touch_two_layers": (
        [(0, 0, 1000, 0)], [(1000, 0, 2000, 1000)], {(1000, 0, 1000, 0)}),
    "collinear_overlap": (
        [(0, 0, 1000, 0)], [(500, 0, 1500, 0)], {(500, 0, 1000, 0)}),
    "collinear_touch": (
        [(0, 0, 1000, 0)], [(1000, 0, 2000, 0)], set()),
    "near_parallel_cross": (
        [(0, 0, 100000, 0)], [(0, -1, 100000, 1)], {(50000, 0, 50000, 0)}),
    "near_parallel_shared_end": (
        [(0, 0, 100000, 0)], [(0, 0, 100000, 1)], {(0, 0, 0, 0)}),
    "cross_on_and_part": (
        [(0, 0, 1000, 0)], [(0, 0, 1000, 0), (500, -500, 500, 500)],
        {(0, 0, 1000, 0)}),
    "cross_on_and_part_receiver": (
        [(0, 0, 1000, 0), (500, -500, 500, 500)], [(0, 0, 1000, 0)],
        {(0, 0, 1000, 0)}),
    "cross_at_and_end": (
        [(0, 0, 1000, 0)], [(500, 0, 1500, 0), (1000, -500, 1000, 500)],
        {(500, 0, 1000, 0)}),
    "cross_beside_and_part": (
        [(0, 0, 1000, 0)], [(0, 0, 300, 0), (600, -500, 600, 500)],
        {(0, 0, 300, 0), (600, 0, 600, 0)}),
    "double_cross_one_point": (
        [(0, 0, 1000, 0)], [(500, -500, 500, 500), (0, -500, 1000, 500)],
        {(500, 0, 500, 0)}),
    "disjoint": (
        [(0, 0, 1000, 0)], [(0, 100, 1000, 100)], set()),
}


@pytest.fixture
def host_path(tmp_path):
    """A flat one-cell layout, the source of the edge layers.

    Returns
    -------
    str
        A GDS holding one box on layer 1/0, far from the cases.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(-5000, -5000, -4000, -4000))
    path = str(tmp_path / "host.gds")
    layout.write(path)
    return path


def _answer(path, a_segs, b_segs):
    """``a.intersections(b)`` on the current route, from a fresh read.

    Parameters
    ----------
    path : str
        The host layout.
    a_segs, b_segs : list of tuple or None
        The receiver's and the argument's edges; ``None`` asks the
        receiver against itself.

    Returns
    -------
    set of tuple
        The answer's directed rows.
    """
    host = davinci.Layout(path).read_layer(1, 0)
    a = _edge_layer(host, a_segs)
    b = a if b_segs is None else _edge_layer(host, b_segs)
    return _rows(a.intersections(b))


def _edge_layer(host, segs):
    """Build a generated edge layer from ``(x1, y1, x2, y2)`` dbu rows.

    Parameters
    ----------
    host : Layer
        The flat source layer.
    segs : list of tuple
        The edges.

    Returns
    -------
    Layer
        A registered owning edge layer.
    """
    cols = np.asarray(segs, dtype=np.int64).reshape(-1, 4).astype(host.x.dtype)
    return Layer.from_edge_array(host, EdgeArray(
        np.zeros(len(segs), dtype=np.int64),
        cols[:, 0], cols[:, 1], cols[:, 2], cols[:, 3]))


def _rows(layer):
    """An edge layer as a set of directed ``(x1, y1, x2, y2)`` tuples.

    Parameters
    ----------
    layer : Layer
        An edge layer.

    Returns
    -------
    set of tuple
        Its rows.
    """
    a = layer.edge_array
    cols = [np.asarray(c).tolist() for c in (a.x1, a.y1, a.x2, a.y2)]
    return set(zip(*cols))


@pytest.mark.parametrize("route", ["cpp"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_intersections_match_the_recorded_klayout_answer(host_path, route, name):
    """The route answers exactly KLayout 0.30.9's directed edge set."""
    a_segs, b_segs, want = CASES[name]
    assert _answer(host_path, a_segs, b_segs) == want
