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
"""``squares`` / ``non_squares`` on the C++ route, and selections that keep every row.

THE ROUTE'S SQUARE TEST IS THE BODY'S: four vertices, sides alternately
vertical and horizontal, width equal to height, read from the region's
ring stream -- so a collinear fifth vertex is not a square and a
degenerate four-point box is. ``test_cmd_squares.py`` holds the route to
the reference on its fourteen shapes; this file pins the ring-stream
predicate itself, the answer on a merged scene, and the
memory shape: a selection that keeps every row answers the receiver's own
region instead of a copy of every polygon (a contact layer of 2.8 M
squares held a second copy for the answer's life).
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci._cppfilters import square_rows
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _rings(*polygons):
    """A ring stream of the given vertex lists.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)`` int64, as ``Region.rings`` answers.
    """
    x = np.array([p[0] for poly in polygons for p in poly], dtype=np.int64)
    y = np.array([p[1] for poly in polygons for p in poly], dtype=np.int64)
    sizes = np.array([len(poly) for poly in polygons], dtype=np.int64)
    return x, y, sizes


class TestTheRingPredicate:
    """``square_rows`` decides per ring, as ``row_is_square`` does per row."""

    def test_a_square_starting_on_either_kind_of_side(self):
        vertical_first = [(0, 0), (0, 10), (10, 10), (10, 0)]
        horizontal_first = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert square_rows(*_rings(vertical_first, horizontal_first)).tolist() == [True, True]

    def test_a_rectangle_is_not(self):
        assert square_rows(*_rings([(0, 0), (0, 10), (20, 10), (20, 0)])).tolist() == [False]

    def test_a_collinear_fifth_vertex_is_not(self):
        five = [(0, 0), (0, 5), (0, 10), (10, 10), (10, 0)]
        assert square_rows(*_rings(five)).tolist() == [False]

    def test_a_degenerate_box_is(self):
        # 0 == 0: the body and the reference compare the two extents only
        assert square_rows(*_rings([(5, 5), (5, 5), (5, 5), (5, 5)])).tolist() == [True]

    def test_a_square_diamond_is_not(self):
        diamond = [(0, 5), (5, 10), (10, 5), (5, 0)]
        assert square_rows(*_rings(diamond)).tolist() == [False]

    def test_rings_after_other_rings_are_read_at_their_offsets(self):
        ell = [(0, 0), (0, 20), (10, 20), (10, 10), (20, 10), (20, 0)]
        square = [(100, 100), (100, 130), (130, 130), (130, 100)]
        assert square_rows(*_rings(ell, square, ell)).tolist() == [False, True, False]

    def test_an_empty_stream(self):
        assert square_rows(*_rings()).tolist() == []


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _layout(tmp_path, name, body):
    """One top cell holding ``body``.

    Returns
    -------
    davinci.Layout
        The layout.
    """
    path = _layoutgen.write(str(tmp_path / f"{name}.gds"),
                            g.library(g.structure("TOP", body)))
    return davinci.Layout(path)


def _mixed(tmp_path, name):
    """Squares, rectangles, an L and two abutting squares that merge into a rectangle.

    Returns
    -------
    Layer
        ``read & read`` -- a merged answer, hollow on the C++ route.
    """
    body = (_box(1, 0, 0, 1000, 1000) + _box(1, 3000, 0, 5000, 1000)
            + _box(1, 7000, 0, 7500, 500)
            + g.boundary(1, 0, [(10000, 0), (10000, 2000), (11000, 2000),
                                (11000, 1000), (12000, 1000), (12000, 0)])
            + _box(1, 20000, 0, 21000, 1000) + _box(1, 21000, 0, 22000, 1000))
    read = _layout(tmp_path, name, body).read_layer(1, 0)
    return read & read


class TestBothRoutesAgree:
    """The route's answer on a merged scene."""

    def test_the_counts(self, tmp_path):
        layer = _mixed(tmp_path, "counts")
        # 0..1000 square, 7000..7500 square; the abutting pair merges into a rectangle
        assert int(layer.squares().size) == 2
        assert int(layer.non_squares().size) == 3

    def test_the_route_answers(self, tmp_path):
        layer = _mixed(tmp_path, "routed")
        before = cpproute.route_counts()["cpp"].get("squares", 0)
        layer.squares()
        assert cpproute.route_counts()["cpp"].get("squares", 0) == before + 1


def _all_squares(tmp_path, name):
    """Forty disjoint squares, merged, on the C++ route.

    Returns
    -------
    Layer
        ``read & read``.
    """
    body = b"".join(_box(1, 2000 * i, 0, 2000 * i + 1000, 1000) for i in range(40))
    read = _layout(tmp_path, name, body).read_layer(1, 0)
    return read & read


class TestEveryRowKeptIsNotCopied:
    """A selection of every row answers the receiver's own region."""

    def test_squares_of_squares(self, tmp_path):
        layer = _all_squares(tmp_path, "sq")
        region = layer._cpp_region()
        got = layer.squares()
        assert int(got.size) == 40
        assert object.__getattribute__(got, "_handle") is region

    def test_select_of_every_row(self, tmp_path):
        layer = _all_squares(tmp_path, "sel")
        region = layer._cpp_rows_handle()
        got = layer.select(np.arange(40, dtype=np.int64))
        assert int(got.size) == 40
        assert object.__getattribute__(got, "_handle") is region

    def test_a_partial_selection_still_copies_only_its_rows(self, tmp_path):
        layer = _all_squares(tmp_path, "part")
        got = layer.select(np.arange(0, 40, 2, dtype=np.int64))
        assert int(got.size) == 20
        assert object.__getattribute__(got, "_handle") is not layer._cpp_rows_handle()

    def test_non_squares_of_squares_is_empty(self, tmp_path):
        layer = _all_squares(tmp_path, "none")
        assert int(layer.non_squares().size) == 0
