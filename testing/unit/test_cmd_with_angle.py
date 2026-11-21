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
"""``with_angle`` -- the edges at an angle, or inside an angle window.

THE ANGLE IS NEVER FORMED. Every test here is against KLayout 0.30.9's
stored answer, and the engine reaches it by comparing CROSS and DOT
products between two integer directions -- so a 45-degree edge at
coordinate magnitude is classified exactly, which requirement Q2
measured both float widths getting wrong.

A SINGLE BOUND IS AN EXACT MATCH and two are a HALF-OPEN window; the
reference was measured both ways and the two are not the same command
spelled twice."""

import davinci
import pytest

import _cmdedges as ce


ORACLE = ce.load('with_angle')


@pytest.fixture(params=ce.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its five receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedges.receivers`.
    """
    return ce.receivers(ORACLE, ce.opened(ORACLE, str(tmp_path),
                                          request.param))


@pytest.mark.parametrize("record", ce.answers(ORACLE),
                         ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    assert ce.edges_of(ce.call(record, case)) == record["edges"]


class TestTheSpellings:
    """The arities and words the reference accepts."""

    def test_a_single_bound_is_exact_not_a_window(self, case):
        fe = case["fe"]
        assert fe.with_angle(0).size == 9
        assert fe.with_angle(0, 0).size == 0

    def test_the_window_is_half_open(self, case):
        fe = case["fe"]
        assert fe.with_angle(45, 45).size == 0
        assert fe.with_angle(44, 45).size == 0
        assert fe.with_angle(45, 46).size == 1

    def test_the_range_is_minus_ninety_to_ninety(self, case):
        fe = case["fe"]
        assert fe.with_angle(-90).size == 0
        assert fe.with_angle(90).size == 9
        assert fe.with_angle(-90, 90).size == 12

    def test_absolute_takes_both_signs(self, case):
        fe = case["fe"]
        assert fe.with_angle(45).size == 1
        assert fe.with_angle(-45).size == 1
        assert fe.with_angle(45, davinci.absolute).size == 2
        assert fe.with_angle(45, True).size == 2

    def test_a_negative_bound_with_absolute_matches_nothing(self, case):
        assert case["fe"].with_angle(-45, davinci.absolute).size == 0

    def test_the_words(self, case):
        fe = case["fe"]
        assert fe.with_angle(davinci.ortho).size == 18
        assert fe.with_angle(davinci.diagonal).size == 20
        assert fe.with_angle(davinci.diagonal_only).size == 2
        assert fe.with_angle("ortho").size == 18


class TestTheRefusals:
    """A guard raises rather than answering something else."""

    def test_a_polygon_receiver_IS_THE_CORNER_FILTER(self, case):
        """It used to be refused. The polygon form of this command is a
        different command under the same name -- the reference's own
        corner filter, returning edge pairs -- and it exists now;
        ``test_cmd_with_angle_corner.py`` holds its contract. KLayout
        0.30.9 over this fixture's own polygon layer: 56 corners at 90
        degrees and none at 0, 87 or 270."""
        r = case["rp"]                       # the read as a command reads it
        assert r.with_angle(90.0, 90.0001).size == 56
        assert r.with_angle(0.0, 0.0001).size == 0
        assert r.with_angle(0.0, 87.0).size == 0
        assert r.with_angle(269.0, 271.0).size == 0
        assert r.with_angle(0.0, 87.0).lay_type == "edge_pair"

    def test_the_full_circle_is_the_reference_s(self, case):
        """AND THE MERGE'S COLLINEAR JOINTS ARE NOT CORNERS. Over the
        whole circle KLayout answers 56 from this fixture's 64 raw
        vertices; this engine's merge keeps six collinear joints the
        reference's compression drops, and this answered 62 until the
        corner filter learned that a vertex whose edges continue in a
        line is not a corner in either half. ``corners(0)``, which
        shipped long before this, drops the same six the same way."""
        r = case["rp"]                       # the read as a command reads it
        assert r.with_angle(0.0, 360.0).size == 56
        assert r.with_angle(179.9, 180.1).size == 0
        assert r.corners(0.0).size == 0

    def test_absolute_is_refused_on_a_polygon(self, case):
        """The reference refuses the word on a Region in as many words."""
        with pytest.raises(TypeError):
            case["r"].with_angle(90.0, davinci.absolute)

    def test_an_exact_match_with_no_rational_tangent_raises(self, case):
        with pytest.raises(NotImplementedError):
            case["fe"].with_angle(30)

    def test_an_angle_outside_the_range_raises(self, case):
        with pytest.raises(ValueError):
            case["fe"].with_angle(120)

    def test_an_unknown_word_raises(self, case):
        with pytest.raises(ValueError):
            case["fe"].with_angle("sideways")

    def test_a_word_with_a_second_bound_raises(self, case):
        with pytest.raises(TypeError):
            case["fe"].with_angle("ortho", 45)

    def test_no_argument_raises(self, case):
        with pytest.raises(TypeError):
            case["fe"].with_angle()

    def test_three_arguments_raise(self, case):
        with pytest.raises(TypeError):
            case["fe"].with_angle(0, 45, 90)


class TestTheDegenerateEdge:
    """A zero-length edge passes NOTHING, measured on the reference."""

    def test_it_is_kept_by_neither_half(self, tmp_path):
        """The command on the two edges: the horizontal one is kept by
        ``with_angle(0)``, the zero-length one by neither half."""
        from davinci.arrays import EdgeArray
        from davinci.layer import Layer
        import numpy as np
        import _gdsgen as g

        cols = [np.array([0, 0], dtype=np.int32),
                np.array([0, 0], dtype=np.int32),
                np.array([10, 0], dtype=np.int32),
                np.array([0, 0], dtype=np.int32)]
        array = EdgeArray(np.array([0, 1], dtype=np.int64), *cols)
        assert array.size == 2
        path = tmp_path / "host.gds"
        path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (0, 5), (5, 5), (5, 0)]))))
        edges = Layer.from_edge_array(davinci.Layout(str(path)).read_layer(1, 0), array)

        def rows(layer):
            got = layer.edge_array
            return sorted(zip(*(np.asarray(c).tolist() for c in (got.x1, got.y1, got.x2, got.y2))))

        assert rows(edges.with_angle(0)) == [(0, 0, 10, 0)]
        assert rows(edges.without_angle(0)) == []
