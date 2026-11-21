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
"""``with_length`` -- the flat command matrix: the cost of an edge's length.

WHAT THIS FILE IS. One of the per-command files this suite discovers by
glob, a calibrated wall/RSS bound for one command.

SQUARES ARE COMPARED TO SQUARES, so no root is taken and the irrational
length of a sloped edge is never formed. The window is half-open and a
single bound is an EXACT match -- both measured against the reference at
the tie, on bars of 499, 500 and 501 dbu.

THE MERGE COMES FIRST and it is not a formality here: two ABUTTING
5-micron edges are ONE 10-micron edge before the filter, so
``with_length(5.0)`` selects neither. That case is what told the two
orders apart.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_with_length.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _edgeselect_batch as eb


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/with_length/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = eb.EdgeSelectCheck('with_length', ('layer_26_0', 'layer_28_0', 'layer_126_0'), 105.5, 0.5)


@pytest.fixture(scope="module")
def edge_subject(tmp_path_factory):
    """The at-scale edge subject, written once for this module.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The session's temporary directory factory.

    Returns
    -------
    str
        Path to the written GDS.
    """
    root = tmp_path_factory.mktemp("g5edge")
    return eb.write_case(str(root / "edges.gds"))


class TestTheEdgeReceiver:
    """What the edge receiver costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        import davinci

        layout = davinci.Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        got = EDGE_CHECK.assert_cost(lambda: se.with_length(0.1, None),
                                     'with_length' + " at scale")
        assert got.lay_type == "edge_ref"
