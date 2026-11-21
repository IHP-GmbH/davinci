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
"""``without_angle`` -- the flat command matrix: the cost. 406 deck sites.

WHAT THIS FILE IS. One of the per-command files this suite discovers by
glob, a calibrated wall/RSS bound for one command.

THIS IS THE CAMPAIGN'S LARGEST COMMAND BY USE, and 401 of its 406 deck
sites are one chain --
``.edges.without_angle(0).without_angle(45).without_angle(90)`` -- so
the cost that matters is a filter over every edge of a layer, three
times over. The bound is on one pass; the chain is three of them and a
merge each.

IT IS NOT THE COMPLEMENT OF ``with_angle`` OVER ALL ROWS. A zero-length
edge is in neither, measured on the reference, so the two partition only
the live rows.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_without_angle.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _edgeselect_batch as eb


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/without_angle/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = eb.EdgeSelectCheck('without_angle', ('layer_29_0', 'layer_30_0', 'layer_129_0', 'layer_130_0'), 167.3, 0.5)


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
        got = EDGE_CHECK.assert_cost(lambda: se.without_angle(45),
                                     'without_angle' + " at scale")
        assert got.lay_type == "edge_ref"
