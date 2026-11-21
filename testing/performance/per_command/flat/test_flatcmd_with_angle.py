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
"""``with_angle`` -- the flat command matrix: the cost of an edge's angle.

WHAT THIS FILE IS. One of the per-command files this suite discovers by
glob, a calibrated wall/RSS bound for one command. ``with_angle`` is one of group 5's four
genuinely new commands -- the other ten it owns were group 1 methods
extended to an edge receiver, and their edge halves live beside their
polygon ones.

THE ANGLE IS NEVER FORMED. The engine compares CROSS and DOT products
between two integer directions, so nothing here depends on a float and
a 45-degree edge at coordinate magnitude is classified exactly.

THE RECEIVER IS MERGED FIRST, measured: two abutting edges are one
edge before the filter runs. The at-scale subject is built from
overlapping pairs, so that merge is real work rather than a pass-through
and the bound below covers it.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_with_angle.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _edgeselect_batch as eb


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/with_angle/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = eb.EdgeSelectCheck('with_angle', ('layer_23_0', 'layer_24_0', 'layer_25_0'), 143.1, 0.5)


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
        got = EDGE_CHECK.assert_cost(lambda: se.with_angle(0),
                                     'with_angle' + " at scale")
        assert got.lay_type == "edge_ref"
