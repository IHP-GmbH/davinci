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
"""S10 gate for all five ``interacting`` variant rows.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_interacting.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

from _group1_batch import CommandCheck
import _edgeselect_batch as eb


# S8 VAR 1: 68.16 s and 7.203 GiB over 2,594,890 + 18,393,431 rows.
CHECK = CommandCheck("interacting", (1, 2, 3, 4, 5),
                     "MATRIX VAR 1: dv=68.16s,7.203G",
                     20_988_321, 68.16, 7.203)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_fixture_scale_performance(replays):
    """Apply the scaled S8 wall and RSS bounds."""
    CHECK.assert_performance(replays)

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/interacting/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = eb.EdgeSelectCheck('interacting', ('layer_5_0', 'layer_6_0', 'layer_7_0', 'layer_8_0', 'layer_9_0', 'layer_105_0'), 1298.5, 3.0)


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
        b = layout.read_layer(eb.OTHER, eb.DATATYPE)
        got = EDGE_CHECK.assert_cost(lambda: se.interacting(b),
                                     'interacting' + " at scale")
        assert got.lay_type == "edge_ref"
