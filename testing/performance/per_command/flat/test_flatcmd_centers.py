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
"""S10 gate for ``centers``.

THE COST HALF. The correctness replay lives in
``testing/unit/test_flatoracle_centers.py`` and runs on every change;
what is left here is the wall and RSS bound alone.

HISTORICAL CALIBRATION OF THE REMOVED TORCH ROUTE.
THE CALIBRATION WAS SINGLE-THREADED, ON PURPOSE. Taken on a machine
carrying five live agents at a load average near 300 on 24 cores. With
torch fanning every tensor op out to 22 threads that never get
scheduled together, reading the P5 subject alone took 53 s against
0.45 s on one thread; a multi-threaded figure would have measured the
other agents. The number below is the one-thread one on THIS holder's
own subject, and the holder's 3x margin absorbs the difference.
"""

import pytest

import _edgeselect_batch as eb


# P5 2026-09-04, one thread, on eb.write_case's own 160 000 edges:
# 1.4376 s, 0.0 GiB.
CHECK = eb.EdgeSelectCheck("centers", ('layer_40_0', 'layer_41_0', 'layer_42_0', 'layer_43_0', 'layer_44_0', 'layer_45_0', 'layer_46_0'), 8985.3, 0.5)


@pytest.fixture(scope="module")
def edge_subject(tmp_path_factory):
    """The at-scale edge subject, written once for this module."""
    root = tmp_path_factory.mktemp("g14edge")
    return eb.write_case(str(root / "edges.gds"))


class TestTheEdgeReceiver:
    """What this command costs at scale."""

    def test_it_stays_inside_its_budget(self, edge_subject):
        import davinci

        layout = davinci.Layout(edge_subject)
        se = layout.read_layer(eb.LAYER, eb.DATATYPE).to_edges()
        reg = layout.read_layer(eb.OTHER, eb.DATATYPE)
        del reg
        got = CHECK.assert_cost(lambda: se.centers(0, 0.95),
                                "centers at scale")
        assert got.lay_type == "edge"
