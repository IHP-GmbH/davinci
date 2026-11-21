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
"""S10 gate for ``inside_part``.

THE COST HALF. The correctness replay lives in
``testing/unit/test_flatoracle_inside_part.py`` and runs on every change;
what is left here is the wall and RSS bound alone.

HISTORICAL CALIBRATION OF THE REMOVED TORCH ROUTE.
THE CALIBRATION WAS SINGLE-THREADED, ON PURPOSE. Taken on a machine
carrying five live agents at a load average near 300 on 24 cores. With
torch fanning every tensor op out to 22 threads that never get
scheduled together, reading the P5 subject alone took 53 s against
0.45 s on one thread; a multi-threaded figure would have measured the
other agents. The number below is the one-thread one on THIS holder's
own subject, and the holder's 3x margin absorbs the difference.

THE CLIP IS THREE ORDERS OF MAGNITUDE DEARER THAN A ROW FILTER, and
the cost is INHERITED: `region_pieces` ends in `relate.sweep_midpoints`,
the sealed region sweep that `inside` and `outside` on an edge receiver
already pay. What this group added on top is the breakpoint set and one
`_intersect_point` pass. P5 forbids optimising here; the number is
recorded as the fact it is, and the optimization phase is where it
moves.
"""

import pytest

import _edgeselect_batch as eb


# P5 2026-09-04, one thread, on eb.write_case's own 160 000 edges:
# 53.663 s, 0.8862 GiB.
CHECK = eb.EdgeSelectCheck("inside_part", ('layer_30_0', 'layer_34_0'), 335393.8, 1.5)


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
        got = CHECK.assert_cost(lambda: se.inside_part(reg),
                                "inside_part at scale")
        assert got.lay_type == "edge"
