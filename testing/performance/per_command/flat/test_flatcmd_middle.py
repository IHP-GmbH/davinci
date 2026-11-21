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
"""S10 gate for ``middle``.

THE COST HALF. The correctness replay lives in
``testing/unit/test_flatoracle_middle.py`` and runs on every change;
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

import _builder_batch as bb
from davinci.layout import Layout

# P5 2026-09-04, one thread, on bb.write_case's own 120 000 rows:
# 0.1024 s.
CHECK = bb.BuilderCheck("middle", ("60/0", "59/0"),
                        per_row_ns=853.7, memory_budget_gb=0.5)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The perf subject on disk, removed when the module is done."""
    import os

    root = str(tmp_path_factory.mktemp("middle_flatcmd"))
    path = bb.write_case(os.path.join(root, "middle_perf.gds"))
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture(scope="module")
def big_pair(big):
    """The perf subject's polygon layer and its edges."""
    layout = Layout(big)
    return (layout.read_layer(bb.LAYER, bb.DATATYPE),
            layout.read_layer(bb.OTHER, bb.DATATYPE).to_edges())


class TestAtScale:
    """The cost, on a subject built to make the command work."""

    def test_polygon_middle_within_budget(self, big_pair):
        a, _e = big_pair
        got = CHECK.assert_cost(lambda: a.middle(), "middle() polygon")
        assert set(got.sizes.tolist()) == {4}

    def test_edge_middle_within_budget(self, big_pair):
        _a, edges = big_pair
        got = CHECK.assert_cost(lambda: edges.middle(), "middle() edges")
        assert int(got.size) == int(edges.size)
