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
"""``bbox`` -- the flat command matrix: the committed answer.

VARs 2 AND 3 of group 3, which are one command on two receivers. Both
halves run here because both are the same fixture and the same answer:
a layer's box and the box of the edges derived from it are four
identical integers, and asserting that at two million rows is the point.

THE EDGE LAYER IS BUILT OUTSIDE THE TIMER. ``to_edges`` is group 2's
command and costs an order of magnitude more than this reduction does;
timing them together would measure the builder and call it ``bbox``.

THE MEMORY BOUND IS NEAR ZERO ON PURPOSE. This reduction is two
``aminmax`` passes over columns that already exist -- it allocates four
scalars. A budget with room in it would not notice an implementation
that gathered the vertices first, which is exactly the mistake worth
catching.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_bbox.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import ScalarOracle
import _scalarcases as sc

# 0.104 ns per vertex on the P5 calibration subject, and this subject
# has four vertices per row.
CHECK = ScalarOracle("bbox", (2, 3))


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """A directory the committed layouts are rebuilt into.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    str
        The directory.
    """
    return str(tmp_path_factory.mktemp("bbox_cases"))


class TestTheStoredOracle:
    """Five sealed KLayout 0.30.9 records, on both receivers."""

    def test_the_fixture_names_its_oracle(self):
        CHECK.assert_matrix()
        assert "edge_receivers" in CHECK.oracle

    @pytest.mark.parametrize("record", CHECK.records(), ids=CHECK.ids())
    def test_the_polygon_box_is_what_klayout_returned(self, record, cases):
        layer = CHECK.source(record, cases)
        assert layer.bbox.record() == record["answers"]["polygon"]

    @pytest.mark.parametrize("record", CHECK.records(), ids=CHECK.ids())
    def test_the_edge_box_is_what_klayout_returned(self, record, cases):
        layer = CHECK.source(record, cases)
        assert layer.to_edges().bbox.record() == record["answers"]["edges"]

    def test_every_receiver_shape_matches(self, cases):
        for fact, layer in CHECK.receivers(cases):       # loop-ok: fixed
            want = fact["answers"]["bbox@full_polygon_select"]
            assert layer.bbox.record() == want, fact["name"]

    def test_the_implicit_edge_reference_matches(self, cases):
        edges = CHECK.oracle["edge_receivers"]
        owner = CHECK.source(sc.case_record(CHECK.oracle), cases)
        ref = owner.select_edges(edges["implicit_owner_rows"])
        assert ref.bbox.record() == edges["implicit_bbox"]
