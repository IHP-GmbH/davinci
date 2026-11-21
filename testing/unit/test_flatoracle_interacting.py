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

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_interacting.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import SelectOracle
from _flatoracle import EdgeOracle


# S8 VAR 1: 68.16 s and 7.203 GiB over 2,594,890 + 18,393,431 rows.
CHECK = SelectOracle("interacting", (1, 2, 3, 4, 5))


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_all_variant_rows_are_measured():
    """Require all five owned MATRIX rows in the oracle."""
    CHECK.assert_matrix()


@pytest.mark.parametrize("pair", CHECK.answers, ids=CHECK.ids())
def test_stored_klayout_answer(pair, replays):
    """Reproduce one immutable KLayout answer."""
    CHECK.assert_answer(pair, replays)

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/interacting/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = EdgeOracle(
    'interacting',
    ('layer_5_0', 'layer_6_0', 'layer_7_0', 'layer_8_0', 'layer_9_0', 'layer_105_0'))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_interacting.py::test_the_edge_receiver_matches_the_reference``
    -- the same records, receivers and comparison, so a second replay here
    asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
