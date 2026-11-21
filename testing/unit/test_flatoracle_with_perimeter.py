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
"""S10 gate for both ``with_perimeter`` variant rows.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_with_perimeter.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import SelectOracle


# Conservative row-filter source, S8 VAR 6: 7.11 s and 3.6505 GiB.
CHECK = SelectOracle("with_perimeter", (25, 26))


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_all_variant_rows_are_measured():
    """Require both owned MATRIX rows in the oracle."""
    CHECK.assert_matrix()


@pytest.mark.parametrize("pair", CHECK.answers, ids=CHECK.ids())
def test_stored_klayout_answer(pair, replays):
    """Reproduce one immutable KLayout answer."""
    CHECK.assert_answer(pair, replays)
