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
"""``is_empty`` -- the flat command matrix: the committed answer.

VAR 4 of group 3, and the one command here whose cost must NOT scale.
It answers from a row count, so two million rows and zero rows have to
cost the same thing -- the budget below is the absolute floor with no
per-row term at all, which is what makes it a real bound rather than a
formality.

The oracle half is small because the answer is a bool: what is worth
replaying is that a zero-AREA layer is not an empty one, and that a
reference counts its own rows rather than its owner's.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_is_empty.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import ScalarOracle

# NO per-row term. A metadata operation that grew with the layer would
# fail this, which is the whole point of the zero.
CHECK = ScalarOracle("is_empty", (4,))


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
    return str(tmp_path_factory.mktemp("isempty_cases"))


class TestTheStoredOracle:
    """Five sealed KLayout 0.30.9 records, replayed at case scale."""

    def test_the_fixture_names_its_oracle(self):
        CHECK.assert_matrix()

    @pytest.mark.parametrize("record", CHECK.records(), ids=CHECK.ids())
    def test_the_answer_is_what_klayout_returned(self, record, cases):
        layer = CHECK.source(record, cases)
        got = {"kind": "bool", "value": layer.is_empty()}
        assert got == record["answers"]["polygon"]

    def test_every_receiver_shape_matches(self, cases):
        for fact, layer in CHECK.receivers(cases):       # loop-ok: fixed
            want = fact["answers"]["is_empty?@full_polygon_select"]
            got = {"kind": "bool", "value": layer.is_empty()}
            assert got == want, fact["name"]
