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
"""``antenna_check`` -- the flat command matrix: eighteen ratio rules.

Every committed answer is the MERGED metal of the violating nets, as
KLayout 0.30.9 emitted it, compared as a polygon multiset with the
collinear seam vertices its merge drops and davinci's keeps removed
from both. Two stages, as the antenna decks are written: the stack up
to metal1 and its diode, then via1 and metal2 added.

The answers are replayed record by record, in both containers, by
``test_cmd_antenna_check.py::test_matches_the_reference`` -- the same
case, stage-to-stack choice and comparison -- so this module holds the
matrix alone; a second whole replay here asserted nothing new.
"""

import _cmdconn as cc

ORACLE = cc.load("antenna_check")


class TestTheCommand:
    """The stored oracle's matrix."""

    def test_the_matrix_is_covered(self):
        assert ORACLE["command"] == "antenna_check"
        assert ORACLE["klayout"] == "0.30.9"
        assert len(ORACLE["answers"]) == 18
        assert {a["stage"] for a in ORACLE["answers"]} == {1, 2}
        assert ORACLE["digest"] == cc.load("nets")["digest"]
        assert sum(a["count"] for a in ORACLE["answers"]) > 0
