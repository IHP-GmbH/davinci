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
"""``perimeter_only`` -- the flat command matrix: the perimeter-spec antenna rules.

The seven antenna categories whose gate or metal is a
``perimeter_only`` / ``area_and_perimeter`` spec, taken from the same
case and the same reference run as ``antenna_check``'s fixture.

The answers are replayed record by record, in both containers, by
``test_cmd_perimeter_only.py::test_matches_the_reference`` -- the same
case, stack and comparison -- so this module holds the matrix alone; a
second whole replay here asserted nothing new.
"""

import _cmdconn as cc

ORACLE = cc.load("perimeter_only")


class TestTheCommand:
    """The stored oracle's matrix."""

    def test_the_matrix_is_covered(self):
        assert ORACLE["command"] == "perimeter_only"
        assert ORACLE["klayout"] == "0.30.9"
        assert len(ORACLE["answers"]) == 7
        assert all(isinstance(a["gate"], list) or isinstance(a["metal"], list)
                   for a in ORACLE["answers"])
        assert ORACLE["digest"] == cc.load("antenna_check")["digest"]
