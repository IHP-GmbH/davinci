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
"""``props_eq`` / ``props_ne`` / ``props_copy`` -- the flat command matrix.

The committed KLayout 0.30.9 answers to fifteen property-constrained
distance checks over the strapped stack, every one replayed record by
record in both containers as an edge-pair multiset by
``test_cmd_props_eq.py::test_matches_the_reference`` -- so this module
holds the matrix alone; a second whole replay here asserted nothing new.
The five PROBES the fixture also carries -- the constraint on a layer
without nets, after a boolean and after a sizing -- are where davinci
refuses and the reference does not; ``test_cmd_props_eq`` asserts the
refusals.
"""

import _cmdconn as cc

ORACLE = cc.load("props_eq")
CATEGORIES = ("sp_all_05", "sp_eq_05", "sp_ne_05", "sp_copy_05",
              "sp_all_10", "sp_eq_10", "sp_ne_10", "sp_eq_10_tr",
              "sp_ne_10_tr", "iso_eq_05", "iso_ne_05", "sep_all_05",
              "sep_eq_05", "sep_ne_05", "w_copy_05")


class TestTheCommand:
    """The stored oracle's matrix."""

    def test_the_matrix_is_covered(self):
        assert ORACLE["command"] == "props_eq"
        assert ORACLE["klayout"] == "0.30.9"
        assert tuple(a["category"] for a in ORACLE["answers"]) == CATEGORIES
        assert ORACLE["digest"] == cc.load("nets")["digest"]
        assert {p["category"] for p in ORACLE["probes"]} == {
            "sized_eq_05", "sized_ne_05", "noprops_eq_05",
            "noprops_ne_05", "and_eq_05"}
        assert sum(a["count"] for a in ORACLE["answers"]) > 0
