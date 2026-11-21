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
"""``perimeter_only`` -- an antenna operand whose effective area is its side walls.

``perimeter_only(L, t)`` is ``A_eff = P * t``; ``area_and_perimeter(L, t)``
is ``A + P * t``; ``area_only(L)`` -- and a bare layer -- is ``A``. The
factors are the exact rationals the deck wrote, ``0.54`` is ``27/50``,
and the seven perimeter-spec categories of the antenna fixture replay
against KLayout 0.30.9 in both containers. On the case's one sloped
net the rounded exact perimeter and the reference's double sum land
on the same side of both thresholds they were asked about.
"""

from fractions import Fraction

import davinci
import pytest

import _cmdconn as cc

ORACLE = cc.load("perimeter_only")


@pytest.fixture(scope="module", params=cc.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("perim" + request.param)
    return cc.receivers(ORACLE, cc.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = cc.polygons_of(cc.antenna(record, case, case["connectivity"]))
    assert got == cc.stored_polygons(record), (
        f"{record['category']}: {len(got)} polygons against {record['count']}")


def _blocks(layer):
    return sorted({int(layer.vertices_of(i)[:, 0].min()
                       + layer.vertices_of(i)[:, 0].max()) // 2 // cc.TILE
                   for i in range(layer.size)})               # loop-ok: rows


class TestTheOperand:
    """What the three constructors make, and what they refuse."""

    def test_the_factors_are_exact_rationals(self, case):
        spec = davinci.perimeter_only(case["m1"], 0.54)
        assert (spec.area_factor, spec.perimeter_factor) == (0, Fraction(27, 50))
        assert spec.layer is case["m1"]
        both = davinci.area_and_perimeter(case["g"], 0.1)
        assert (both.area_factor, both.perimeter_factor) == (1, Fraction(1, 10))
        plain = davinci.area_only(case["g"])
        assert (plain.area_factor, plain.perimeter_factor) == (1, 0)
        assert "area_and_perimeter" in repr(spec)

    def test_a_bare_layer_is_area_only(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        a = _blocks(c.antenna_check(g, m1, 25))
        b = _blocks(c.antenna_check(davinci.area_only(g), davinci.area_only(m1), 25))
        assert a == b == [2, 3, 7, 11]

    def test_the_perimeter_decides_where_the_area_does_not(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        # net C: 31 um^2 and 64 um of metal1 on a 1 um^2 gate
        assert 2 in _blocks(c.antenna_check(g, davinci.perimeter_only(m1, 0.5), 25)), "32"
        assert 2 not in _blocks(c.antenna_check(g, davinci.perimeter_only(m1, 0.3), 25)), "19.2"
        assert 2 in _blocks(c.antenna_check(g, davinci.perimeter_only(m1, 0.3), 15))
        # a perimeter gate: 4 um at 0.1 is 0.4 um^2 effective
        assert 2 in _blocks(c.antenna_check(davinci.perimeter_only(g, 0.1), m1, 25)), "77.5"
        assert 2 not in _blocks(c.antenna_check(davinci.area_and_perimeter(g, 0.1), m1, 25)), "22.1"

    def test_the_sloped_net_lands_where_the_reference_does(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        assert 8 in _blocks(c.antenna_check(g, davinci.perimeter_only(m1, 0.5), 7))
        assert 8 not in _blocks(c.antenna_check(g, davinci.perimeter_only(m1, 0.5), 8))

    def test_what_is_refused(self, case):
        with pytest.raises(TypeError, match="polygon layer"):
            davinci.perimeter_only(0.5, case["m1"])
        with pytest.raises(TypeError, match="polygon layer"):
            davinci.perimeter_only(case["m1"].to_edges(), 0.5)
        with pytest.raises(TypeError, match="expected a number"):
            davinci.perimeter_only(case["m1"], "0.5")
        with pytest.raises(TypeError, match="expected a number"):
            davinci.area_and_perimeter(case["m1"], None)
