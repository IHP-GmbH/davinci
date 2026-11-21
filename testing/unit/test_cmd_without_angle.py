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
"""``without_angle`` -- the edges NOT at an angle. 406 deck sites.

THE COMPLEMENT OVER LIVE ROWS, NOT OVER ALL OF THEM. A zero-length edge
is in neither this nor ``with_angle``, so the two do not partition the
layer -- which is what the reference was measured to do and what the
GF180 idiom
``.edges.without_angle(0).without_angle(45).without_angle(90)`` depends
on not noticing."""

import davinci
import pytest

import _cmdedges as ce


ORACLE = ce.load('without_angle')


@pytest.fixture(params=ce.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its five receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedges.receivers`.
    """
    return ce.receivers(ORACLE, ce.opened(ORACLE, str(tmp_path),
                                          request.param))


@pytest.mark.parametrize("record", ce.answers(ORACLE),
                         ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    assert ce.edges_of(ce.call(record, case)) == record["edges"]


class TestTheComplement:
    """It is the other half of ``with_angle`` over the live rows."""

    def test_the_two_halves_partition_the_live_rows(self, case):
        fe = case["fe"]
        assert fe.with_angle(0).size + fe.without_angle(0).size == fe.size
        assert fe.with_angle(45).size + fe.without_angle(45).size == fe.size

    def test_the_gf180_chain(self, case):
        fe = case["fe"]
        chain = fe.without_angle(0).without_angle(45).without_angle(90)
        assert chain.size == 2
        assert (chain.without_angle(-45).size
                == fe.without_angle(davinci.diagonal).size == 1)

    def test_absolute_is_taken_both_ways(self, case):
        fe = case["fe"]
        assert fe.without_angle(45, True).size == 19
        assert fe.without_angle(45, davinci.absolute).size == 19


class TestTheRefusals:
    """A guard raises rather than answering something else."""

    def test_a_polygon_receiver_IS_THE_CORNER_FILTER(self, case):
        """It used to be refused. On a polygon this is the complement of
        the reference's corner filter, over EVERY corner rather than
        over the live ones -- see ``test_cmd_with_angle_corner.py``.
        KLayout 0.30.9 over this fixture's polygon layer: 56 corners
        outside the acute window and 56 outside the zero sliver, which
        is all of them -- the merge's six collinear joints are not
        corners in the complement either."""
        r = case["rp"]
        assert r.without_angle(0.0, 87.0).size == 56
        assert r.without_angle(0.0, 0.0001).size == 56
        assert r.without_angle(0.0, 360.0).size == 0
        assert r.without_angle(0.0, 87.0).lay_type == "edge_pair"

    def test_absolute_is_refused_on_a_polygon(self, case):
        """The reference refuses the word on a Region in as many words."""
        with pytest.raises(TypeError):
            case["r"].without_angle(90.0, davinci.absolute)

    def test_an_angle_outside_the_range_raises(self, case):
        with pytest.raises(ValueError):
            case["fe"].without_angle(-91)
