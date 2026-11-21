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
"""``extended_in`` -- the inward extrusion, at twelve deck sites.

The reference defines it as ``extended(0, 0, 0, d)`` and so does this,
in one call rather than a second construction -- so the two cannot
drift apart, and the test that says so is the point of the suite.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('extended_in')
VARIANTS = ORACLE["variants"]


@pytest.fixture(params=cb.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its three receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    tuple
        ``(a, b, edges)``.
    """
    layout = cb.opened(ORACLE, str(tmp_path), request.param)
    return cb.receivers(ORACLE, layout)


class TestAgainstKLayout:
    """The stored answer, replayed in both containers."""

    def test_inward_extrusion_matches(self, case):
        _a, _b, edges = case
        # the stored form is the merged one -- see test_cmd_extended
        got, want = cb.agrees(edges.extended_in(0.5).merged(),
                              VARIANTS["13/0"])
        assert got == want


class TestItIsTheFourArgumentForm:
    """The identity the reference states, checked rather than assumed."""

    def test_it_equals_extended_with_only_inside(self, case):
        _a, _b, edges = case
        got = cb.answer(edges.extended_in(0.5))
        assert got == cb.answer(edges.extended(0, 0, 0, 0.5))

    def test_the_answer_is_one_row_per_edge_merged_by_the_next_command(
            self, case):
        # Exactly as in `extended`: one inward quad per edge, and the
        # quads of edges meeting at a corner overlap -- seventeen rows
        # that the next command, or `merged()`, folds into four.
        _a, _b, edges = case
        got = edges.extended_in(0.5)
        assert edges.size == 17
        assert got.size == 17
        assert got.merged().size == 4

    def test_a_zero_distance_has_no_area(self, case):
        _a, _b, edges = case
        assert int(edges.extended_in(0).area().value) == 0

    def test_the_deck_value_of_two_dbu_works(self, case):
        _a, _b, edges = case
        # Twelve deck sites write exactly `extended_in(0.002)`. Two dbu
        # is thin enough that nothing is lost to rounding, and the four
        # merged rows carry real area -- which is the whole of what
        # those sites need from it.
        got = edges.extended_in(0.002)
        assert got.size == 17
        assert got.merged().size == 4
        assert int(got.area().value) > 0


class TestRefusals:
    """What `extended_in` will not accept."""

    def test_a_polygon_receiver_is_refused(self, case):
        a, _b, _edges = case
        with pytest.raises(TypeError, match="needs an edge layer"):
            a.extended_in(0.5)
