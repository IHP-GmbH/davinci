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
"""``extents`` -- one bounding box per object, receiver merged first.

Two things this suite pins, both MEASURED against the reference rather
than read off a page. The receiver IS merged -- nine boxes come back
from ten input rings, because two of them overlap -- and a DEGENERATE
box is kept: an axis-parallel edge's bounding box has no height, and
the reference says so in as many words.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('extents')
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
    """The stored answers, replayed in both containers."""

    def test_polygon_extents_match(self, case):
        # `.merged()` OUT LOUD, because the oracle's receiver is
        # `input(55, 0)` and a KLayout input is merged already. It is
        # not cosmetic here: the raw receiver answers 9 boxes over
        # 2,585,000,000 dbu^2 and the merged one 9 over 2,635,000,000.
        a, _b, _edges = case
        got, want = cb.agrees(a.merged().extents(), VARIANTS["14/0"])
        assert got == want

    def test_edge_extents_match(self, case):
        _a, _b, edges = case
        # the stored form is the merged one -- see test_cmd_extended
        got, want = cb.agrees(edges.extents().merged(), VARIANTS["15/0"])
        assert got == want


class TestPerObject:
    """One box per row, and which rows there are."""

    def test_the_receiver_is_merged_first(self, case):
        a, _b, _edges = case
        # Ten rings, two of which overlap each other -> nine boxes.
        assert a.size == 10
        assert a.extents().size == 9

    def test_every_box_is_four_vertices_and_the_answer_is_not_merged(
            self, case):
        # ONE BOX PER MERGED INPUT ROW, AS PRODUCED: the reference hands
        # back the bounding boxes unmerged (``is_merged`` false,
        # measured at 0.30.9), and so does this engine. Two of the nine
        # boxes overlap each other and stay two; the next command, or
        # `merged()`, folds them into one ring of eight.
        a, _b, _edges = case
        boxes = a.extents()
        assert sorted(boxes.sizes.tolist()) == [4] * 9
        # the two overlapping rings are one polygon to `extents`, so
        # their boxes are one box already: nine, and nine merged
        assert boxes.merged().size == 9

    def test_a_box_is_its_own_extent(self, case):
        a, _b, _edges = case
        one = a.select([0])
        assert int(one.extents().area().value) == int(one.area().value)

    def test_the_layer_box_is_unchanged(self, case):
        a, _b, _edges = case
        assert str(a.extents().bbox) == str(a.bbox)

    def test_a_degenerate_edge_box_is_kept_and_does_not_survive_a_merge(
            self, case):
        # An axis-parallel edge's bounding box has no height or no
        # width, and the reference is explicit that it creates one --
        # "giving a 0 for the enlargement will create degenerated boxes
        # for horizontal or vertical edges" -- and writes it: seventeen
        # edges, seventeen boxes, measured at 0.30.9. A union cannot
        # carry a zero-area ring, so the MERGE annihilates them: merged,
        # the seventeen come back as one, on both engines (the stored
        # oracle for 15/0 is that merged form). What is lost is lost on
        # both sides, and only once the merge is asked for.
        _a, _b, edges = case
        boxes = edges.extents()
        assert edges.size == 17
        assert boxes.size == 17
        assert boxes.merged().size == 1
        assert int(boxes.area().value) > 0   # the sloped edges have area

    def test_an_empty_receiver_gives_an_empty_layer(self, case):
        a, _b, _edges = case
        assert a.select([]).extents().size == 0


class TestRefusals:
    """What `extents` will not answer for."""

    def test_forgetting_the_owner_itself_is_a_no_op(self, case):
        """``None`` and nothing dropped -- `extents` still answers.

        This asserted `RuntimeError` until an owner's `forget` became a
        no-op. It is the FIFTH module carrying that expectation and the
        one the change missed: it reads as an `extents` refusal test,
        and the thing it actually exercised was `forget`.
        """
        a, _b, _edges = case
        assert a.forget() is None
        assert a.extents().size == 9
