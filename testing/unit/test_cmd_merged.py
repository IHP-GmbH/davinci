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
"""``merged`` -- and the overlap count, which is the whole variant.

``merged()`` is the union and every other command in the engine
depends on it. ``merged(N)`` asks a different question: not "what
ground do these polygons cover" but "what ground do at least N of them
SHARE". The corpus is built for exactly that -- a lone box, an
overlapping pair, a three-deep stack, an abutment, two exactly
coincident rings and a keyhole donut a plain box eats into -- so the
three counts separate.

NOTHING IN ANY FENCED DECK CALLS ``merged(N)``. The only variant the
harvest found is one line of a photonics deck, so the reference's
stored answer is the only thing standing between this and a plausible
invention -- which is why every count, area and bbox below is the
reference's, measured once and replayed.
"""

import pytest

import davinci

import _cmdset as cs


ORACLE = cs.load('merged')
VARIANTS = ORACLE["variants"]


@pytest.fixture(params=cs.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its raw layers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdset.layers`.
    """
    return cs.layers(ORACLE, cs.opened(ORACLE, str(tmp_path),
                                       request.param))


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    @pytest.mark.parametrize("count", [0, 1, 2, 3, 4])
    def test_overlap_count_matches(self, case, count):
        got, want = cs.agrees(case["a"].merged(count), VARIANTS[str(count)])
        assert got == want

    def test_the_bare_call_is_the_union(self, case):
        got, want = cs.agrees(case["a"].merged(), VARIANTS["1"])
        assert got == want

    @pytest.mark.parametrize("count", [2, 3])
    def test_a_joined_operand_deepens_the_stack(self, case, count):
        joined = case["a"].join(case["b"])
        got, want = cs.agrees(joined.merged(count),
                              VARIANTS[f"join{count}"])
        assert got == want

    def test_an_edge_receiver_merges(self, case):
        edges = case["b"].to_edges()
        got, want = cs.agrees(edges.merged(), VARIANTS["edges"], edges=True)
        assert got == want


class TestWhatTheCountMeans:
    """The properties the reference's numbers imply, said out loud."""

    def test_zero_and_one_are_the_same_answer(self, case):
        assert cs.answer(case["a"].merged(0)) == \
            cs.answer(case["a"].merged(1))

    def test_a_deeper_count_never_covers_more(self, case):
        areas = [int(case["a"].merged(n).area().value)
                 for n in (1, 2, 3, 4)]           # loop-ok: fixed
        assert areas == sorted(areas, reverse=True)

    def test_an_abutment_is_depth_one_only(self, case):
        # The two abutting boxes share an edge and no area, so they are
        # one polygon at count 1 and nothing at count 2 -- which is the
        # difference between touching and overlapping.
        rows = [r for r in cs.rows(case["a"].merged(2))
                if r["bbox"][0] >= 120000 and r["bbox"][2] <= 140000]
        assert rows == []

    def test_two_coincident_rings_are_depth_two(self, case):
        rows = [r for r in cs.rows(case["a"].merged(2))
                if r["bbox"] == [150000, 0, 160000, 10000]]
        assert len(rows) == 1

    def test_an_empty_layer_merges_to_itself(self, case):
        empty = case["a"].select([])
        assert empty.merged(2).size == 0

    def test_the_count_survives_a_reference_receiver(self, case):
        whole = case["a"].select(list(range(case["a"].size)))
        got, want = cs.agrees(whole.merged(2), VARIANTS["2"])
        assert got == want


class TestRefusals:
    """What the overlap count will not do."""

    def test_an_edge_receiver_refuses_a_count(self, case):
        edges = case["b"].to_edges()
        with pytest.raises(TypeError, match="polygon layers"):
            edges.merged(2)

    def test_a_float_count_is_refused(self, case):
        with pytest.raises(ValueError, match="must be an integer"):
            case["a"].merged(2.0)

    def test_a_string_count_is_refused(self, case):
        with pytest.raises(ValueError, match="must be an integer"):
            case["a"].merged("2")


def test_the_fixture_describes_the_case_it_was_measured_on():
    assert ORACLE["klayout"] == "0.30.9"
    assert len(ORACLE["rings"]) == 29
    assert isinstance(davinci.Layout, type)
