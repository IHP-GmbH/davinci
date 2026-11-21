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
"""``merged_props`` -- the merge that joins what merged.

The reference documents this as the property-joining merge and the
plain ``merged`` as the one that keeps differently-annotated shapes
apart. MEASURED, THEY ARE THE SAME ANSWER: ``merged(N)`` reaches the
C++ overload whose ``join_properties_on_merge`` defaults to true, so
both join. The fixture records BOTH spellings on the same input so the
claim is a number here rather than a reading, and the suite asserts
the identity rather than asserting a difference that is not there.

The join itself is the MAXIMUM per name, which is the reference's own
rule and its own example: ``{A: 17, C: 2.5}`` with ``{A: 1, B: 5}``
gives ``{A: 17, B: 5, C: 2.5}``.
"""

import pytest

import _cmdset as cs


ORACLE = cs.load('merged_props')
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


def annotated(case):
    """The property band twice, with the reference's own two sets.

    Parameters
    ----------
    case : dict
        The opened layers.

    Returns
    -------
    davinci.layer.Layer
        The two joined, eight rows over four footprints.
    """
    p = case["p"]
    left = cs.fresh(p).evaluate("put('A', 17); put('C', 2.5)")
    right = cs.fresh(p).evaluate("put('A', 1); put('B', 5)")
    return left.join(right)


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_geometry_matches(self, case):
        got, want = cs.agrees(annotated(case).merged_props(),
                              VARIANTS["1"])
        assert got == want

    def test_rows_and_properties_match(self, case):
        bad = cs.props_match(cs.rows(annotated(case).merged_props()),
                             VARIANTS["1"]["rows"])
        assert bad == []

    def test_an_overlap_count_matches(self, case):
        marked = cs.fresh(case["a"]).evaluate("put('K', 3)")
        got, want = cs.agrees(marked.merged_props(2), VARIANTS["2"])
        assert got == want

    def test_a_layer_with_no_properties_matches(self, case):
        got, want = cs.agrees(case["p"].merged_props(),
                              VARIANTS["noprops"])
        assert got == want

    def test_strings_join_by_maximum(self, case):
        left = cs.fresh(case["p"]).evaluate("put('S', 'hello')")
        right = cs.fresh(case["p"]).evaluate("put('S', 'world')")
        bad = cs.props_match(cs.rows(left.join(right).merged_props()),
                             VARIANTS["strings"]["rows"])
        assert bad == []


class TestTheIdentityWithMerged:
    """What the reference's code says, against what its prose says."""

    def test_plain_merged_joins_the_properties_too(self, case):
        bad = cs.props_match(cs.rows(annotated(case).merged()),
                             VARIANTS["plain_merged"]["rows"])
        assert bad == []

    def test_the_two_spellings_agree_on_this_case(self, case):
        joined = annotated(case)
        assert cs.rows(joined.merged_props()) == cs.rows(joined.merged())

    def test_the_reference_recorded_them_the_same(self):
        assert VARIANTS["1"]["rows"] == VARIANTS["plain_merged"]["rows"]


class TestWhatTheJoinDoes:
    """The maximum, and what absent contributes to it."""

    def test_a_name_only_one_side_carries_survives(self, case):
        props = annotated(case).merged_props().props
        assert props["B"] == [5.0] * 4
        assert props["C"] == [2.5] * 4

    def test_a_name_both_carry_takes_the_larger(self, case):
        assert annotated(case).merged_props().props["A"] == [17.0] * 4

    def test_a_layer_with_no_properties_carries_none(self, case):
        assert case["p"].merged_props().props == {}

    def test_the_receiver_is_not_changed(self, case):
        joined = annotated(case)
        before = joined.props
        joined.merged_props()
        assert joined.props == before


class TestRefusals:
    """What `merged_props` will not do."""

    def test_an_edge_receiver_is_refused(self, case):
        with pytest.raises(TypeError):
            case["b"].to_edges().merged_props()
