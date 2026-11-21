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
"""``without_length`` -- the edges whose length falls OUTSIDE a window.

THE COMPLEMENT OVER LIVE ROWS -- see ``without_angle`` for why that is
not the complement over all of them."""

import pytest

import _cmdedges as ce
import _cmdpairconv as pc
import _cmdpairs as cp


ORACLE = ce.load('without_length')
# THE PAIR FORM'S RECORDS LIVE IN with_length's CORPUS FIXTURE, as the
# edge form's do: one command with a negation. See test_cmd_with_length.
PAIRS = pc.load('with_length')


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
    """It is the other half of ``with_length`` over the live rows."""

    def test_the_two_halves_partition_the_live_rows(self, case):
        fe = case["fe"]
        assert (fe.with_length(0.5).size + fe.without_length(0.5).size
                == fe.size)

    def test_the_open_form_too(self, case):
        fe = case["fe"]
        assert (fe.with_length(0.5, None).size
                + fe.without_length(0.5, None).size == fe.size)


class TestTheRefusals:
    """A guard raises rather than answering something else."""

    def test_a_polygon_receiver_is_refused(self, case):
        with pytest.raises(TypeError):
            case["r"].without_length(0.5)

    def test_both_is_an_edge_pair_option(self, case):
        with pytest.raises(TypeError):
            case["fe"].without_length(0.5, both=True)


# ---------------------------------------------------------------- pairs

@pytest.fixture(scope="module", params=cp.CONTAINERS)
def pairs_case(request):
    """Group 7's case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


@pytest.mark.parametrize("record",
                         [r for r in PAIRS["answers"] if r["conversion"] == "without_length"],
                         ids=lambda r: r["category"])
def test_matches_the_reference_on_pairs(pairs_case, record):
    pc.assert_record(record, pairs_case)


class TestThePairForm:
    """The inversion is per edge, and the connective comes after it."""

    def test_the_default_keeps_a_pair_with_one_edge_outside(self, pairs_case):
        import davinci

        # angle_limit(180) admits the corner pairs, whose two edges are
        # of different lengths: 38 pairs have an edge under 0.5 um and 6
        # have both, on the reference's own count
        pairs = pairs_case["a"].width(0.5, davinci.angle_limit(180))
        not_one = pairs.without_length(0.5, None)
        not_both = pairs.without_length(0.5, None, both=True)
        assert (not_one.size, not_both.size) == (38, 6)
        # NOT(both pass) is "at least one fails"; NOT(one passes) is
        # "both fail" -- the complements cross over
        assert not_one.size + pairs.with_length(0.5, None, both=True).size == pairs.size
        assert not_both.size + pairs.with_length(0.5, None).size == pairs.size

    def test_the_word_and_the_keyword_are_one_option(self, pairs_case):
        pairs = pairs_case["a"].width(0.5)
        assert (pairs.without_length(2.0, "both").index_ref.tolist()
                == pairs.without_length(2.0, both=True).index_ref.tolist())
