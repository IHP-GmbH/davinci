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
"""The divergence registry is closed, complete and attributed.

WHAT THIS ADDS to the per-command suites. Each of them already pins its
OWN divergence: the fixture carries both numbers and the class asserts
the set. What none of them can see is the OTHER files, so a divergence
appearing in a command that had none was invisible. This file joins the
registry to what the fixtures and the suites declare, in both
directions, so a new one anywhere fails here.

IT ALSO REFUSES A RECORDED DEFECT. ``davinci_defect`` is a legal
verdict in the vocabulary because the adjudication has to be able to
reach it; it is not a legal STATE, because a defect is something to fix
rather than something to carry. An entry with that verdict fails.

THE ATTRIBUTION IS NOT ASSERTED HERE -- it is REASONED, in each entry
of ``_flatdivergence`` (its ``why`` and ``reasoning``), and the numbers
it records are asserted live by each command's own suite. What is asserted
here is that the reasoning exists, that it is closed over the fixtures,
and that its verdicts come from the fixed vocabulary.
"""

import json
import os

import pytest

import _flatdivergence as fd
import test_flatoracle_in as fin
import test_flatoracle_inside as fis
import test_flatoracle_nets as fne
import test_flatoracle_polygons as fpg
import test_flatoracle_sized as fsz

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _fixture(command, name="klayout_0_30_9.json"):
    """One command's committed fixture.

    Parameters
    ----------
    command : str
        The directory under ``data``.
    name : str, optional
        Which fixture file.

    Returns
    -------
    dict
        The parsed fixture.
    """
    with open(os.path.join(DATA, command, name), encoding="utf-8") as fh:
        return json.load(fh)


class TestTheRegistryIsWellFormed:
    """Every entry says the same things, in the same vocabulary."""

    @pytest.mark.parametrize("entry", fd.DIVERGENCES,
                             ids=[f"{e['command']}:{e['case']}"
                                  for e in fd.DIVERGENCES])
    def test_every_entry_carries_the_whole_record(self, entry):
        assert set(entry) == {"command", "case", "verdict", "predicts",
                              "davinci", "klayout", "why", "reasoning",
                              "changes_my_mind"}

    @pytest.mark.parametrize("entry", fd.DIVERGENCES,
                             ids=[f"{e['command']}:{e['case']}"
                                  for e in fd.DIVERGENCES])
    def test_the_verdict_is_from_the_vocabulary(self, entry):
        assert entry["verdict"] in fd.VERDICTS

    @pytest.mark.parametrize("entry", fd.DIVERGENCES,
                             ids=[f"{e['command']}:{e['case']}"
                                  for e in fd.DIVERGENCES])
    def test_the_two_engines_really_differ(self, entry):
        # A registry of divergences may not carry an agreement: that
        # would be a stale entry nobody notices.
        assert entry["davinci"] != entry["klayout"]

    @pytest.mark.parametrize("entry", fd.DIVERGENCES,
                             ids=[f"{e['command']}:{e['case']}"
                                  for e in fd.DIVERGENCES])
    def test_the_reasoning_is_written_out(self, entry):
        for key in ("why", "reasoning", "changes_my_mind"):
            assert len(entry[key]) > 40, key

    def test_a_case_appears_once(self):
        keys = [(e["command"], e["case"]) for e in fd.DIVERGENCES]
        assert len(keys) == len(set(keys))

    def test_no_defect_is_merely_RECORDED(self):
        # The verdict exists so the adjudication can reach it. Reaching
        # it is a bug report, not a state this suite may sit in.
        assert fd.with_verdict("davinci_defect") == ()

    def test_where_davinci_matches_the_construction_it_is_not_blamed(self):
        for entry in fd.DIVERGENCES:                 # loop-ok: fixed set
            if entry["predicts"] is None:
                continue
            assert entry["davinci"] == entry["predicts"], entry["case"]
            assert entry["verdict"] != "davinci_defect"


class TestTheSetIsClosed:
    """The registry and the fixtures agree about what diverges.

    Both directions. A divergence the fixtures declare and the registry
    does not is an unadjudicated difference; a registry entry no fixture
    declares is a stale record of something that was fixed.
    """

    def test_it_covers_exactly_the_commands_that_diverge(self):
        assert set(fd.by_command()) == {"covering", "in", "inside",
                                        "sized", "polygons",
                                        "first_edges", "second_edges",
                                        "nets"}

    def test_a_retired_case_is_a_record_and_not_an_entry(self):
        # A divergence that ended leaves the registry for RETIRED with
        # the date and the resolution; it may not also stand as a live
        # entry, whatever number it carried.
        live = {(e["command"], e["case"]) for e in fd.DIVERGENCES}
        for entry in fd.RETIRED:                     # loop-ok: fixed set
            assert set(entry) == {"command", "case", "was", "resolved", "how"}
            assert entry["was"] in fd.VERDICTS
            assert (entry["command"], entry["case"]) not in live
            assert len(entry["how"]) > 40

    def test_polygons_declares_the_eight_the_registry_carries(self):
        held = fpg.ADJUDICATED
        assert set(held) == {e["case"] for e in fd.by_command()["polygons"]}
        fixture = {r["category"]: r for r in _fixture("polygons")["answers"]}
        for entry in fd.by_command()["polygons"]:    # loop-ok: eight cases
            mine, theirs = held[entry["case"]], fixture[entry["case"]]
            assert theirs["merged"], entry["case"]
            if isinstance(entry["davinci"], tuple):
                assert entry["davinci"] == (mine["area_dbu2"], mine["bbox"])
                assert entry["klayout"] == (theirs["area_dbu2"], theirs["bbox"])
            elif entry["davinci"] > 1000:
                assert entry["davinci"] == mine["area_dbu2"]
                assert entry["klayout"] == theirs["area_dbu2"]
                assert mine["count"] == theirs["count"]
            else:
                assert entry["davinci"] == mine["count"]
                assert entry["klayout"] == theirs["count"]
                assert mine["area_dbu2"] == theirs["area_dbu2"]

    @pytest.mark.parametrize("command", ["first_edges", "second_edges"])
    def test_the_edge_splits_declare_what_the_registry_carries(self, command):
        splits = {r["split"] for r in _fixture(command)["answers"]}
        cases = {e["case"] for e in fd.by_command()[command]}
        assert cases == {"symmetric_split", "scanner_split"}
        assert splits == {"receiver", "reported", "scanner"}
        symmetric = [r for r in _fixture(command)["answers"]
                     if r["split"] == "reported"]
        assert len(symmetric) == 9
        assert sum(r["count"] for r in symmetric) == 225

    def test_nets_declares_the_one_the_registry_carries(self):
        entry, = fd.by_command()["nets"]
        assert entry["case"] == "comb"
        assert entry["davinci"] == fne.COMB_DAVINCI_ROWS
        assert entry["klayout"] == fne.COMB_KLAYOUT_ROWS

    def test_covering_declares_the_two_the_registry_carries(self):
        declared = [(c["stem"], k) for c in _fixture("covering")["cases"]
                    for k in c["checks"] if "klayout_n" in k]
        assert len(declared) == 2
        assert {stem for stem, _ in declared} == {
            e["case"] for e in fd.by_command()["covering"]}
        for stem, check in declared:                 # loop-ok: two cases
            entry, = [e for e in fd.by_command()["covering"]
                      if e["case"] == stem]
            assert check["n"] == entry["davinci"]
            assert check["klayout_n"] == entry["klayout"]
            assert not check["asserted"]

    def test_in_declares_the_one_the_registry_carries(self):
        assert set(fin.DIVERGENCES) == {e["case"] for e
                                        in fd.by_command()["in"]}
        entry, = fd.by_command()["in"]
        assert entry["davinci"] == fin.C4_DAVINCI_N
        assert entry["klayout"] == fin.C4_KLAYOUT_N

    def test_inside_declares_the_two_the_registry_carries(self):
        # `chain` stays declared unanswered -- its record holds no
        # adjudicated answer -- but its divergence is RETIRED: the
        # chained hops answer the reference's 0 and 1 now.
        assert set(fis.UNANSWERED) - {"chain"} == {
            e["case"] for e in fd.by_command()["inside"]}
        assert ("inside", "chain") in {(e["command"], e["case"])
                                       for e in fd.RETIRED}
        entries = {e["case"]: e for e in fd.by_command()["inside"]}
        assert entries["qi4_self"]["davinci"] == fis.SELF_THIS_BUILD
        assert entries["qi4_self"]["klayout"] == fis.SELF_REFERENCE

    def test_sized_declares_the_two_the_registry_carries(self):
        held = fsz.CHECK.adjudicated
        assert set(held) == {e["case"] for e in fd.by_command()["sized"]}
        for entry in fd.by_command()["sized"]:       # loop-ok: two cases
            gap = abs(entry["davinci"] - entry["klayout"])
            assert gap == held[entry["case"]], entry["case"]

    def test_with_length_declares_none_and_its_entry_is_retired(self):
        # THE PAIR TABLE ONCE CARRIED THE ONE ROUNDING DIVERGENCE. The
        # ruling of 2026-09-04 adopted the reference's integer length
        # for both forms, so the registry holds no with_length entry
        # and the retired one names the resolution; the command's own
        # suite holds davinci to the reference on every row of both
        # hand-built tables and recounts the moved rows from the
        # stored lengths -- the two counts below are those, not a
        # divergence.
        table = _fixture("with_length", "klayout_0_30_9_pairs.json")
        edges = _fixture("with_length", "klayout_0_30_9_edge_table.json")
        assert "with_length" not in fd.by_command()
        entry, = [e for e in fd.RETIRED if e["command"] == "with_length"]
        assert (entry["command"], entry["case"]) == ("with_length",
                                                     "pair_table_sloped_rounding")
        assert entry["resolved"] == "2026-09-04"
        assert table["rounding_sensitive"] == 665
        assert edges["rounding_sensitive"] == 628
        assert table["klayout"] == edges["klayout"] == "0.30.9"

    def test_no_other_command_declares_one(self):
        # Every builder fixture would carry `klayout_n`, and every
        # select fixture an unasserted check, if it had one.
        loud = set()
        for name in sorted(os.listdir(DATA)):        # loop-ok: fixtures
            path = os.path.join(DATA, name, "klayout_0_30_9.json")
            if not os.path.isfile(path):
                continue
            blob = open(path, encoding="utf-8").read()
            if '"klayout_n"' in blob or '"asserted": false' in blob:
                loud.add(name)
        assert loud == {"covering"}
