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
"""``props_eq`` / ``props_ne`` / ``props_copy`` -- the net test inside a distance check.

WHAT IS PINNED, block by block of the strapped stack, each against
KLayout 0.30.9's stored answer:

    bridge   two wires 0.4 um apart joined through a strap on another
             layer: same-net under props_eq, absent under props_ne; a
             third unstrapped wire, the reverse
    shield   a LONGER different-net wire between two same-net wires
             hides their pair from the plain check and NOT from the
             same-net one -- a shield must be in the subject's scanner,
             and only matching nets are
    leak     two same-net wires both within reach of a different-net
             third: no same-net pair leaks through the third's scanner
             under props_ne, in either the space or the isolated form
    notch    an intra-polygon pair follows the constraint: reported
             under props_eq, not under props_ne
    sep      the two-layer form reads both columns
    copy     props_copy constrains nothing and stamps the subject's net,
             so a two-net symmetric pair is present once per net

And the refusals: a receiver without nets, a boolean's or a sizing's
output (the column is dropped, as the reference erases properties
there -- the fixture's PROBES record what the reference then does),
``width`` under a same/different constraint, an edge receiver, and
``props_eq + props_ne``.
"""

import json

import davinci
import pytest

import _cmdconn as cc

ORACLE = cc.load("props_eq")
PROBES = {p["category"]: p for p in ORACLE["probes"]}


@pytest.fixture(scope="module", params=cc.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, with its nets."""
    root = tmp_path_factory.mktemp("props" + request.param)
    return cc.receivers(ORACLE, cc.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = cc.pairs_of(cc.call(record, case))
    assert got == sorted(record["pairs"], key=json.dumps), (
        f"{record['category']}: {len(got)} pairs against {record['count']}")


def _block(layer, name):
    return cc.block_of(cc.pairs_of(layer), name)


class TestTheBlocks:
    """One question per block."""

    def test_a_strap_on_another_layer_decides_same_or_different_net(self, case):
        wn = case["wn"]
        assert len(_block(wn.space(0.5), "bridge")) == 2
        same = _block(wn.space(0.5, davinci.props_eq), "bridge")
        other = _block(wn.space(0.5, davinci.props_ne), "bridge")
        assert len(same) == 1 and same[0][1] == 400, "w0 to w1, strapped"
        assert len(other) == 1 and other[0][1] == 1200, "w1 to w2, not"

    def test_a_different_net_polygon_does_not_shield_a_same_net_pair(self, case):
        wn = case["wn"]
        plain = _block(wn.space(1.0), "shield")
        same = _block(wn.space(1.0, davinci.props_eq), "shield")
        assert len(plain) == 2, "lo-mid and mid-hi; lo-hi is shielded"
        assert len(same) == 1 and same[0][:4] == [20600, 300, 24000, 300]
        assert same == _block(wn.space(1.0, davinci.transparent, davinci.props_eq), "shield")
        assert len(_block(wn.space(1.0, davinci.props_ne), "shield")) == 2

    def test_no_same_net_pair_leaks_through_a_third_polygons_scanner(self, case):
        wn = case["wn"]
        other = _block(wn.space(0.5, davinci.props_ne), "leak")
        assert len(other) == 2 and all(r[0] == 43450 for r in other), "r to q1, r to q2"
        assert len(_block(wn.isolated(0.5, davinci.props_ne), "leak")) == 2
        same = _block(wn.space(0.5, davinci.props_eq), "leak")
        assert len(same) == 1 and same[0][:4] == [40000, 400, 43000, 400]

    def test_the_notch_follows_the_constraint(self, case):
        wn = case["wn"]
        assert len(_block(wn.space(0.5, davinci.props_eq), "notch")) == 1
        assert len(_block(wn.space(0.5, davinci.props_ne), "notch")) == 0
        assert len(_block(wn.isolated(0.5, davinci.props_eq), "notch")) == 0

    def test_the_two_layer_form_reads_both_columns(self, case):
        wn, tn = case["wn"], case["tn"]
        same = _block(wn.sep(tn, 0.5, davinci.props_eq), "sep")
        other = _block(wn.separation(tn, 0.5, prop_constraint=davinci.props_ne), "sep")
        assert len(same) == 1 and same[0][4] == "/"
        assert len(other) == 1
        assert same[0][5:] == [81300, 0, 81300, 1000], "the strapped T wire"
        assert other[0][5:] == [81000, 1300, 80000, 1300], "the unstrapped one"

    def test_props_copy_stamps_the_subject_net_and_doubles_a_two_net_pair(self, case):
        wn = case["wn"]
        plain = wn.space(0.5)
        copied = wn.space(0.5, davinci.props_copy)
        assert plain.net_ids is None
        assert copied.net_ids is not None and len(copied.net_ids) == copied.size
        assert plain.size == 9 and copied.size == 15
        # the bridge's strapped pair carries w0's net, once
        rows = cc.pairs_of(copied)
        assert rows.count([0, 400, 2000, 400, "|", 2000, 800, 0, 800]) == 1
        assert rows.count([0, 1200, 2000, 1200, "|", 2000, 1600, 0, 1600]) == 2
        # width takes props_copy and stamps one net per polygon
        wide = wn.width(0.5, davinci.props_copy)
        assert wide.size == 9 and len(wide.net_ids) == 9

    def test_the_spellings_are_one_call(self, case):
        wn = case["wn"]
        marker = cc.pairs_of(wn.space(0.5, davinci.props_eq))
        assert marker == cc.pairs_of(wn.space(0.5, prop_constraint=davinci.props_eq))
        both = wn.space(0.5, davinci.props_eq + davinci.props_copy)
        assert cc.pairs_of(both) == marker and len(both.net_ids) == both.size
        assert repr(davinci.props_eq + davinci.props_copy) == "davinci.props_eq + davinci.props_copy"
        assert (davinci.props_copy + davinci.props_ne) == (davinci.props_ne + davinci.props_copy)
        assert wn.space(0.5, davinci.props_eq).net_ids is None, "props_eq alone DROPS"


class TestTheRefusals:
    """Every refusal names its fix; the probes say what the reference does instead."""

    def test_a_receiver_without_nets_is_refused(self, case):
        with pytest.raises(TypeError, match="carries no net column"):
            case["w"].merged().space(0.5, davinci.props_eq)
        assert PROBES["noprops_eq_05"]["klayout_count"] == 9
        assert PROBES["noprops_ne_05"]["klayout_count"] == 0

    def test_a_boolean_or_a_sizing_drops_the_column_and_is_then_refused(self, case):
        wn = case["wn"]
        with pytest.raises(TypeError, match="carries no net column"):
            (wn & wn).space(0.5, davinci.props_eq)
        with pytest.raises(TypeError, match="carries no net column"):
            wn.sized(0.05).space(0.5, prop_constraint=davinci.props_ne)
        assert PROBES["and_eq_05"]["klayout_count"] == 9
        assert PROBES["sized_eq_05"]["klayout_count"] == 3
        assert PROBES["sized_ne_05"]["klayout_count"] == 6

    def test_the_other_layer_must_carry_nets_too(self, case):
        with pytest.raises(TypeError, match="carries no net column"):
            case["wn"].sep(case["t"], 0.5, davinci.props_eq)

    def test_width_refuses_a_same_or_different_constraint(self, case):
        with pytest.raises(TypeError, match="intra-polygon"):
            case["wn"].width(0.5, davinci.props_eq)
        with pytest.raises(TypeError, match="intra-polygon"):
            case["wn"].width(0.5, prop_constraint=davinci.props_ne)

    def test_an_edge_receiver_is_refused(self, case):
        with pytest.raises(TypeError, match="edge layer carries no nets"):
            case["wn"].to_edges().space(0.5, davinci.props_eq)

    def test_eq_and_ne_cannot_be_combined(self):
        with pytest.raises(TypeError, match="cannot be combined"):
            _ = davinci.props_eq + davinci.props_ne
        with pytest.raises(TypeError):
            _ = davinci.props_eq + 1
