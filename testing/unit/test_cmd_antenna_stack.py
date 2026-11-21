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
"""``antenna_check`` -- the coverage cases beside the shared connectivity case.

WHAT IS PINNED, block by block of ``data/antenna_stack``, against the
reference's stored output on both containers:

    two scaled diodes          their areas add to the allowed ratio
    a bare diode among them    skips the net whatever the others say
    a diode the net lacks      protects nothing
    three gates on one net     their areas add (22.5 on 4 um^2)
    a gate-less net            skipped, metal, contact and diode alike
    three nets side by side    each judged on its own gate
    the stack                  metal2 counts metal2 only, metal3 metal3
                               only, and the lower checks keep their
                               answers as the stack grows
    the bridge                 two nets at stage one, one net at stage
                               two, the same two metal1 boxes
    a hole                     not metal: 40 um^2, not 49
    the tie                    exactly 25 on 1 does not violate 25
    the upper-stack diode      counts only once the stack reaches it

Every stored answer replays, and the refusals name their fix.
"""

import numpy as np
import pytest

import _cmdantenna as ca
import _cmdconn as cc

ORACLE = ca.load("antenna_stack")


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, every stage declared."""
    root = tmp_path_factory.mktemp("antstack" + request.param)
    return ca.receivers(ORACLE, ca.opened(ORACLE, str(root), request.param))


def test_the_matrix_is_covered():
    assert ORACLE["command"] == "antenna_check"
    assert ORACLE["klayout"] == "0.30.9"
    assert ORACLE["stages"] == [5, 7, 9]
    assert len(ORACLE["answers"]) == 38
    assert {a["stage"] for a in ORACLE["answers"]} == {1, 2, 3}
    assert sum(a["count"] for a in ORACLE["answers"]) > 0


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = ca.replay(record, case)
    assert ca.agree(got, record), (
        f"{record['category']}: {got.as_flat().size} polygons against "
        f"{record['count']}")


def _check(case, stage, gate, metal, ratio, *diodes):
    """The x tiles the violating nets sit in.

    Parameters
    ----------
    case : dict
        The module fixture.
    stage : int
        Which connectivity.
    gate, metal : object
        The operands, layers or specs.
    ratio : float
        The allowed ratio.
    *diodes
        Diode specs.

    Returns
    -------
    list of int
        Sorted tile numbers.
    """
    return ca.blocks(case["stacks"][stage].antenna_check(gate, metal, ratio,
                                                         *diodes))


class TestTheNets:
    """One question per block."""

    def test_two_scaled_diodes_add_their_areas(self, case):
        g, m1, d1, d2 = case["g"], case["m1"], case["d1"], case["d2"]
        # block 0: 34 um^2 of metal1 on 1 um^2, d1 2 um^2 and d2 3 um^2
        assert 0 in _check(case, 1, g, m1, 25, [d1, 1], [d2, 1]), "25 + 2 + 3"
        assert 0 not in _check(case, 1, g, m1, 25, [d1, 2], [d2, 2]), "25 + 4 + 6"
        assert 0 in _check(case, 1, g, m1, 25, [d1, 1]), "25 + 2 < 34"
        assert 0 not in _check(case, 1, g, m1, 25, [d1, 5]), "25 + 10"

    def test_a_bare_diode_among_scaled_ones_skips_the_net(self, case):
        g, m1, d1, d2 = case["g"], case["m1"], case["d1"], case["d2"]
        with_bare = _check(case, 1, g, m1, 25, [d1, 1], d2)
        assert 0 not in with_bare and 1 not in with_bare
        assert 0 in _check(case, 1, g, m1, 25, [d1, 1])
        assert 1 in _check(case, 1, g, m1, 25, [d1, 1])

    def test_a_diode_the_net_lacks_protects_nothing(self, case):
        g, m1, d1, d2 = case["g"], case["m1"], case["d1"], case["d2"]
        # block 1 carries d2 only, 3 um^2 of it, on 34 um^2 over 1
        assert 1 in _check(case, 1, g, m1, 25, [d1, 5])
        assert 1 in _check(case, 1, g, m1, 25, [d2, 2]), "25 + 6 = 31 < 34"
        assert 1 not in _check(case, 1, g, m1, 25, [d2, 4]), "25 + 12 > 34"
        assert 1 in _check(case, 1, g, m1, 25, [d2, 0.5]), "25 + 1.5"

    def test_three_gates_add_their_areas(self, case):
        g, m1 = case["g"], case["m1"]
        assert 2 in _check(case, 1, g, m1, 20), "90 on 4 = 22.5"
        assert 2 not in _check(case, 1, g, m1, 25)

    def test_a_gate_less_net_is_skipped_whatever_it_carries(self, case):
        g, m1, d1 = case["g"], case["m1"], case["d1"]
        for tile in _check(case, 1, g, m1, 0):
            assert tile not in (3, 9)
        assert 9 not in _check(case, 1, g, m1, 0, [d1, 1])
        # the metal-less gate beside it has 2 um^2 of poly on 1 of
        # gate, and poly over gate at 1 IS a violation: the reference
        # measured tile 3 in `antenna_check(g, p, 1)` (s1_gp_1)
        assert 3 in _check(case, 1, g, case["p"], 1)

    def test_separate_nets_are_judged_alone(self, case):
        g, m1 = case["g"], case["m1"]
        s = case["stacks"][1]
        at15 = s.antenna_check(g, m1, 15)
        assert sum(1 for t in ca.blocks(at15) if t == 4) == 1
        rows = [i for i in range(at15.size)                 # loop-ok: rows
                if int(at15.vertices_of(i)[:, 0].min()) // ca.TILE == 4]
        assert len(rows) == 2, "40 on 1 and 40 on 2"
        at30 = s.antenna_check(g, m1, 30)
        assert len([i for i in range(at30.size)             # loop-ok: rows
                    if int(at30.vertices_of(i)[:, 0].min()) // ca.TILE == 4]) == 1
        assert 4 not in _check(case, 1, g, m1, 45)

    def test_the_stack_accumulates_per_layer(self, case):
        g, m1, m2, m3 = case["g"], case["m1"], case["m2"], case["m3"]
        assert _check(case, 2, g, m2, 15) == [5], "metal2 20 on 1"
        assert _check(case, 2, g, m2, 25) == []
        assert _check(case, 3, g, m3, 25) == [5], "metal3 30 on 1"
        assert _check(case, 3, g, m3, 35) == []
        assert 5 in _check(case, 3, g, m1, 5) and 5 in _check(case, 1, g, m1, 5)
        half = cc.spec(["perimeter_only", "m3", 0.5], case)
        assert _check(case, 3, g, half, 20) == [5], "62 * 0.5 on 1"

    def test_the_bridge_joins_two_nets_at_stage_two(self, case):
        g, m1 = case["g"], case["m1"]
        before = case["stacks"][1].antenna_check(g, m1, 8)
        after = case["stacks"][2].antenna_check(g, m1, 8)

        def nets_in_block(layer, tile):
            """The distinct net ids of a result's rows in one tile."""
            ids = np.asarray(layer.net_ids).tolist()
            return {ids[i] for i in range(layer.size)       # loop-ok: rows
                    if int(layer.vertices_of(i)[:, 0].min()) // ca.TILE == tile}
        assert len(nets_in_block(before, 6)) == 2, "two nets, 10 on 1 each"
        assert len(nets_in_block(after, 6)) == 1, "one net, 20 on 2"

    def test_a_hole_is_not_metal(self, case):
        g, m1 = case["g"], case["m1"]
        assert 7 in _check(case, 1, g, m1, 39), "7 x 7 minus 3 x 3 = 40"
        assert 7 not in _check(case, 1, g, m1, 41)

    def test_the_tie_is_strict(self, case):
        g, m1 = case["g"], case["m1"]
        assert 8 not in _check(case, 1, g, m1, 25), "exactly 25 on 1"
        assert 8 in _check(case, 1, g, m1, 24.999)

    def test_a_diode_off_the_declared_connectivity_counts_at_no_stage(
            self, case):
        g, m1, d1 = case["g"], case["m1"], case["d1"]
        # block 10: 32 um^2 of metal1, and a 4 um^2 diode whose contact
        # sits under metal2 -- but the contact layer is declared to
        # metal1 only, so the diode joins the net at NO stage, and the
        # reference keeps flagging the block however large the factor
        # (measured: [d1, 10] at stage 2 clears block 0 and not this)
        assert 10 in _check(case, 1, g, m1, 25, [d1, 2])
        assert 10 in _check(case, 2, g, m1, 25, [d1, 2])
        assert 10 in _check(case, 2, g, m1, 25, [d1, 10])
        assert 0 not in _check(case, 2, g, m1, 25, [d1, 10]), "25 + 20 > 34"
        assert 10 in _check(case, 3, g, m1, 25, [d1, 4])

    def test_no_violation_is_an_empty_reference(self, case):
        out = case["stacks"][1].antenna_check(case["g"], case["m1"], 1000)
        assert out.size == 0 and out.is_ref
        # numpy on a CPU run (the host verdict), a tensor otherwise
        assert out.net_ids is not None and np.asarray(out.net_ids).size == 0


class TestTheValues:
    """The values the reference writes beside every marker.

    KLayout's ``antenna_check`` leaves every marker's ratio, the rule's
    limit and the areas it judged on the shape as properties, and its
    report writes them as tagged values (``[#ratio] float: 34``); the
    fixture holds them per item, read off the same 0.30.9 report the
    geometry came from.
    """

    @pytest.mark.parametrize("record", ORACLE["answers"],
                             ids=lambda r: r["category"])
    def test_every_answer_carries_the_reference_values(self, case, record):
        """Row for row the same multiset of values as the reference's
        items -- ratio, limit, areas, the perimeter and diode forms
        where the rule used them, and nothing where it did not."""
        got = ca.replay(record, case)
        mine = sorted(ca.values_of(got))
        theirs = sorted(ca.spelled(v) for v in record["values"])
        assert mine == theirs, record["category"]

    def test_the_values_are_a_hand_computation(self, case):
        """From the case's own geometry: a 1 um^2 gate under 34 um^2 of
        metal1 is a ratio of 34 against a limit of 25; a
        ``perimeter_only`` gate at 0.25 writes its perimeter and the
        effective area a quarter of it (the 1 um^2 gate: 4 um, 1 um^2)
        and no plain area; two diodes of 2 and 3 um^2 at factor 1
        raise the limit to 30."""
        g, m1 = case["g"], case["m1"]
        s = case["stacks"][1]
        plain = dict(ca.values_of(s.antenna_check(g, m1, 25))[0])
        assert plain == {"agate": "1", "ametal": "34", "max_ratio": "25",
                         "ratio": "34"}
        import davinci
        pg = [dict(v) for v in ca.values_of(
            s.antenna_check(davinci.perimeter_only(g, 0.25), m1, 25))]
        assert pg and all(
            float(v["agate_eff"]) == 0.25 * float(v["pgate"])
            and v["pgate_factor"] == "0.25" and "agate" not in v
            for v in pg)
        assert {v["pgate"] for v in pg} >= {"4"}, "the 1 um^2 gate"
        both = ca.values_of(s.antenna_check(g, m1, 25, [case["d1"], 1],
                                            [case["d2"], 1]))
        raised = [dict(v) for v in both if dict(v)["adiodes"] == "(2,3)"]
        assert len(raised) == 1 and raised[0]["max_ratio_eff"] == "30" \
            and raised[0]["diode_factors"] == "(1,1)"
        assert all("max_ratio_eff" not in dict(v) for v in both
                   if dict(v)["adiodes"] == "(0,0)")

    def test_no_limit_writes_no_limit(self, case):
        """A ratio of 0 reports every net and, as the reference does,
        writes no ``max_ratio``."""
        s = case["stacks"][1]
        got = ca.values_of(s.antenna_check(case["g"], case["m1"], 0))
        assert got
        assert all(set(dict(v)) == {"agate", "ametal", "ratio"} for v in got)

    def test_the_report_spells_them_as_the_reference_does(
            self, case, tmp_path):
        """Byte for byte against the wheel's writer for the same numbers:
        ``[#name] float: <%.12g>`` after the geometry, one per value."""
        import xml.etree.ElementTree as ET

        import davinci.report as report_module
        from klayout import rdb

        record = next(a for a in ORACLE["answers"]
                      if a["category"] == "s1_d2x05")
        got = ca.replay(record, case)
        mine = str(tmp_path / "mine.lyrdb")
        rep = report_module.report(mine, case["layout"])
        assert got.output("s1_d2x05", "antenna") == record["count"]
        rep.save()
        root = ET.parse(mine).getroot()
        written = sorted(
            tuple(v.text for v in item.iterfind("values/value"))[1:]
            for item in root.iterfind(".//item"))
        wheel = rdb.ReportDatabase("wheel")
        wheel.top_cell_name = "TOP"
        cell = wheel.create_cell("TOP").rdb_id()
        cat = wheel.create_category("s1_d2x05").rdb_id()
        for values in record["values"]:                    # loop-ok: rows
            item = wheel.create_item(cell, cat)
            for name in sorted(values):                    # loop-ok: fixed
                value = rdb.RdbItemValue(values[name])
                value.tag_id = wheel.user_tag_id(name)
                item.add_value(value)
        theirs_path = str(tmp_path / "wheel.lyrdb")
        wheel.save(theirs_path)
        theirs = sorted(
            tuple(v.text for v in item.iterfind("values/value"))
            for item in ET.parse(theirs_path).getroot().iterfind(".//item"))
        assert written == theirs
        assert any("[#max_ratio_eff] float: 26.5" in v and
                   "[#adiodes] text: '(3)'" in v for v in written)
        loaded = rdb.ReportDatabase()
        loaded.load(mine)
        back = sorted(
            tuple(sorted((loaded.tag_name(v.tag_id),
                          "%.12g" % v.float() if v.is_float() else v.string())
                         for v in item.each_value() if v.tag_id))
            for item in loaded.each_item())
        assert back == sorted(ca.spelled(v) for v in record["values"])


class TestTheRefusals:
    """Every wrong operand names its fix."""

    def test_a_layer_a_stage_has_not_reached(self, case):
        g, m2, m3 = case["g"], case["m2"], case["m3"]
        with pytest.raises(ValueError, match="not used in a connect"):
            case["stacks"][1].antenna_check(g, m2, 25)
        with pytest.raises(ValueError, match="not used in a connect"):
            case["stacks"][2].antenna_check(g, m3, 25)
        assert case["stacks"][3].antenna_check(g, m3, 25).size == 1

    def test_a_connectivity_with_no_declaration(self, case):
        fresh = case["layout"].connectivity()
        with pytest.raises(ValueError, match="not used in a connect"):
            fresh.antenna_check(case["g"], case["m1"], 25)

    def test_an_edge_gate_or_metal(self, case):
        s = case["stacks"][1]
        with pytest.raises(TypeError, match="must be a polygon layer"):
            s.antenna_check(case["g"].to_edges(), case["m1"], 25)
        with pytest.raises(TypeError, match="must be a polygon layer"):
            s.antenna_check(case["g"], case["m1"].to_edges(), 25)

    def test_a_diode_factor_that_is_not_a_number(self, case):
        s = case["stacks"][1]
        with pytest.raises(TypeError, match="number"):
            s.antenna_check(case["g"], case["m1"], 25, [case["d1"], "x"])
        with pytest.raises(TypeError, match="not a finite number"):
            s.antenna_check(case["g"], case["m1"], 25, [case["d1"], float("nan")])
        with pytest.raises(TypeError, match="argument 4"):
            s.antenna_check(case["g"], case["m1"], 25, [case["d1"], 1, 2])
