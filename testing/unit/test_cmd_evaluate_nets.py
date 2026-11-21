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
"""``evaluate_nets`` -- an expression per NET, annotating the primary.

This is the command IHP's antenna deck is built on, and the whole of
Ant.b/e/d/f is four spellings of it: a ratio per net into a property,
a diode flag per net into another, the two joined with ``merged_props``
and the answer read back with ``selected_if``. The suite runs that
chain, because the chain is the command.

THE NET STACK IS BUILT BY CONSTRUCTION, not sampled: four nets, one
with a large metal-to-gate ratio and a diode over the threshold, one
with a small ratio and a diode under it, one gate with no metal at all
-- whose ratio is zero and which the reference still emits -- and one
metal joining TWO gates, so ``area`` on that net is the SUM of both
and each of its two rows reads the same value.
"""

import pytest

import davinci

import _cmdset as cs

from davinci.expressions import ExpressionError


ORACLE = cs.load('evaluate_nets')
VARIANTS = ORACLE["variants"]


@pytest.fixture(params=cs.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with the net stack connected.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdset.layers`, with ``connect(g, m)`` and
        ``connect(m, d)`` already declared -- the two pairs the
        reference deck declares.
    """
    layout = cs.opened(ORACLE, str(tmp_path), request.param)
    got = cs.layers(ORACLE, layout)
    netter = layout.connectivity()
    netter.connect(got["g"], got["m"])
    netter.connect(got["m"], got["d"])
    got["netter"] = netter
    return got


def ratio(case):
    """The metal-to-gate ratio per net, as the deck writes it.

    Parameters
    ----------
    case : dict
        The connected case.

    Returns
    -------
    davinci.layer.Layer
        The gate rings carrying ``ar``.
    """
    return davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                 "put('ar', area(m) / area)")


def diode(case):
    """The diode flag per net, as the deck writes it.

    Parameters
    ----------
    case : dict
        The connected case.

    Returns
    -------
    davinci.layer.Layer
        The gate rings carrying ``has_diode``.
    """
    return davinci.evaluate_nets(
        case["g"], {"d": case["d"]},
        "put('has_diode', area(d) > 0.16 ? 1 : 0)")


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_the_ratio_geometry_matches(self, case):
        got, want = cs.agrees(ratio(case), VARIANTS["ratio"])
        assert got == want

    def test_the_ratio_values_match(self, case):
        assert cs.props_match(cs.rows(ratio(case)),
                              VARIANTS["ratio"]["rows"]) == []

    def test_the_diode_flag_matches(self, case):
        assert cs.props_match(cs.rows(diode(case)),
                              VARIANTS["diode"]["rows"]) == []

    def test_the_two_joined_and_merged_match(self, case):
        joined = ratio(case).join(diode(case)).merged_props()
        assert cs.props_match(cs.rows(joined),
                              VARIANTS["all"]["rows"]) == []

    def test_the_antenna_selection_matches(self, case):
        joined = ratio(case).join(diode(case)).merged_props()
        hit = joined.selected_if(
            "(value('has_diode') == 0 && value('ar') >= 1.0)")
        got, want = cs.agrees(hit, VARIANTS["selected"])
        assert got == want
        assert cs.props_match(cs.rows(hit),
                              VARIANTS["selected"]["rows"]) == []

    def test_a_var_and_a_skip_match(self, case):
        got = davinci.evaluate_nets(
            case["g"], {"m": case["m"]},
            "var r = area(m) / area; put('ar', r); skip(r < 1.0)")
        assert cs.agrees(got, VARIANTS["skip"])[0] == \
            cs.agrees(got, VARIANTS["skip"])[1]
        assert cs.props_match(cs.rows(got), VARIANTS["skip"]["rows"]) == []

    def test_the_perimeters_match(self, case):
        got = davinci.evaluate_nets(
            case["g"], {"m": case["m"]},
            "put('pm', perimeter(m)); put('pg', perimeter)")
        assert cs.props_match(cs.rows(got),
                              VARIANTS["perimeter"]["rows"]) == []

    def test_a_caller_variable_matches(self, case):
        got = davinci.evaluate_nets(
            case["g"], {"m": case["m"]},
            "put('hot', area(m) / area > thr ? 1 : 0)", {"thr": 1.0})
        assert cs.props_match(cs.rows(got), VARIANTS["vars"]["rows"]) == []


class TestWhatPerNetMeans:
    """The semantics the reference's numbers imply."""

    def test_a_gate_with_no_metal_is_emitted_with_a_zero_ratio(self, case):
        values = ratio(case).props["ar"]
        assert values.count(0.0) == 1
        assert len(values) == 5

    def test_two_gates_on_one_net_read_the_same_value(self, case):
        values = ratio(case).props["ar"]
        assert values.count(4.0) == 2

    def test_the_primary_area_is_the_net_total(self, case):
        # Each gate is 0.5 x 0.5 um. Alone a gate would give 8.0 for
        # the 2.0 um^2 of metal; the two SHARING a net give 4.0, which
        # is what makes `area` a per-net sum rather than a per-shape
        # one.
        assert 4.0 in ratio(case).props["ar"]

    def test_the_output_carries_its_net_ids(self, case):
        assert ratio(case).net_ids is not None

    def test_a_program_that_writes_nothing_carries_nothing(self, case):
        got = davinci.evaluate_nets(case["g"], {"m": case["m"]}, "1")
        assert got.props == {}
        assert got.size == 5

    def test_the_method_and_the_module_name_agree(self, case):
        method = case["netter"].evaluate_nets(
            case["g"], {"m": case["m"]}, "put('ar', area(m) / area)")
        assert method.props == ratio(case).props


class TestTheAccumulator:
    """`into=`, which is what the ported IHP deck asks for."""

    def test_a_second_call_adds_its_column(self, case):
        first = davinci.evaluate_nets(
            primary_layer=case["g"], secondary_layers={"m": case["m"]},
            expression="put('ar', area(m) / area)")
        again = davinci.evaluate_nets(
            primary_layer=case["g"], secondary_layers={"d": case["d"]},
            expression="put('has_diode', area(d) > 0.16 ? 1 : 0)",
            into=first)
        assert sorted(again.props) == ["ar", "has_diode"]

    def test_the_accumulator_is_read_not_written(self, case):
        first = davinci.evaluate_nets(
            case["g"], {"m": case["m"]}, "put('ar', area(m) / area)")
        before = first.props
        again = davinci.evaluate_nets(
            case["g"], {"d": case["d"]},
            "put('has_diode', area(d) > 0.16 ? 1 : 0)", into=first)
        assert again is not first
        assert first.props == before
        assert again.props["ar"] == before["ar"]

    def test_it_is_the_answer_the_join_and_merge_gives(self, case):
        accumulated = davinci.evaluate_nets(
            case["g"], {"m": case["m"]}, "put('ar', area(m) / area)")
        accumulated = davinci.evaluate_nets(
            case["g"], {"d": case["d"]},
            "put('has_diode', area(d) > 0.16 ? 1 : 0)", into=accumulated)
        assert cs.props_match(cs.rows(accumulated),
                              VARIANTS["all"]["rows"]) == []

    def test_a_later_call_may_overwrite_one_column(self, case):
        got = davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                    "put('ar', area(m) / area)")
        got = davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                    "put('ar', 1)", into=got)
        assert got.props["ar"] == [1.0] * 5

    def test_an_accumulator_of_the_wrong_size_is_refused(self, case):
        got = davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                    "put('ar', 1)")
        with pytest.raises(ValueError, match="SAME primary"):
            davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                  "put('b', 1)", into=got.select([0, 1]))

    def test_a_skipping_program_refuses_an_accumulator(self, case):
        got = davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                    "put('ar', 1)")
        with pytest.raises(NotImplementedError, match="cannot be given"):
            davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                  "put('b', 1); skip", into=got)


class TestTheDeckSpelling:
    """The keyword names the ported IHP antenna deck's fence writes."""

    def test_the_fenced_call_shape_works(self, case):
        # `davinci_IHP_PDK/rule_decks/antenna.py`, the
        # DISABLED(Ant.b_*/Ant.e_*/Ant.d_*/Ant.f_*) block, spells it
        # with these three keywords and an `into=`; the whole of
        # Ant.b/e/d/f is this call, then `merged_props`, then
        # `selected_if`.
        acc = None
        for name, layer in (("m", case["m"]), ("d", case["d"])):
            acc = case["netter"].evaluate_nets(
                primary_layer=case["g"],
                secondary_layers={name: layer},
                expression=f"put('{name}_ratio', area({name}) / area)",
                into=acc)
        normalised = acc.merged_props()
        hit = normalised.selected_if("value('m_ratio') >= 1.0")
        assert sorted(normalised.props) == ["d_ratio", "m_ratio"]
        assert hit.size == 3


class TestRefusals:
    """What `evaluate_nets` will not do."""

    def test_a_layer_that_took_part_in_no_connect_is_refused(self, case):
        with pytest.raises(ValueError):
            davinci.evaluate_nets(case["a"], {"m": case["m"]}, "1")

    def test_a_secondary_that_took_part_in_no_connect_is_refused(self, case):
        with pytest.raises(ValueError):
            davinci.evaluate_nets(case["g"], {"x": case["a"]}, "1")

    def test_a_secondary_list_is_refused(self, case):
        with pytest.raises(TypeError, match="dict of names to layers"):
            davinci.evaluate_nets(case["g"], [case["m"]], "1")

    def test_an_unknown_symbol_in_the_expression_is_refused(self, case):
        with pytest.raises(ExpressionError, match="no secondary layer"):
            davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                  "put('a', area(nope))")

    def test_shape_is_not_available_per_net(self, case):
        with pytest.raises(ExpressionError, match="not a measurement"):
            davinci.evaluate_nets(case["g"], {"m": case["m"]},
                                  "put('a', shape.area)")
