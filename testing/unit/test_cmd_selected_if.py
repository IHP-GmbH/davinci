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
"""``selected_if`` -- the rows a program is true of.

The half of the expression language that reads rather than writes.
IHP's antenna deck spells all four of its Ant.b/e/d/f rules with it,
over properties an ``evaluate_nets`` put there, so the assertions that
matter are about what a predicate MEANS -- and above all what it means
for a property no row carries.

THAT LAST CASE IS THE ONE WORTH MEASURING. A missing property is not
zero and not an error: the reference selects NOTHING for both
``value('B') == 0`` and ``value('B') >= 1.0``, which is exactly what
IEEE says about a comparison against NaN. Davinci stores absent as
NaN and gets the reference's answer without a special case -- and the
fixture is what proves that is the reference's answer rather than a
convenient reading of it.
"""

import pytest

import _cmdset as cs

from davinci.expressions import ExpressionError


ORACLE = cs.load('selected_if')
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


def with_area(case):
    """The property band, each row carrying its own area in microns.

    Parameters
    ----------
    case : dict
        The opened layers.

    Returns
    -------
    davinci.layer.Layer
        Four rows carrying ``ar``.
    """
    return cs.fresh(case["p"]).evaluate(
        "scales(\"put('ar', shape.area)\")")


def two_properties(case):
    """The property band carrying the reference's own two values.

    Parameters
    ----------
    case : dict
        The opened layers.

    Returns
    -------
    davinci.layer.Layer
        Four rows carrying ``A`` and ``C``.
    """
    return cs.fresh(case["p"]).evaluate("put('A', 17); put('C', 2.5)")


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_a_threshold_on_a_property_matches(self, case):
        got, want = cs.agrees(with_area(case).selected_if(
            "value('ar') > 1.0"), VARIANTS["gt"])
        assert got == want

    def test_a_property_no_row_carries_selects_nothing(self, case):
        got, want = cs.agrees(
            two_properties(case).selected_if("value('B') == 0"),
            VARIANTS["missing"])
        assert got == want

    def test_the_same_holds_for_an_ordered_comparison(self, case):
        got, want = cs.agrees(
            two_properties(case).selected_if("value('B') >= 1.0"),
            VARIANTS["missing_ge"])
        assert got == want

    def test_the_bare_name_spelling_of_a_property_matches(self, case):
        got, want = cs.agrees(two_properties(case).selected_if("A == 17"),
                              VARIANTS["shortcut"])
        assert got == want

    def test_a_variable_threshold_matches(self, case):
        got, want = cs.agrees(with_area(case).selected_if(
            "value('ar') > thr", {"thr": 10.0}), VARIANTS["vars"])
        assert got == want

    def test_a_shape_measurement_predicate_matches(self, case):
        got, want = cs.agrees(
            cs.fresh(case["p"]).selected_if(
                "scales(\"shape.area < 10.0\")"),
            VARIANTS["shape"])
        assert got == want


class TestWhatSelectionMeans:
    """The properties the reference's numbers imply."""

    def test_the_kept_rows_keep_their_properties(self, case):
        got = with_area(case).selected_if("value('ar') > 1.0")
        assert got.props["ar"] == [4.0, 25.0, 100.0]

    def test_the_receiver_is_not_changed(self, case):
        layer = with_area(case)
        layer.selected_if("value('ar') > 1.0")
        assert layer.size == 4

    def test_a_conjunction_of_two_properties(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('ar', shape.area); put('f', shape.area > 4.5 "
            "? 1 : 0)\")")
        assert got.selected_if(
            "(value('f') == 0 && value('ar') >= 4.0)").size == 1

    def test_a_disjunction(self, case):
        assert with_area(case).selected_if(
            "value('ar') < 2.0 || value('ar') > 50.0").size == 2

    def test_a_negation_is_the_complement(self, case):
        layer = with_area(case)
        kept = layer.selected_if("value('ar') > 1.0").size
        dropped = layer.selected_if("!(value('ar') > 1.0)").size
        assert kept + dropped == layer.size

    def test_a_layer_with_no_properties_at_all_selects_nothing(self, case):
        assert case["p"].selected_if("value('nope') > 0").size == 0

    def test_a_constant_true_predicate_keeps_everything(self, case):
        assert cs.fresh(case["p"]).selected_if("1").size == 4

    def test_skip_inside_a_predicate_is_honoured(self, case):
        assert with_area(case).selected_if(
            "skip(value('ar') > 4.0); 1").size == 2

    def test_a_predicate_over_values_measures_no_geometry(self, case):
        # The antenna deck's form: stored values only.
        layer = two_properties(case)
        got = layer.selected_if("(value('C') == 2.5 && value('A') >= 17)")
        assert got.size == 4


class TestRefusals:
    """What the predicate will not do."""

    def test_an_unknown_name_is_refused(self, case):
        with pytest.raises(ExpressionError, match="not a variable"):
            two_properties(case).selected_if("nope > 1")

    def test_an_empty_expression_is_refused(self, case):
        with pytest.raises(ExpressionError):
            two_properties(case).selected_if("")

    def test_an_edge_receiver_is_refused(self, case):
        with pytest.raises(TypeError):
            case["b"].to_edges().selected_if("1")
