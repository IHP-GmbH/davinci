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
"""``evaluate`` -- the command that takes a PROGRAM, not arguments.

IHP's antenna deck is written in this language, so the interesting
assertions are not that a call returns a layer but that an expression
means what the reference says it means: ``put`` writes, ``skip``
removes, ``value`` reads, a ternary chooses, a ``var`` binds, and a
variant hint is accepted and changes nothing.

DAVINCI'S NUMBERS ARE THE EXACT ONES. The reference computes a shape
measurement in microns and reads a 2x2 um box's area back as
3.9999999999999716 from a GDS and 4.0 from an OASIS; davinci measures
in dbu and divides once, so it answers 4.0 for both. The comparison is
therefore to a tolerance, and :data:`_cmdset.PROP_RTOL` is three
decades tighter than the gap it has to absorb.
"""

import pytest

import _cmdset as cs

from davinci.expressions import ExpressionError


ORACLE = cs.load('evaluate')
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

    def test_the_area_it_puts_matches(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('ar', shape.area)\")")
        assert cs.props_match(cs.rows(got), VARIANTS["area"]["rows"]) == []

    def test_skip_removes_the_rows_the_reference_removed(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('ar', shape.area); skip(shape.area < 5.0)\")")
        assert cs.agrees(got, VARIANTS["skip"]) == \
            (cs.answer(got), {k: VARIANTS["skip"][k]
                              for k in ("count", "area_dbu2", "bbox")})
        assert cs.props_match(cs.rows(got), VARIANTS["skip"]["rows"]) == []

    def test_existing_properties_are_dropped_by_default(self, case):
        got = cs.fresh(case["p"]).evaluate("put('A', 17); put('C', 2.5)")
        assert cs.props_match(cs.rows(got.evaluate("put('Z', 9)")),
                              VARIANTS["keep_false"]["rows"]) == []

    def test_existing_properties_are_kept_when_asked(self, case):
        got = cs.fresh(case["p"]).evaluate("put('A', 17); put('C', 2.5)")
        assert cs.props_match(
            cs.rows(got.evaluate("put('Z', 9)", {}, True)),
            VARIANTS["keep_true"]["rows"]) == []

    def test_a_variable_and_a_ternary_match(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('big', shape.area > thr ? 1 : 0)\")",
            {"thr": 10.0})
        assert cs.props_match(cs.rows(got), VARIANTS["vars"]["rows"]) == []

    def test_the_perimeter_matches(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('pm', shape.perimeter)\")")
        assert cs.props_match(cs.rows(got),
                              VARIANTS["perimeter"]["rows"]) == []

    def test_the_hole_count_matches(self, case):
        got = cs.fresh(case["a"]).evaluate("put('h', shape.holes)")
        assert cs.props_match(cs.rows(got), VARIANTS["holes"]["rows"]) == []

    def test_the_bbox_extents_match(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "aniso_and_scales(\"put('w', shape.bbox.width); "
            "put('hh', shape.bbox.height)\")")
        assert cs.props_match(cs.rows(got), VARIANTS["bbox"]["rows"]) == []

    def test_an_expression_reads_what_it_just_wrote(self, case):
        got = cs.fresh(case["p"]).evaluate("put('A', 2)")
        got.evaluate("put('B', value('A') + 1)", {}, True)
        assert cs.props_match(cs.rows(got),
                              VARIANTS["inplace"]["rows"]) == []


class TestWhatEvaluateDoes:
    """The semantics the fixture's numbers imply."""

    def test_it_returns_the_receiver_when_nothing_is_skipped(self, case):
        layer = cs.fresh(case["p"])
        assert layer.evaluate("put('A', 1)") is layer

    def test_it_returns_a_smaller_layer_when_rows_are_skipped(self, case):
        layer = cs.fresh(case["p"])
        got = layer.evaluate("skip(1)")
        assert got is not layer
        assert got.size == 0

    def test_the_written_column_is_on_the_receiver(self, case):
        layer = cs.fresh(case["p"])
        layer.evaluate("put('A', 1)")
        assert layer.props == {"A": [1.0] * 4}

    def test_a_bare_skip_removes_everything(self, case):
        assert cs.fresh(case["p"]).evaluate("skip").size == 0

    def test_skip_false_removes_nothing(self, case):
        assert cs.fresh(case["p"]).evaluate("skip(0)").size == 4

    def test_a_var_binds_and_is_readable_after(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"var r = shape.area; put('a', r); put('b', r * 2)\")")
        assert got.props["b"] == [2 * v for v in got.props["a"]]

    def test_a_string_property_round_trips(self, case):
        got = cs.fresh(case["p"]).evaluate("put('S', 'hello')")
        assert got.props["S"] == ["hello"] * 4

    def test_the_three_hints_are_all_accepted(self, case):
        forms = ["put('a', 1)", "scales(\"put('a', 1)\")",
                 "aniso(\"put('a', 1)\")",
                 "aniso_and_scales(\"put('a', 1)\")"]
        got = [cs.fresh(case["p"]).evaluate(f).props
               for f in forms]                        # loop-ok: fixed
        assert got.count(got[0]) == len(got)

    def test_properties_survive_a_select(self, case):
        got = cs.fresh(case["p"]).evaluate(
            "scales(\"put('ar', shape.area)\")")
        assert got.select([1, 3]).props == {"ar": [4.0, 100.0]}


def counted_measurements(monkeypatch):
    """Record every per-row measurement the expression context makes.

    The context's measurements look the kernel's per-row measure up in
    :mod:`davinci._kernel` (``port_p4_measure``) when they run, so
    wrapping that one entry sees every one of them.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Undoes the wrapping after the test.

    Returns
    -------
    list
        Filled with a kernel's name each time it is called.
    """
    from davinci import _kernel

    calls = []
    real = _kernel.port_p4_measure
    names = {"area": "row_area2", "perimeter": "row_perimeter", "holes": "row_hole_count",
             "bbox.width": "row_bbox", "bbox.height": "row_bbox"}

    def native_counted(layer, key, **kwargs):
        calls.append(names[key])
        return real(layer, key, **kwargs)

    monkeypatch.setattr(_kernel, "port_p4_measure", native_counted)
    return calls


class TestMeasuresOnlyWhatItReads:
    """A program measures the columns it names, and nothing else.

    The perimeter splits every row's ring into its contours, so a
    program over stored values that measured it anyway paid for the
    whole layer's geometry on every call.
    """

    def test_a_program_over_values_measures_nothing(self, case,
                                                    monkeypatch):
        layer = cs.fresh(case["p"])
        calls = counted_measurements(monkeypatch)
        layer.evaluate("put('A', 2)")
        layer.evaluate("put('B', value('A') + 1)", {}, True)
        assert calls == []
        assert layer.props["B"] == [3.0] * 4

    def test_a_program_reading_the_area_measures_the_area_alone(
            self, case, monkeypatch):
        layer = cs.fresh(case["p"])
        calls = counted_measurements(monkeypatch)
        got = layer.evaluate("scales(\"put('ar', shape.area); "
                             "put('ar2', shape.area * 2)\")")
        assert calls == ["row_area2"]
        assert got.props["ar2"] == [2 * v for v in got.props["ar"]]


class TestRefusals:
    """What the language will not do."""

    def test_an_unknown_function_is_refused(self, case):
        with pytest.raises(ExpressionError, match="not part of the "
                                                  "expression language"):
            cs.fresh(case["p"]).evaluate("put('a', nonesuch(1))")

    def test_an_unknown_shape_measurement_is_refused(self, case):
        with pytest.raises(ExpressionError, match="not a measurement"):
            cs.fresh(case["p"]).evaluate("put('a', shape.centroid)")

    def test_an_unknown_bare_name_is_refused(self, case):
        with pytest.raises(ExpressionError, match="not a variable"):
            cs.fresh(case["p"]).evaluate("put('a', nope)")

    def test_a_bad_character_is_refused(self, case):
        with pytest.raises(ExpressionError, match="unexpected character"):
            cs.fresh(case["p"]).evaluate("put('a', 1) @ 2")

    def test_an_unbalanced_parenthesis_is_refused(self, case):
        with pytest.raises(ExpressionError):
            cs.fresh(case["p"]).evaluate("put('a', (1 + 2")

    def test_a_computed_property_name_is_refused(self, case):
        with pytest.raises(ExpressionError, match="written out"):
            cs.fresh(case["p"]).evaluate("put(1 + 1, 2)")

    def test_arithmetic_on_a_string_is_refused(self, case):
        with pytest.raises(ExpressionError, match="needs a number"):
            cs.fresh(case["p"]).evaluate("put('a', 'x' + 1)")

    def test_a_non_string_expression_is_refused(self, case):
        with pytest.raises(ExpressionError, match="is a string"):
            cs.fresh(case["p"]).evaluate(17)

    def test_variables_must_be_a_dict(self, case):
        with pytest.raises(TypeError, match="variables as a dict"):
            cs.fresh(case["p"]).evaluate("put('a', 1)", [("thr", 1)])

    def test_an_edge_receiver_is_refused(self, case):
        with pytest.raises(TypeError):
            case["b"].to_edges().evaluate("put('a', 1)")
