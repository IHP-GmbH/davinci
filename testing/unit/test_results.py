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
"""The two carriers a none-output command returns, on their own.

``ScaledInteger`` and ``Box`` are the group foundation: an exact
dimensional value and an explicitly-empty integer box. They are tested
here rather than through a command because their whole job is to refuse
things a command would never hand them -- a float corner, a non-positive
scale, the sentinel an empty reduction leaves behind -- and the refusal
is the feature.

THE EXCEPTION TABLE IS FIXED. A non-integer payload raises TypeError; a
non-positive dbu, a malformed coordinate vector, an unsupported width
and an empty-state contradiction raise ValueError. Nothing here invents
a new exception class.
"""

from fractions import Fraction

import pytest

from davinci.results import Box, ScaledInteger, decimal_text


class TestDecimalText:
    """Exact rendering, or an exact fraction. Never a rounded decimal."""

    @pytest.mark.parametrize("value,scale,want", [
        (0, 1000, "0"), (763, 1000000, "0.000763"), (-3, 1000, "-0.003"),
        (105, 1000, "0.105"), (3000000, 1000, "3000"), (20, 1000, "0.02"),
        (1, 2, "0.5"), (1, 8, "0.125"), (7, 5, "1.4"), (-1, 4, "-0.25"),
        ((1 << 63) - 1, 1, "9223372036854775807"),
    ])
    def test_exact_decimals(self, value, scale, want):
        """The digits are the value, not an approximation of it."""
        assert decimal_text(value, scale) == want

    @pytest.mark.parametrize("value,scale", [(1, 3), (2, 7), (5, 6)])
    def test_a_repeating_quotient_stays_a_fraction(self, value, scale):
        """A decimal that does not terminate is not truncated into one."""
        text = decimal_text(value, scale)
        assert "/" in text
        assert Fraction(text) == Fraction(value, scale)

    def test_a_large_int64_area_survives_intact(self):
        """No float anywhere on the path, so no digits are lost."""
        value = 8935141660703064064
        assert decimal_text(value, 1) == str(value)
        assert decimal_text(value, 1000000) == "8935141660703.064064"


class TestScaledInteger:
    """An integer numerator, its dimension, and its scale."""

    def test_it_carries_the_numerator_undivided(self):
        """The exact integer the reduction produced, plus the scale."""
        got = ScaledInteger(763, 2, 1000)
        assert got.value == 763 and got.dimension == 2 and got.dbu == 1000
        assert got.scale == 1000000
        assert got.microns == Fraction(763, 1000000)

    def test_the_record_is_base_ten_strings(self):
        """An int64 never passes through a JSON double."""
        assert ScaledInteger(763, 2, 1000).record() == {
            "kind": "scaled_integer", "dimension": 2,
            "value_dbu2": "763", "dbu_per_um": "1000"}
        assert ScaledInteger(105, 1, 1000).record()["value_dbu"] == "105"

    @pytest.mark.parametrize("value", [1.0, "763", None, True])
    def test_a_non_integer_numerator_is_refused(self, value):
        """A float numerator is the defect this class exists to stop."""
        with pytest.raises(TypeError):
            ScaledInteger(value, 2, 1000)

    @pytest.mark.parametrize("dbu,dimension", [(0, 2), (-1000, 2), (1000, 0),
                                               (1000, 3)])
    def test_a_bad_scale_or_dimension_is_refused(self, dbu, dimension):
        """The scale is positive and the dimension is a length or an area."""
        with pytest.raises(ValueError):
            ScaledInteger(1, dimension, dbu)

    def test_a_float_dbu_is_refused(self):
        """R1: the scale is the file's integer dbu, never a float."""
        with pytest.raises(TypeError):
            ScaledInteger(1, 2, 1000.0)

    def test_comparisons_are_exact_across_scales(self):
        """Equal microns compare equal whatever dbu each was measured at."""
        coarse = ScaledInteger(1, 1, 10)
        fine = ScaledInteger(100, 1, 1000)
        assert coarse == fine and hash(coarse) == hash(fine)
        assert not coarse < fine and coarse <= fine and coarse >= fine

    def test_comparison_against_a_float_does_not_round(self):
        """The float converts exactly, so the answer is the literal's."""
        tenth = ScaledInteger(100, 1, 1000)
        assert tenth == Fraction(1, 10)
        assert tenth != 0.1
        assert tenth < 0.1

    def test_an_unrelated_operand_is_not_ordered(self):
        """No accidental ordering against something that is not a number."""
        with pytest.raises(TypeError):
            ScaledInteger(1, 1, 1000) < "1"
        assert ScaledInteger(1, 1, 1000) != object()

    def test_the_deck_ratio_stays_exact(self):
        """``poly.area() / chip.area() * 100`` with nothing rounded."""
        part = ScaledInteger(763, 2, 1000)
        whole = ScaledInteger(2100, 2, 1000)
        assert part / whole == Fraction(763, 2100)
        assert (part / whole) * 100 == Fraction(76300, 2100)

    def test_dividing_by_zero_is_refused(self):
        """A zero denominator is an error, not an infinity."""
        with pytest.raises(ZeroDivisionError):
            ScaledInteger(1, 2, 1000) / ScaledInteger(0, 2, 1000)

    def test_truth_follows_the_value(self):
        """Zero is falsy, so ``if layer.area():`` reads correctly."""
        assert not ScaledInteger(0, 2, 1000)
        assert ScaledInteger(1, 2, 1000)

    def test_the_text_forms_are_exact(self):
        """What a deck's log line prints, and what a developer sees."""
        got = ScaledInteger(3000000, 1, 1000)
        assert str(got) == "3000" and f"{got} um" == "3000 um"
        assert "value=3000000" in repr(got) and "dbu=1000" in repr(got)


class TestBox:
    """Four integer corners at the run's width, or an explicit nothing."""

    def test_a_populated_box_reports_its_corners(self):
        """The corners are exactly what was measured."""
        box = Box((0, -3, 105, 20), 1000, 32)
        assert not box.empty and box.coords_dbu == (0, -3, 105, 20)
        assert box.dbu == 1000 and box.coord_width == 32

    def test_an_empty_box_is_not_the_origin(self):
        """No corner is invented, and the run's width is still known."""
        box = Box(None, 1000, 32)
        assert box.empty and box.coords_dbu is None
        assert box.left is box.bottom is box.right is box.top is None
        assert box.coord_width == 32
        assert box != Box((0, 0, 0, 0), 1000, 32)

    def test_the_record_distinguishes_the_two(self):
        """``coords_dbu = null`` is the load-bearing part."""
        assert Box(None, 1000, 32).record() == {
            "kind": "box", "empty": True, "coords_dbu": None,
            "dbu_per_um": "1000", "coord_width": 32}
        assert Box((0, -3, 105, 20), 1000, 32).record()["coords_dbu"] == \
            ["0", "-3", "105", "20"]

    def test_dimensional_accessors_are_scaled_integers(self):
        """DBox-like, and exact -- never a fourth floating-point class."""
        box = Box((0, -3, 105, 20), 1000, 32)
        assert isinstance(box.width, ScaledInteger)
        assert box.width.value == 105 and box.width.dimension == 1
        assert box.height.value == 23
        assert box.area.value == 105 * 23 and box.area.dimension == 2

    def test_an_empty_box_measures_zero(self):
        """Agreeing with KLayout's own ``DBox#area``, which is 0.0.

        Its ``width`` there is 4294967294 -- the sentinel subtracted --
        and that disagreement is recorded rather than reproduced.
        """
        box = Box(None, 1000, 32)
        assert box.width.value == 0 and box.height.value == 0
        assert box.area.value == 0

    def test_a_point_box_is_a_real_answer(self):
        """Zero-sized, and not empty."""
        box = Box((7, -9, 7, -9), 1000, 32)
        assert not box.empty and bool(box)
        assert box.width.value == 0 and box.area.value == 0

    @pytest.mark.parametrize("width,corner", [(32, 1 << 31), (32, -(1 << 31) - 1),
                                              (64, 1 << 63)])
    def test_a_corner_outside_the_declared_width_is_refused(self, width,
                                                            corner):
        """The width is the RUN's, so a corner has to fit it."""
        with pytest.raises(ValueError, match="outside int"):
            Box((0, 0, corner, 0) if corner > 0 else (corner, 0, 0, 0),
                1000, width)

    def test_the_int64_extremes_are_accepted(self):
        """A box no width-native subtraction could express is still legal."""
        low, high = -(1 << 63), (1 << 63) - 1
        box = Box((low, low, high, high), 1000, 64)
        assert box.coords_dbu == (low, low, high, high)
        assert box.width.value == high - low

    @pytest.mark.parametrize("coords", [(0, 0, -1, 0), (0, 0, 0, -1),
                                        (1, 1, 0, 0)])
    def test_an_inverted_payload_is_refused(self, coords):
        """That shape is the empty reduction's sentinel, not a box."""
        with pytest.raises(ValueError, match="inverted box"):
            Box(coords, 1000, 32)

    @pytest.mark.parametrize("coords", [(0, 0, 1), (0, 0, 1, 1, 1), ()])
    def test_a_malformed_vector_is_refused(self, coords):
        """Four corners, no more and no fewer."""
        with pytest.raises(ValueError, match="four corners"):
            Box(coords, 1000, 32)

    @pytest.mark.parametrize("corner", [0.0, "0", None, True])
    def test_a_non_integer_corner_is_refused(self, corner):
        """A float coordinate is the defect this refuses by name."""
        with pytest.raises(TypeError, match="integer dbu"):
            Box((corner, 0, 1, 1), 1000, 32)

    @pytest.mark.parametrize("width", [0, 16, 31, 128, "32", None])
    def test_an_unsupported_width_is_refused(self, width):
        """The run's dynamic width is 32 or 64 and nothing else."""
        with pytest.raises(ValueError, match="32 or 64"):
            Box((0, 0, 1, 1), 1000, width)

    @pytest.mark.parametrize("dbu,error", [(0, ValueError), (-1, ValueError),
                                           (1000.0, TypeError),
                                           ("1000", TypeError)])
    def test_a_bad_scale_is_refused(self, dbu, error):
        """The scale is a positive integer, as everywhere else."""
        with pytest.raises(error):
            Box((0, 0, 1, 1), dbu, 32)

    def test_equality_covers_the_scale_and_the_width(self):
        """Two boxes are the same ANSWER only if the run matched too."""
        box = Box((0, 0, 1, 1), 1000, 32)
        assert box == Box((0, 0, 1, 1), 1000, 32)
        assert hash(box) == hash(Box((0, 0, 1, 1), 1000, 32))
        assert box != Box((0, 0, 1, 1), 1000, 64)
        assert box != Box((0, 0, 1, 1), 100, 32)
        assert box != (0, 0, 1, 1)

    def test_the_text_forms_match_klayouts_spelling(self):
        """``(left,bottom;right,top)`` in microns, and ``()`` for empty."""
        assert str(Box((0, -3, 105, 20), 1000, 32)) == "(0,-0.003;0.105,0.02)"
        assert str(Box(None, 1000, 32)) == "()"
        assert "coord=int32" in repr(Box(None, 1000, 32))
