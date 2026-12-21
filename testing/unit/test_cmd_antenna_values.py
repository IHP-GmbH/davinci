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
"""Exact antenna value branches pinned to the reference implementation.

The subject is the native antenna code (``davinci._kernel``'s ``port_p5_*``
entry points) on host columns; every expected value is the reference's,
written here.
"""

from fractions import Fraction

import numpy as np

from davinci import _kernel


def _t(values):
    """An int64 host column."""
    return np.asarray(values, dtype=np.int64)


def _operand(area, perimeter=0, area_factor=1, perimeter_factor=0):
    """One single-net operand in integer database units."""
    return (_t([area]), _t([perimeter]),
            Fraction(area_factor), Fraction(perimeter_factor))


def _row(values, row=0):
    """One value row, with absent columns omitted and floats report-spelled."""
    out = {}
    for name, (column, present) in values.items():
        if not present[row]:
            continue
        value = column[row]
        out[name] = value if isinstance(value, str) else "%.12g" % value
    return out


def test_two_sloped_contours_are_rounded_before_the_net_sum():
    """Two equal diamonds are 11313.708... dbu each: 11314 + 11314."""
    diamond = [(0, -2000), (2000, 0), (0, 2000), (-2000, 0)]
    rings = [diamond, [(x + 5000, y) for x, y in diamond]]
    x = _t([x for ring in rings for x, _y in ring])
    y = _t([y for ring in rings for _x, y in ring])
    area, perimeter = _kernel.port_p5_net_geometry(
        x, y, _t([4, 4]), _t([0, 0]), 1, True, geometry=False)[2:]
    assert area.tolist() == [16_000_000]
    assert perimeter.tolist() == [22_628]


def test_zero_limit_with_a_diode_has_no_limit_values():
    """The limit guard encloses both max values in create_antenna_values."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(0), _operand(1_000_000), _operand(16_000_000),
        [(_t([1_000_000]), Fraction(1))], 1000))
    assert got == {"adiodes": "(1)", "agate": "1", "ametal": "16",
                   "diode_factors": "(1)", "ratio": "16"}


def test_a_relative_unchanged_limit_has_no_effective_limit_value():
    """A raise of one on 1e12 is below the reference's relative epsilon."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(10**12), _operand(1_000_000), _operand(2_000_000),
        [(_t([1_000_000]), Fraction(1))], 1000))
    assert got["max_ratio"] == "1e+12"
    assert "max_ratio_eff" not in got


def test_nondefault_area_only_factors_are_written_on_both_sides():
    """A non-default area-only operand still writes its factor and effective."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(1), _operand(1_000_000, area_factor=2),
        _operand(4_000_000, area_factor=3), [], 1000))
    assert got == {"agate": "1", "agate_eff": "2", "agate_factor": "2",
                   "ametal": "4", "ametal_eff": "12",
                   "ametal_factor": "3", "max_ratio": "1", "ratio": "6"}


def test_a_diode_factor_below_epsilon_skips_the_net():
    """`fabs(factor) < 1e-10` is the reference's zero-factor test."""
    verdict = _kernel.port_p5_antenna_verdict(
        Fraction(1), _operand(1_000_000), _operand(2_000_000),
        [(_t([1_000_000]), Fraction(1, 10**12))], 1000)
    assert verdict.tolist() == [False]


def test_effective_area_factors_straddle_the_literal_1e_6_cutoff():
    """Only a factor strictly above the reference's literal 1e-6 counts."""
    below = Fraction(999_999, 10**12)
    above = Fraction(1_000_001, 10**12)
    quiet = _kernel.port_p5_antenna_verdict(
        Fraction(1), _operand(1_000_000),
        _operand(2_000_000_000_000, area_factor=below), [], 1000)
    loud = _kernel.port_p5_antenna_verdict(
        Fraction(1), _operand(1_000_000),
        _operand(2_000_000_000_000, area_factor=above), [], 1000)
    assert quiet.tolist() == [False]
    assert loud.tolist() == [True]


def test_diode_factors_straddle_db_epsilon():
    """Below db::epsilon a present diode skips; above it raises the limit."""
    below = Fraction(99, 10**12)
    above = Fraction(101, 10**12)
    quiet = _kernel.port_p5_antenna_verdict(
        Fraction(1), _operand(1_000_000), _operand(2_000_000),
        [(_t([1_000_000]), below)], 1000)
    loud = _kernel.port_p5_antenna_verdict(
        Fraction(1), _operand(1_000_000), _operand(2_000_000),
        [(_t([1_000_000]), above)], 1000)
    assert quiet.tolist() == [False]
    assert loud.tolist() == [True]


def test_reported_effective_limits_straddle_db_epsilon():
    """The relative max-ratio change is reported on the >= 1e-10 side."""
    below = _row(_kernel.port_p5_antenna_values(
        Fraction(10**12), _operand(1_000_000), _operand(2_000_000),
        [(_t([99_000_000]), Fraction(1))], 1000))
    above = _row(_kernel.port_p5_antenna_values(
        Fraction(10**12), _operand(1_000_000), _operand(2_000_000),
        [(_t([101_000_000]), Fraction(1))], 1000))
    assert "max_ratio_eff" not in below
    assert above["max_ratio_eff"] == "1.0000000001e+12"


def test_a_sub_epsilon_diode_does_not_raise_a_reported_limit():
    """The diode is listed, but its skip factor never creates max_ratio_eff."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(1), _operand(1_000_000), _operand(2_000_000),
        [(_t([0]), Fraction(1, 10**12))], 1000))
    assert got["diode_factors"] == "(1e-12)"
    assert got["max_ratio"] == "1"
    assert "max_ratio_eff" not in got


def test_area_values_follow_the_references_double_operation_order():
    """This integer is on a `%.12g` boundary for divide vs multiply twice."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(1), _operand(1_000_000), _operand(74_306_356_584_650),
        [], 1000))
    assert got["ametal"] == "74306356.5847"


def test_only_selected_violating_nets_get_value_columns():
    """String and float columns are sized to the selected net set, not all nets."""
    areas = _t([1_000_000, 2_000_000, 3_000_000])
    zeros = np.zeros(3, dtype=np.int64)
    gate = (areas, zeros, Fraction(1), Fraction(0))
    metal = (areas * 2, zeros, Fraction(1), Fraction(0))
    values = _kernel.port_p5_antenna_values(
        Fraction(1), gate, metal,
        [(areas, Fraction(1))], 1000, selected=_t([2]))
    assert all(column.shape == (1,) and present.shape == (1,)
               for column, present in values.values())
    assert _row(values)["adiodes"] == "(3)"


def test_a_zero_effective_gate_uses_the_nondividing_ratio_branch():
    """The helper retains IEEE NaN for its unreachable zero-gate row."""
    got = _row(_kernel.port_p5_antenna_values(
        Fraction(1), _operand(1_000_000, area_factor=0),
        _operand(2_000_000), [], 1000))
    assert got["agate_eff"] == "0"
    assert got["ratio"] == "nan"


def test_an_exact_tie_stays_nonviolating():
    """B12 keeps exact strict `>`; all baked real cases agree at the tie."""
    tied = _kernel.port_p5_antenna_verdict(
        Fraction(25), _operand(1_000_000), _operand(25_000_000), [], 1000)
    above = _kernel.port_p5_antenna_verdict(
        Fraction(25), _operand(1_000_000), _operand(25_000_001), [], 1000)
    assert tied.tolist() == [False]
    assert above.tolist() == [True]


def test_presence_masks_are_boolean():
    """The value store gets explicit boolean masks on every branch."""
    values = _kernel.port_p5_antenna_values(
        Fraction(1), _operand(1_000_000, 4000, 1, Fraction(1, 2)),
        _operand(2_000_000, 6000, 0, Fraction(1, 2)), [], 1000)
    assert all(np.asarray(present).dtype == np.bool_
               for _column, present in values.values())
