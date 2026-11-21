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
"""B1-B4 value oracles baked from the pinned 0.30.9 implementation."""

import pytest

import _cmdantenna as ca


ORACLE = ca.load("antenna_exact")


@pytest.fixture(params=ca.CONTAINERS)
def case(request, tmp_path):
    """Open the exact-value layout and declare its single stack stage."""
    layout = ca.opened(ORACLE, str(tmp_path), request.param)
    return ca.receivers(ORACLE, layout)


def test_the_exact_value_fixture_is_pinned():
    """The three requested gaps and the epsilon factor came from 0.30.9."""
    assert ORACLE["klayout"] == "0.30.9"
    assert [record["category"] for record in ORACLE["answers"]] == [
        "sloped_perimeter", "zero_limit_diode", "near_zero_diode",
        "area_factor_gate", "area_factor_metal"]


@pytest.mark.parametrize("record", ORACLE["answers"],
                         ids=lambda record: record["category"])
def test_every_marker_and_value_matches_the_reference(case, record):
    """The result agrees geometrically and by name to twelve digits."""
    got = ca.replay(record, case)
    assert ca.agree(got, record)
    assert sorted(ca.values_of(got)) == sorted(
        ca.spelled(values) for values in record["values"])


def test_the_sloped_net_exposes_per_contour_rounding(case):
    """The reference writes 22.628 um, not one-net rounding's 22.627 um."""
    record = ORACLE["answers"][0]
    got = [dict(values) for values in ca.values_of(ca.replay(record, case))]
    expected = {"agate": "1", "ametal_eff": "11.314",
                "max_ratio": "1", "pmetal": "22.628",
                "pmetal_factor": "0.5", "ratio": "11.314"}
    assert got == [expected] * record["count"]


def test_zero_limit_and_epsilon_diodes_follow_reference_branches(case):
    """A zero limit has no max values; a sub-epsilon diode skips the net."""
    zero, tiny = ORACLE["answers"][1:3]
    zero_values = [dict(v) for v in ca.values_of(ca.replay(zero, case))]
    expected = {"adiodes": "(1)", "agate": "1", "ametal": "16",
                "diode_factors": "(1)", "ratio": "16"}
    assert zero_values == [expected] * zero["count"]
    assert ca.replay(tiny, case).size == 0 and tiny["values"] == []


def test_area_only_factors_write_raw_factor_and_effective_values(case):
    """The gate and metal branches both carry the non-default area factor."""
    gate, metal = ORACLE["answers"][3:5]
    gate_values = dict(ca.values_of(ca.replay(gate, case))[0])
    metal_values = dict(ca.values_of(ca.replay(metal, case))[0])
    assert {name: gate_values[name] for name in
            ("agate", "agate_factor", "agate_eff")} == {
                "agate": "1", "agate_factor": "2", "agate_eff": "2"}
    assert {name: metal_values[name] for name in
            ("ametal", "ametal_factor", "ametal_eff")} == {
                "ametal": "16", "ametal_factor": "2", "ametal_eff": "32"}
