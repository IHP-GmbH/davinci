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
"""The placement transforms a flatten plan carries.

A flatten PLAN is the table set an opened layout produces for its
placements. Its angle and magnification columns must survive as
float64: an integer column would round a 30-degree placement to 29 and
collapse a magnification of 0.5 to a placement of nothing.
"""
import numpy as np
import pytest


@pytest.fixture
def plan(opened):
    """A real flatten plan, from the fixture with an AREF in it.

    Parameters
    ----------
    opened : callable
        The layout opener.

    Returns
    -------
    dict
        The plan.

    Notes
    -----
    The LAYOUT IS HELD by the fixture that produced it. The plan's
    columns are zero-copy views of engine memory and keep nothing
    alive -- see the array-views note in ``_core.pyx`` -- so a plan
    outliving its layout reads freed memory.
    """
    layout = opened("hier")
    return layout.read_layer(8, 0)._flatten_plan()


class TestThePlanColumns:
    """Angle and magnification survive the plan as float64."""

    def test_angle_is_float64(self, plan):
        assert plan["ct_angle"].dtype == np.float64

    def test_mag_is_float64(self, plan):
        assert plan["ct_mag"].dtype == np.float64

    def test_a_thirty_degree_placement_is_not_rounded_to_29(self, plan):
        """The defect this file found, as a number.

        KLayout writes 30 degrees as 29.999999999999993 -- the nearest
        double to 30 through its own conversion -- and an int64 cast
        truncates that to 29. The fixture places a cell at 30 degrees
        for exactly this reason.
        """
        angles = plan["ct_angle"].tolist()
        near30 = [a for a in angles if 29.0 < a < 31.0]
        assert near30, f"fixture lost its 30-degree placement: {angles}"
        assert all(abs(a - 30.0) < 1e-9 for a in near30)

    def test_a_magnification_of_two_survives(self, plan):
        assert 2.0 in plan["ct_mag"].tolist()

    def test_a_fractional_magnification_would_survive(self, plan):
        """int64 would have collapsed 0.5 to 0 -- a placement of
        nothing. No fixture has one, so the property is asserted on
        the dtype rather than on a value.
        """
        assert np.issubdtype(plan["ct_mag"].dtype, np.floating)
        assert np.asarray(0.5, dtype=plan["ct_mag"].dtype) == 0.5

    def test_the_identity_variants_are_exactly_identity(self, plan):
        """``plan["ident"]`` names one variant per cell, and it must
        be the untransformed one.

        Keyed on that column and NOT on "angle == 0": the fixture
        places a cell at magnification 2 with no rotation, so a zero
        angle says nothing on its own.
        """
        ident = plan["ident"]
        assert bool((plan["ct_angle"][ident] == 0.0).all())
        assert bool((plan["ct_mag"][ident] == 1.0).all())
        assert not bool(plan["ct_mirror"][ident].any())

    def test_a_scaled_placement_is_not_an_identity_variant(self, plan):
        """The fixture's magnification-2 row, which has angle 0."""
        scaled = np.flatnonzero(plan["ct_mag"] == 2.0)
        assert len(scaled) == 1
        assert float(plan["ct_angle"][scaled[0]]) == 0.0
        assert int(scaled[0]) not in plan["ident"].tolist()
