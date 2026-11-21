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
"""Exact native density note numbers and decimal rounding."""

from fractions import Fraction

import numpy as np
import pytest

from davinci.props import Props
from davinci.writer.density_notes import (fixed3, global_density_notes,
                                          local_density_notes, polygon_boxes)


@pytest.mark.parametrize("value", [Fraction(1, 2000), Fraction(3, 2000),
                                   Fraction(-1, 2000), Fraction(-3, 2000),
                                   Fraction(123456789, 10000), Fraction(1, 3),
                                   Fraction(10**80+5, 10**30), Fraction(1, 10**80)])
def test_exact_half_even(value):
    scaled = round(value * 1000)
    sign = "-" if scaled < 0 else ""
    assert fixed3(value) == f"{sign}{abs(scaled)//1000}.{abs(scaled) % 1000:03d}"


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("lo,hi", [(0, 1), (0, 0.4), (0.6, 1), (0.2, 0.7)])
def test_local_numbers(inverse, lo, hi):
    nums = np.array([0, 1, 4000000, 14000000], dtype=np.int64)
    props = Props(len(nums))
    for name, value in (("density_num2", nums), ("density_den2", 16000000),
                        ("density_lo_ppm", lo * 1000000),
                        ("density_hi_ppm", hi * 1000000), ("density_mode", int(inverse))):
        props.put(name, value)
    boxes = (np.array([-1, 1, 2, 3], np.int64), np.zeros(4, np.int64),
             np.full(4, 4000, np.int64), np.full(4, 4000, np.int64))
    got = local_density_notes(props, boxes, 1000)
    assert got.shape == (4, 8)
    for k, n in enumerate(nums):
        ratio = Fraction(int(n), 16000000)
        low, high = Fraction(str(lo)), Fraction(str(hi))
        minimum = ((inverse and ratio < low) or
                   (not inverse and low == 0) or
                   (not inverse and high != 1 and ratio-low <= high-ratio))
        limit = (high if not inverse and low == 0 and high != 1 else
                 low if not inverse and high == 1 and low != 0 else
                 low if minimum else high)
        gap = max(limit-ratio if minimum else ratio-limit, 0)
        mode, side = ("min", "below") if minimum else ("max", "above")
        assert got[k, 2] == "window_area_um2   : 8.000"
        assert got[k, 3] == f"layer_area_um2    : {fixed3(Fraction(int(n), 2000000))}"
        assert got[k, 4] == f"ratio_percent     : {fixed3(ratio*100)}"
        assert got[k, 5] == f"limit_percent     : {fixed3(limit*100)} ({mode})"
        assert got[k, 6] == f"gap_percent       : {fixed3(gap*100)} ({side} limit)"
        assert got[k, 7] == f"area_gap_um2      : {fixed3(gap*8)}"


def test_boxes_include_holes_and_empty():
    arrays = (np.zeros(2, np.int64), np.array([0, 2, 3]),
              np.array([0, 4, 8, 12]),
              np.array([0, 0, 8, 8, 2, 3, 3, 2, -4, -4, -1, -1]),
              np.array([0, 8, 8, 0, 2, 2, 3, 3, 1, 5, 5, 1]))
    assert [c.tolist() for c in polygon_boxes(arrays)] == [[0, -4], [0, 1], [8, -1], [8, 5]]
    empty = (np.zeros(0), np.array([0]), np.array([0]), np.zeros(0), np.zeros(0))
    assert all(len(c) == 0 for c in polygon_boxes(empty))


@pytest.mark.parametrize("mode", ["min", "max"])
def test_global_notes(mode):
    ratio, limit, area = 0.125, 0.25, 10.0
    gap = max(limit-ratio if mode == "min" else ratio-limit, 0)
    got = global_density_notes((-0.001, 0, 4, 5), area, 1.25, ratio, limit, mode)
    assert got[0] == "Global Density Violation"
    assert got[1] == "chip_bbox_um      : (-0.001,0.000) - (4.000,5.000)"
    assert got[4] == "ratio_percent     : 12.500"
    assert got[7] == f"area_gap_um2      : {gap*area:.3f}"


def test_all_note_interfaces_call_compiled_bindings(monkeypatch):
    from davinci import _kernel

    names = ("port_p6_fixed3", "port_p6_boxes", "port_p6_local_notes", "port_p6_global_notes")
    calls = []

    def spy(name):
        original = getattr(_kernel, name)

        def invoke(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        return invoke

    for name in names:
        monkeypatch.setattr(_kernel, name, spy(name))
    assert fixed3(Fraction(1, 4)) == "0.250"
    polygon_boxes((np.zeros(0), np.array([0]), np.array([0]), np.zeros(0), np.zeros(0)))
    props = Props(0)
    for name in ("density_num2", "density_den2", "density_lo_ppm", "density_hi_ppm", "density_mode"):
        props.put(name, 0)
    assert local_density_notes(props, (np.zeros(0),) * 4, 1000).shape == (0, 8)
    assert len(global_density_notes((0, 0, 1, 1), 1, 0, 0, 0.1, "min")) == 8
    assert calls == list(names)
