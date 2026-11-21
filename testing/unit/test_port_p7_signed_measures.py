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
"""Signed part measurements stay native and retain exact scalar and int64 semantics."""

import gc

import numpy as np
import pytest

import davinci
from davinci import _cppparted, _kernel
from davinci.settings import settings
from test_cpproute_parted_union import _write_layout, _readings

pytestmark = pytest.mark.host


def _box(x0, y0, x1, y1, merge=True):
    """A region at the same width and winding as the stored-row interface."""
    return _kernel.Region.from_rings(0, [x0, x0, x1, x1], [y0, y1, y1, y0], [4], merge=merge)


@pytest.mark.parametrize("signs", [(1, 1, -1), (-1, 1, 1), (-1, -1, -1)])
def test_signed_measures_match_existing_part_readings(signs):
    """Every window and scalar equals the former per-region integrators and signed sum."""
    a, b = _box(-20, -30, 40, 50), _box(0, 0, 80, 20)
    c = a.boolean(b, "and")
    terms = list(zip((a, b, c), signs))
    grid = ((-25, -35), (5, 4), (30, 40), (25, 30))
    expected = sum(sign*region.exact_area() for region, sign in terms)
    windows = sum(sign*region.window_areas(*grid) for region, sign in terms)
    assert _kernel.p7_signed_area(terms) == expected
    got = _kernel.p7_signed_windows(terms, *grid)
    del a, b, c, terms
    gc.collect()
    assert np.array_equal(got, windows) and got.base is not None


def test_signed_measures_preserve_scalar_width_and_window_wrapping():
    """Scalar sums can exceed int64; window sums retain the old modular array arithmetic."""
    side = 2**31-1
    big = _box(0, 0, side, side)
    terms = [(big, 1)]*3
    assert _kernel.p7_signed_area(terms) == 3*side*side > 2**63-1
    assert _kernel.p7_signed_area([(big, -1)]*3) == -3*side*side
    expected = (6*side*side+2**63) % 2**64-2**63
    got = _kernel.p7_signed_windows(terms, (0, 0), (1, 1), (side, side), (side, side))
    assert got.tolist() == [[expected]]


def test_signed_measure_refusals_and_empty_handles():
    """Any overflowing part or malformed grid retains the former None result."""
    raw, clean = _box(0, 0, 10, 10, merge=False), _box(0, 0, 10, 10)
    grid = ((0, 0), (1, 1), (10, 10), (10, 10))
    assert _kernel.p7_signed_area([(raw, 1), (clean, -1)]) == 0
    assert _kernel.p7_signed_windows([(clean, 1), (raw, -1)], *grid).tolist() == [[0]]
    huge = _box(0, 0, 2**32, 2**32)
    assert huge.exact_area() is None
    assert _kernel.p7_signed_area([(clean, 1), (huge, -1)]) is None
    big_grid = ((0, 0), (1, 1), (2**32, 2**32), (2**32, 2**32))
    assert huge.window_areas(*big_grid) is None
    assert _kernel.p7_signed_windows([(clean, 1), (huge, -1)], *big_grid) is None
    assert _kernel.p7_signed_windows([(clean, 1)], (0, 0), (0, 1), (10, 10), (10, 10)) is None
    empty = _kernel.Region.empty(0)
    assert _kernel.p7_signed_area([(empty, 1)]) == 0
    assert _kernel.p7_signed_windows([(empty, 1)], *grid).tolist() == [[0]]
    assert _kernel.p7_signed_area([]) == 0
    assert _kernel.p7_signed_windows([], *grid) is None
    with pytest.raises(TypeError, match="region handles"):
        _kernel.p7_signed_area([(None, 1)])
    with pytest.raises(ValueError, match="unit sign"):
        _kernel.p7_signed_area([(clean, 0)])


@pytest.mark.parametrize("flat", [True, False])
def test_parted_readings_use_native_reductions(tmp_path, monkeypatch, flat):
    """Flat and nested unions retain area/density rows and properties without settling."""
    import klayout.db as kdb

    path = tmp_path / "signed_parts.gds"
    _write_layout(path)
    fixture = kdb.Layout()
    fixture.read(str(path))
    child = fixture.top_cell()
    for level in range(3):  # loop-ok: fixture
        parent = fixture.create_cell("P" + str(level))
        parent.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(level, 40000*level, 0)))
        child = parent
    if flat:
        child.flatten(-1, True)
    fixture.write(str(path))
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    monkeypatch.setattr(_cppparted, "_ONLY_WHEN_MEMORY_BINDS", False)
    area, windows, calls = _kernel.p7_signed_area, _kernel.p7_signed_windows, []

    def native_area(*args):
        calls.append("area")
        return area(*args)

    def native_windows(*args):
        calls.append("windows")
        return windows(*args)

    monkeypatch.setattr(_kernel, "p7_signed_area", native_area)
    monkeypatch.setattr(_kernel, "p7_signed_windows", native_windows)
    try:
        scans = _kernel.port_p6_stats()[0]
        union, material, got = _readings(davinci.Layout(str(path)))
        assert union._pops is not None and material._pops is not None
        assert "area" in calls
        assert _kernel.port_p6_stats()[0] == scans + 12
        monkeypatch.setattr(_cppparted, "_PARTED_MIN", None)
        assert got == _readings(davinci.Layout(str(path)))[2]
    finally:
        settings.device = before
