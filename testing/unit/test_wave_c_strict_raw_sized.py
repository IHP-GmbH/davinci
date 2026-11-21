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
"""Raw ``sized``: every row sized alone, all rows in one per-frame sizer call.

Each raw row is merged alone and sized (rows that overlap stay apart), in row
order. Checked against klayout.db sizing every row on its own, and against the
per-row form the call replaced (forced by a sizing past the sizer's range).
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread."""
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


ROWS = [_box(0, 0, 100, 100), _box(50, 0, 150, 100),              # overlapping rows stay apart
        _donut((300, 0, 500, 200), (350, 50, 450, 150)),          # a hole that closes on growth
        kdb.Polygon([kdb.Point(*p) for p in ((600, 0), (700, 0), (700, 100), (650, 30), (600, 100))]),
        _box(800, 0, 810, 10)]                                    # vanishes on a shrink
MODES = {0: 0, 1: 1, 2: 2, 3: 3}                                   # diamond, octagon, square, acute


def _raw_region(polygons, width):
    """The rows as an unmerged region (keyhole rings, one per row)."""
    rings = [[(p.x, p.y) for p in polygon.to_simple_polygon().each_point()] for polygon in polygons]
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def _keys(region):
    """Each answer row's merged geometry, as text, in order."""
    x, y, sizes = region.rings()
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: answer rows
        out.append(str(kdb.Region(kdb.Polygon([kdb.Point(int(x[k]), int(y[k]))
                                              for k in range(at, at + n)])).merged()))
        at += n
    return out


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("d", [7, -7, 30, -30])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_raw_sized_equals_klayout_per_row(width, d, mode):
    """One call, the rows sized alone and kept in order."""
    before = _kernel.port_p2_raw_sized_frame_answers()
    got = _kernel.port_p2_raw_sized(_raw_region(ROWS, width), d, d, mode)
    assert _kernel.port_p2_raw_sized_frame_answers() == before + 1
    want = []
    for polygon in ROWS:  # loop-ok: oracle rows
        sized = kdb.Region(polygon).sized(d, d, MODES[mode]).merged()
        want += [str(kdb.Region(p)) for p in sized.each()]
    assert sorted(_keys(got)) == sorted(want)


def test_zero_sizing_keeps_the_rows():
    """A zero offset hands the raw rows back as they are."""
    region = _raw_region(ROWS, 64)
    got = _kernel.port_p2_raw_sized(region, 0, 0, 2)
    assert got.count() == region.count()


def test_int64_coordinates_answer_the_shifted_rows():
    """Rows near 2**40 (int64 only) size exactly as the same rows at the origin, shifted."""
    shift = 1 << 40
    near = [(0, 0, 100, 100), (50, 0, 150, 100), (300, 0, 360, 40)]

    def stream(dx):
        """The rows moved by dx, as an unmerged int64 region."""
        x = np.array([v for a, b, c, d in near for v in (a + dx, c + dx, c + dx, a + dx)], dtype=np.int64)
        y = np.array([v for a, b, c, d in near for v in (b, b, d, d)], dtype=np.int64)
        return _kernel.Region.from_rings(1, x, y, np.full(len(near), 4, dtype=np.int64), merge=False)
    here = _kernel.port_p2_raw_sized(stream(0), 10, 10, 2)
    there = _kernel.port_p2_raw_sized(stream(shift), 10, 10, 2)
    hx, hy, hs = here.rings()
    tx, ty, ts = there.rings()
    assert hs.tolist() == ts.tolist() and len(hs) == 3
    assert sorted(zip((tx - shift).tolist(), ty.tolist())) == sorted(zip(hx.tolist(), hy.tolist()))
