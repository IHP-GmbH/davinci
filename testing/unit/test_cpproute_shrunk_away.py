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
"""A shrink drops whole the rectilinear polygons too thin to keep anything.

A merged polygon whose rings are all rectilinear and whose hull box is at
most twice the shrink wide (or tall) has an empty answer at every corner
mode, so the route's sizer (``Region.sized``) drops it before sweeping a
ring for it -- on basilisk's Metal1 shrunk by half a slit window, nearly
all of its 10.3 M merged polygons. Held here against KLayout 0.30.9's flat
``sized`` of the same polygons, exactly (empty XOR, equal counts), at the
boundary of the rule -- boxes 2d - 1, 2d and 2d + 1 wide around wires,
L-, U-, T- and comb-shaped polygons, a thin frame with its hole, a rail
with pins standing out -- next to polygons the rule must keep: a U whose
base goes and whose arms stay, a wide frame, and a thin sloped polygon,
which keeps the swept path.
"""

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16
D = 100
MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit")

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _thin(width, at):
    """Rectilinear polygons whose hull box is ``width`` on one side, at ``at``."""
    x, w = at, width
    shapes = [
        _rect(x, 0, x + w, 3000),                                      # a wire
        [(x + 1000, 0), (x + 1000 + w, 0), (x + 1000 + w, 2000),       # an L, w wide overall
         (x + 1000 + w // 2, 2000), (x + 1000 + w // 2, 3000),
         (x + 1000, 3000)],
        [(x + 2000, 0), (x + 5000, 0), (x + 5000, w), (x + 4000, w),   # a rail with a pin cut
         (x + 4000, w - 30), (x + 3900, w - 30), (x + 3900, w),
         (x + 2000, w)],
        [(x + 6000, 0), (x + 9000, 0), (x + 9000, w),                  # a comb, w tall
         (x + 8600, w), (x + 8600, w // 2), (x + 8400, w // 2),
         (x + 8400, w), (x + 7600, w), (x + 7600, w // 3),
         (x + 7400, w // 3), (x + 7400, w), (x + 6000, w)],
    ]
    return shapes


def _frame(x, y, outer_w, outer_h, wall):
    """A frame: a box with a box hole (two rings, the hole wound clockwise)."""
    hull = _rect(x, y, x + outer_w, y + outer_h)
    hole = _rect(x + wall, y + wall, x + outer_w - wall, y + outer_h - wall)[::-1]
    return [hull, hole]


def _scene():
    """The thin polygons at three widths, the frames, and the keepers."""
    rings = []
    for k, width in enumerate((2 * D - 1, 2 * D, 2 * D + 1)):  # loop-ok: fixture
        rings += _thin(width, 20000 * k)
    rings += _frame(70000, 0, 3000, 2 * D, 60)                    # a thin frame: gone
    rings += _frame(80000, 0, 3000, 3000, 60)                     # a wide frame: swept
    rings.append([(90000, 0), (91000, 0), (91000, 1000),          # a U: arms 400 wide stay,
                  (90600, 1000), (90600, 150), (90400, 150),      # the 150 base goes
                  (90400, 1000), (90000, 1000)])
    rings.append([(95000, 0), (95300, 0), (95150, 3000)])         # a thin sloped needle
    rings.append([(97000, 0), (97100, 0), (97180, 4000),          # a thin sloped bar
                  (97080, 4000)])
    return rings


def _region(rings):
    """Our merged region of ``rings`` (hulls written counter-clockwise, holes
    clockwise), read as wound: each reversed to the product's clockwise
    hulls and counter-clockwise holes."""
    product = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in product for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in product for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in product], dtype=np.int64)
    return _kernel.Region.from_spans(KEY, xs, ys, sizes, clockwise=True)


def _klayout_region(rings):
    """KLayout's merged region of the same rings."""
    hulls = kdb.Region()
    holes = kdb.Region()
    for ring in rings:  # loop-ok: test oracle
        poly = kdb.Polygon([kdb.Point(x, y) for x, y in ring], True)
        area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                   in zip(ring, ring[1:] + ring[:1]))
        (hulls if area > 0 else holes).insert(poly)
    return hulls - holes


def _as_klayout(region):
    """Our region's polygons as a KLayout region (one polygon per row)."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _counts_xor(ours, theirs):
    """(our count, their count, XOR area) of two answers."""
    mine = _as_klayout(ours)
    return mine.count(), theirs.count(), (mine.merged() ^ theirs).area()


def test_the_scene_reads_the_same():
    """The fixture's merge is KLayout's (the frames' holes included)."""
    rings = _scene()
    got = _counts_xor(_region(rings), _klayout_region(rings).merged())
    assert got[0] == got[1] and got[2] == 0


_OFFSETS = [(dx, dy, mode) for mode in MODES
            for dx, dy in [(-D, -D), (0, -D), (-D, 0), (-D, -40), (-40, -D)]]


@pytest.mark.parametrize("dx,dy,mode", _OFFSETS)
def test_a_shrink_is_klayouts_with_thin_polygons_dropped(dx, dy, mode):
    """Every corner mode, isotropic and not: the shrink equals KLayout's flat
    ``sized`` exactly -- the polygons at 2d - 1 and 2d gone, those at 2d + 1
    kept as the thin strip KLayout keeps, the U's arms, the wide frame's
    answer, the sloped needle and bar."""
    rings = _scene()
    code = MODES.index(mode)
    out, refusal = _region(rings).sized(dx, dy, code)
    assert refusal == 0
    want = _klayout_region(rings).sized(dx, dy, code)
    mine, theirs, xor = _counts_xor(out, want)
    assert (mine, xor) == (theirs, 0)


@pytest.mark.parametrize("mode", MODES)
def test_only_thin_rectilinear_polygons_vanish(mode):
    """At 2d - 1 and 2d every thin polygon vanishes; at 2d + 1 one sliver
    stays per polygon, as KLayout keeps them; the U keeps its arms (its
    base is consumed, not the polygon)."""
    code = MODES.index(mode)
    for width, keeps in ((2 * D - 1, False), (2 * D, False),
                         (2 * D + 1, True)):  # loop-ok: three widths
        out, _ = _region(_thin(width, 0)).sized(-D, -D, code)
        assert (out.count() > 0) == keeps
        assert out.count() == _klayout_region(_thin(width, 0)).sized(-D, code).count()
    u = [(0, 0), (1000, 0), (1000, 1000), (600, 1000), (600, 150),
         (400, 150), (400, 1000), (0, 1000)]
    out, _ = _region([u]).sized(-D, -D, code)
    assert out.count() >= 2
    assert out.count() == _klayout_region([u]).sized(-D, code).count()
