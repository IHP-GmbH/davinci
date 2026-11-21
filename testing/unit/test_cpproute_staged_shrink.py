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
"""A large shrink of rectilinear polygons is taken in steps, to the same answer.

The route's sizer shrinks a polygon by sweeping every edge into a strip as
deep as the offset and unioning the strips. A wide-line opening
(``sized(-5).sized(5)`` of a whole metal layer) shrinks wires 0.16 um wide
by 5 um, so every strip crosses dozens of others. ``bridge/sizer.cpp``
(``shrink_in_stages``) now takes such a shrink as a ladder of smaller ones
that add up to it -- the first about half the polygons' typical width --
for rectilinear polygons in the modes that keep a right-angle miter, where
a shrink is an erosion by a square and erosions by squares compose. The
other polygons keep the one-step shrink.

Held here, for shapes with thin parts on wide ones (combs, a mesh, holes,
necks exactly as wide as a step, staircases), boxes, and rectilinear
polygons mixed with sloped ones:

- the staged answer is KLayout 0.30.9's ``sized``: exactly where every
  polygon is rectilinear, within a dbu where a sloped one is present (its
  one-step shrink has the vertices it always had);
- the staged answer is the one-step answer's rows (the switch
  ``_kernel._staged_shrink`` off), for the shrink and for the opening the
  decks take;
- the staged path is taken where it should be and not elsewhere
  (``_kernel._staged_shrinks_taken``).
"""

import math

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16
MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit")
#: The modes that keep a right-angle miter: a rectilinear shrink is staged.
STAGED_MODES = ("square_limit", "acute_limit", "no_limit")

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r):
    """A regular-ish octagon on the grid (counter-clockwise)."""
    k = round(r * math.tan(math.pi / 8))
    return [(cx - k, cy - r), (cx + k, cy - r), (cx + r, cy - k),
            (cx + r, cy + k), (cx + k, cy + r), (cx - k, cy + r),
            (cx - r, cy + k), (cx - r, cy - k)]


def _comb(x0, y0, width, height, finger, length, pitch):
    """A plate with thin fingers on its top side, as separate boxes (the
    merge makes one rectilinear polygon of them)."""
    rings = [_rect(x0, y0, x0 + width, y0 + height)]
    for x in range(x0, x0 + width - finger + 1, pitch):  # loop-ok: fixture
        rings.append(_rect(x, y0 + height, x + finger, y0 + height + length))
    return rings


def _mesh(x0, y0, span, wire, pitch):
    """A square mesh of wires (one polygon with many holes), as boxes."""
    rings = []
    for at in range(0, span - wire + 1, pitch):  # loop-ok: fixture
        rings.append(_rect(x0 + at, y0, x0 + at + wire, y0 + span))
        rings.append(_rect(x0, y0 + at, x0 + span, y0 + at + wire))
    return rings


RECTILINEAR = {
    "comb": _comb(0, 0, 30000, 12000, 160, 3000, 400),
    "mesh_with_pad": _mesh(0, 0, 40000, 300, 1000) + [_rect(15000, 15000, 27000, 27000)],
    "holed_plate": [_rect(0, 0, 30000, 30000), _rect(14000, 14000, 16000, 16000)[::-1],
                    _rect(400, 400, 600, 29000)[::-1]],
    "thin_ring": [_rect(0, 0, 30000, 30000), _rect(9800, 9800, 20200, 20200)[::-1]],
    "neck_at_a_step": [_rect(0, 0, 12000, 12000), _rect(12000, 5375, 20000, 6625),
                       _rect(20000, 0, 32000, 12000)]
    + _comb(0, 20000, 30000, 12000, 160, 3000, 400),
    "staircase": [[(0, 0), (30000, 0), (30000, 10300), (20000, 10300), (20000, 10600),
                   (10000, 10600), (10000, 10900), (0, 10900)]]
    + _comb(0, 20000, 30000, 12000, 160, 3000, 400),
    "L_and_wires": [[(0, 0), (30000, 0), (30000, 11000), (11000, 11000), (11000, 30000),
                     (0, 30000)]]
    + [_rect(40000 + 400 * k, 0, 40160 + 400 * k, 30000) for k in range(20)],  # loop-ok: fixture
    "boxes_and_comb": [_rect(-20000, 0, -8000, 12000), _rect(-6000, 0, -5000, 9000)]
    + _comb(0, 0, 30000, 12000, 160, 3000, 400),
}

WITH_SLOPED = {
    "octagon_beside_comb": [_octagon(-30000, 10000, 15000)]
    + _comb(0, 0, 30000, 12000, 160, 3000, 400),
    "slanted_bus_and_mesh": [[(-60000, 0), (-48000, 0), (-18000, 30000), (-30000, 30000)]]
    + _mesh(0, 0, 40000, 300, 1000) + [_rect(15000, 15000, 27000, 27000)],
}

AMOUNTS = (1000, 2500, 3001, 5000)


def _region(rings):
    """Our merged region of ``rings`` (hulls written counter-clockwise, holes
    clockwise), each reversed to the product's clockwise hulls."""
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
    return (hulls - holes).merged()


def _as_klayout(region):
    """Our region's polygons as a KLayout region (one polygon per row)."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _sized(region, d, mode):
    """``region.sized(d, d, mode)``, asserted answered."""
    out, refusal = region.sized(d, d, MODES.index(mode))
    assert refusal == 0
    return out


@pytest.fixture
def one_step():
    """Every shrink in one step for the test's duration; restored after."""
    before = _kernel._staged_shrink(False)  # pylint: disable=protected-access
    yield
    _kernel._staged_shrink(before)  # pylint: disable=protected-access


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("name", sorted(RECTILINEAR))
def test_a_rectilinear_shrink_is_klayouts_exactly(name, amount, mode):
    """Staged or not, the shrink is KLayout's polygons, and so is the
    opening in the staged modes. In diamond and octagon mode the shrink
    chamfers the concave corners, and growing such a chamfered polygon
    lands one concave vertex half a dbu squared from KLayout's (one-step
    shrinks alike: those modes are never staged), so that opening is held
    within a dbu."""
    rings = RECTILINEAR[name]
    shrunk = _sized(_region(rings), -amount, mode)
    theirs = _klayout_region(rings).sized(-amount, -amount, MODES.index(mode))
    assert _as_klayout(shrunk).count() == theirs.count()
    assert (_as_klayout(shrunk).merged() ^ theirs).is_empty()
    opened = _sized(shrunk, amount, mode)
    theirs_opened = theirs.sized(amount, amount, MODES.index(mode))
    xor = _as_klayout(opened).merged() ^ theirs_opened
    if mode in STAGED_MODES:
        assert xor.is_empty()
    else:
        assert xor.sized(-1).is_empty()


@pytest.mark.parametrize("mode", STAGED_MODES)
@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("name", sorted(WITH_SLOPED))
def test_a_shrink_beside_sloped_polygons_is_klayouts_within_a_dbu(name, amount, mode):
    """The sloped polygon keeps its one-step shrink (constructed vertices
    rounded once, as before); the rectilinear ones beside it are staged.
    Nothing of the XOR against KLayout survives an opening by 1 dbu."""
    rings = WITH_SLOPED[name]
    shrunk = _sized(_region(rings), -amount, mode)
    theirs = _klayout_region(rings).sized(-amount, -amount, MODES.index(mode))
    assert (_as_klayout(shrunk).merged() ^ theirs).sized(-1).is_empty()
    opened = _sized(shrunk, amount, mode)
    theirs_opened = theirs.sized(amount, amount, MODES.index(mode))
    assert (_as_klayout(opened).merged() ^ theirs_opened).sized(-1).is_empty()


def _rows(region):
    """A region's rows as a sorted list of vertex cycles, each started at its
    smallest vertex (a box sized as a box and the same box out of a union
    start their rings at different corners), for an exact compare."""
    x, y, sizes = region.rings()
    rows, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        first = ring.index(min(ring))
        rows.append(tuple(ring[first:] + ring[:first]))
        at += n
    return sorted(rows)


@pytest.mark.parametrize("mode", STAGED_MODES)
@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("name", sorted({**RECTILINEAR, **WITH_SLOPED}))
def test_staged_and_one_step_answers_are_the_same(name, amount, mode, request):
    """The switch off gives the same point set, and the same rows once both
    are merged; the opening after it likewise."""
    rings = {**RECTILINEAR, **WITH_SLOPED}[name]
    staged = _sized(_region(rings), -amount, mode)
    staged_opened = _sized(staged, amount, mode)
    request.getfixturevalue("one_step")
    single = _sized(_region(rings), -amount, mode)
    single_opened = _sized(single, amount, mode)
    assert (_as_klayout(staged) ^ _as_klayout(single)).is_empty()
    assert _rows(staged.merged()) == _rows(single.merged())
    assert (_as_klayout(staged_opened) ^ _as_klayout(single_opened)).is_empty()
    assert staged_opened.exact_area() == single_opened.exact_area()


def test_the_staged_path_is_taken_where_it_applies():
    """Counted: a 5 um shrink of the comb (typical width ~1.5 um) is staged;
    the same in diamond mode, a shrink below the typical width, a growth,
    an anisotropic shrink, the switch off, and a set of sloped polygons
    alone are not."""
    taken = _kernel._staged_shrinks_taken  # pylint: disable=protected-access
    comb = _region(RECTILINEAR["comb"])
    before = taken()
    _sized(comb, -5000, "square_limit")
    assert taken() == before + 1
    for region, dx, dy, mode in (
            (comb, -5000, -5000, "diamond_limit"),
            (comb, -150, -150, "square_limit"),
            (comb, 5000, 5000, "square_limit"),
            (comb, -5000, -4000, "square_limit"),
            (_region([_octagon(0, 0, 15000)]), -5000, -5000, "square_limit")):
        out, refusal = region.sized(dx, dy, MODES.index(mode))
        assert refusal == 0 and out is not None
        assert taken() == before + 1, (dx, dy, mode)
    previous = _kernel._staged_shrink(False)  # pylint: disable=protected-access
    try:
        _sized(comb, -5000, "square_limit")
    finally:
        _kernel._staged_shrink(previous)  # pylint: disable=protected-access
    assert taken() == before + 1


def test_a_shrink_that_removes_everything_staged_is_empty():
    """A mesh of thin wires alone: every step leaves less, the last leaves
    nothing, and the answer is an empty region with its topology."""
    rings = _mesh(0, 0, 40000, 300, 1000)
    out = _sized(_region(rings), -5000, "square_limit")
    assert out.count() == 0
    assert _klayout_region(rings).sized(-5000).is_empty()
