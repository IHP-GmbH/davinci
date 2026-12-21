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
"""A large shrink is answered in batches of polygons, to the same rows.

A shrink's work is per polygon: the route's sizer sweeps each merged
polygon's rings and unions them on their own (``MergePositiveEach``), and
every answer lies inside its polygon, apart from every other's. So a shrink
of a layer holding more polygons than ``_kernel._shrink_batch`` is taken
batch by batch (``bridge/sizer.cpp``, ``shrink_in_batches``) and the
answers appended -- the same rows as at once, with the transient memory of
one batch's polygons instead of the whole layer's (on basilisk's Metal1,
10.3 M polygons, the opening's shrink held 9.5 GiB above its answer).

Held here, over a field of combs, meshes with holes, holed plates, boxes,
L shapes and octagons:

- the batched answer is the whole answer's rows (the batch 0: every shrink
  at once), for the shrink and for the opening the decks take, in every
  corner mode, down to a batch of one polygon (a polygon's holes travel with
  its hull);
- the batched answer is KLayout 0.30.9's ``sized``: exactly where every
  polygon is rectilinear, within a dbu where octagons are present;
- the batched path is taken where it should be and not elsewhere
  (``_kernel._batched_shrinks_taken``): a shrink of more polygons than the
  batch, not a growth, not a smaller layer, not with the batch 0.
"""

import math

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16
MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
         "no_limit")
AMOUNTS = (150, 2500)
#: The polygons per batch the tests set: the field holds many more rings.
BATCH = 16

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


def _shifted(rings, dx, dy):
    return [[(x + dx, y + dy) for x, y in ring] for ring in rings]


#: One cell's shapes per kind, all within 60,000 x 60,000 of its origin.
_KINDS = (
    _comb(0, 0, 30000, 12000, 160, 3000, 400),
    _mesh(0, 0, 40000, 300, 4000) + [_rect(15000, 15000, 27000, 27000)],
    [_rect(0, 0, 30000, 30000), _rect(14000, 14000, 16000, 16000)[::-1],
     _rect(400, 400, 600, 29000)[::-1]],
    [[(0, 0), (30000, 0), (30000, 11000), (11000, 11000), (11000, 30000), (0, 30000)]]
    + [_rect(34000 + 400 * k, 0, 34160 + 400 * k, 30000) for k in range(20)],  # loop-ok: fixture
    [_rect(0, 0, 12000, 12000), _rect(20000, 0, 21000, 9000), _rect(30000, 0, 50000, 300),
     _rect(0, 20000, 300, 50000)],
)
_OCTAGONS = [_octagon(30000, 30000, 15000), _octagon(10000, 50000, 6000)]


def _field(sloped, cols=6, rows=5):
    """A field of cells, each a kind of shape, apart from each other; with
    ``sloped`` every fifth cell is a pair of octagons instead."""
    rings = []
    for i in range(cols):  # loop-ok: fixture
        for j in range(rows):  # loop-ok: fixture
            kind = (i + 2 * j) % 5
            cell = _OCTAGONS if sloped and kind == 4 else _KINDS[kind]
            rings += _shifted(cell, 80000 * i, 80000 * j)
    return rings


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


def _rows(region):
    """A region's rows as a sorted list of vertex cycles, each started at its
    smallest vertex, for an exact compare."""
    x, y, sizes = region.rings()
    rows, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        ring = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        first = ring.index(min(ring))
        rows.append(tuple(ring[first:] + ring[:first]))
        at += n
    return sorted(rows)


def _sized(region, d, mode):
    """``region.sized(d, d, mode)``, asserted answered."""
    out, refusal = region.sized(d, d, MODES.index(mode))
    assert refusal == 0
    return out


@pytest.fixture
def batch():
    """Sets the batch for the test's duration and restores it after."""
    before = _kernel._shrink_batch(BATCH)  # pylint: disable=protected-access
    yield _kernel._shrink_batch  # pylint: disable=protected-access
    _kernel._shrink_batch(before)  # pylint: disable=protected-access


def test_the_field_is_larger_than_the_batch():
    """The fixture's premise: well over BATCH rings, and polygons."""
    region = _region(_field(True))
    assert region.count() > 8 * BATCH


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("amount", AMOUNTS)
@pytest.mark.parametrize("sloped", (False, True), ids=("rectilinear", "with_octagons"))
def test_batched_and_whole_answers_are_the_same(sloped, amount, mode, batch):
    """In batches of BATCH polygons and at once (batch 0) the shrink gives
    the same rows, and so does the opening after it."""
    rings = _field(sloped)
    batched = _sized(_region(rings), -amount, mode)
    batched_opened = _sized(batched, amount, mode)
    batch(0)
    whole = _sized(_region(rings), -amount, mode)
    whole_opened = _sized(whole, amount, mode)
    assert _rows(batched) == _rows(whole)
    assert batched.exact_area() == whole.exact_area()
    assert _rows(batched_opened) == _rows(whole_opened)


@pytest.mark.parametrize("mode", ("square_limit", "diamond_limit"))
def test_a_batch_of_one_polygon_keeps_its_holes_with_it(mode, batch):
    """Every polygon on its own: a mesh's holes travel with its hull, and
    the rows are the whole answer's."""
    rings = _field(False)
    batch(1)
    alone = _sized(_region(rings), -150, mode)
    batch(0)
    whole = _sized(_region(rings), -150, mode)
    assert _rows(alone) == _rows(whole)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("amount", AMOUNTS)
def test_a_batched_rectilinear_shrink_is_klayouts_exactly(amount, mode, batch):
    rings = _field(False)
    shrunk = _sized(_region(rings), -amount, mode)
    theirs = _klayout_region(rings).sized(-amount, -amount, MODES.index(mode))
    assert _as_klayout(shrunk).count() == theirs.count()
    assert (_as_klayout(shrunk).merged() ^ theirs).is_empty()


@pytest.mark.parametrize("mode", ("square_limit", "acute_limit", "no_limit"))
@pytest.mark.parametrize("amount", AMOUNTS)
def test_a_batched_shrink_beside_octagons_is_klayouts_within_a_dbu(amount, mode, batch):
    rings = _field(True)
    shrunk = _sized(_region(rings), -amount, mode)
    theirs = _klayout_region(rings).sized(-amount, -amount, MODES.index(mode))
    assert (_as_klayout(shrunk).merged() ^ theirs).sized(-1).is_empty()


def test_a_batched_shrink_that_removes_everything_is_empty(batch):
    """A shrink past every polygon's half width answers nothing, batched."""
    taken = _kernel._batched_shrinks_taken  # pylint: disable=protected-access
    before = taken()
    gone = _sized(_region(_field(True)), -40000, "square_limit")
    assert gone.count() == 0
    assert taken() == before + 1


def test_the_batched_path_is_taken_where_it_applies(batch):
    """Counted: a shrink of a field of more polygons than the batch; not a
    growth, not a field within the batch (polygons, not rings: a mesh's
    holes travel with it), not with the batch 0."""
    taken = _kernel._batched_shrinks_taken  # pylint: disable=protected-access
    rings = _field(True)
    field = _region(rings)
    hulls = field.count()  # polygons, as KLayout counts them
    assert BATCH < hulls == _klayout_region(rings).count()
    before = taken()
    _sized(field, -150, "square_limit")
    assert taken() == before + 1
    _sized(field, 150, "square_limit")
    assert taken() == before + 1
    small = _region(_KINDS[0])
    assert small.count() <= BATCH
    _sized(small, -150, "square_limit")
    assert taken() == before + 1
    batch(0)
    _sized(field, -150, "square_limit")
    assert taken() == before + 1
    batch(hulls)
    _sized(field, -150, "square_limit")
    assert taken() == before + 1
    batch(hulls - 1)
    _sized(field, -150, "square_limit")
    assert taken() == before + 2


def test_the_default_batch_is_a_quarter_million_polygons():
    """The setting as the product ships it: 2**18 polygons."""
    before = _kernel._shrink_batch(0)  # pylint: disable=protected-access
    try:
        assert before == 1 << 18
    finally:
        _kernel._shrink_batch(before)  # pylint: disable=protected-access
