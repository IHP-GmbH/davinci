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
"""A cluster of rectangles is coalesced before its union.

The rails of a standard-cell row are thousands of pin rectangles of one
height, each abutting the next, and one union of them cost far more than
its size: on basilisk, Metal1 pin's merge took 128 s on 12 threads, all of
it in 1,166 such clusters. The span merge (``Region.from_spans``) now joins
the rectangles of a cluster of 256 rings or more, every one a rectangle,
into fewer rectangles of the same union (same y range joined along x, same
x range along y), unions those, and starts each ring of the answer at its
lowest, then leftmost vertex.

Held here with the size lowered to 16, so that a small scene's clusters are
coalesced, against the members' own union
(``_kernel._coalesced_cluster_rings`` raised past every cluster): the same
polygons, ring for ring and vertex for vertex up to the start vertex --
rails, mirrored rows sharing a rail, rails with pins standing out, stacked
columns, a frame of many bars around a hole, rectangles kissing at a
corner, both windings, and a cluster with one octagon, which is unioned as
it is -- and the same merge as KLayout 0.30.9's.
"""

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _rails(seed):
    """Rows of abutting cells: a rail pin per cell, rows mirrored in pairs, pins standing out."""
    rnd = np.random.default_rng(seed)
    rings = []
    for row in range(12):  # loop-ok: fixture
        y = row * 2000
        x = 0
        for _ in range(60):  # loop-ok: fixture
            w = int(rnd.integers(1, 9)) * 100
            rings.append(_rect(x, y, x + w, y + 200))           # the rail, abutting the last cell's
            if row % 2:
                rings.append(_rect(x, y - 200, x + w, y))       # the mirrored row's rail, touching
            if rnd.random() < 0.2:
                rings.append(_rect(x + 20, y + 150, x + 80, y + 600))  # a pin standing out of the rail
            x += w
        rings.append(_rect(x - 300, y, x + 50, y + 200))        # an overlap at the row's end
    return rings


def _columns():
    """Stacked boxes of one width, touching and overlapping in y, and a staircase."""
    rings = []
    for k in range(20):  # loop-ok: fixture
        rings.append(_rect(30000, 100 * k, 30200, 100 * k + 100))
        rings.append(_rect(30500, 90 * k, 30700, 90 * k + 100))
        rings.append(_rect(31000 + 50 * k, 100 * k, 31100 + 50 * k, 100 * k + 100))  # corner to corner
    return rings


def _frame():
    """A frame of 64 bars around a hole, and an island of 16 boxes in the hole."""
    rings = []
    for k in range(16):  # loop-ok: fixture
        rings.append(_rect(40000 + 100 * k, 0, 40100 + 100 * k, 100))
        rings.append(_rect(40000 + 100 * k, 1500, 40100 + 100 * k, 1600))
        rings.append(_rect(40000, 100 * k, 40100, 100 * k + 100))
        rings.append(_rect(41500, 100 * k, 41600, 100 * k + 100))
    for k in range(16):  # loop-ok: fixture
        rings.append(_rect(40400 + 50 * k, 700, 40450 + 50 * k, 900))
    return rings


def _with_an_octagon():
    """Twenty abutting boxes and one octagon over them: not every member is a rectangle."""
    rings = [_rect(50000 + 100 * k, 0, 50100 + 100 * k, 100) for k in range(20)]  # loop-ok: fixture
    rings.append([(50500, -50), (50600, -50), (50650, 0), (50650, 100), (50600, 150), (50500, 150),
                  (50450, 100), (50450, 0)])
    return rings


def _scene(seed):
    """Everything above, a third of the rings written clockwise."""
    rings = _rails(seed) + _columns() + _frame() + _with_an_octagon()
    return [r[::-1] if k % 3 == 0 else r for k, r in enumerate(rings)]  # loop-ok: fixture


def _stream(rings):
    """The product stream of ``rings`` (each reversed: product outers run clockwise)."""
    rings = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _merge(rings, coalesce_from):
    """The span merge's rings, coalescing from ``coalesce_from`` members."""
    before = _kernel._coalesced_cluster_rings(coalesce_from)
    try:
        region = _kernel.Region.from_spans(KEY, *_stream(rings))
    finally:
        _kernel._coalesced_cluster_rings(before)
    x, y, sizes = region.rings()
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.append(list(zip(x[at:at + n].tolist(), y[at:at + n].tolist())))
        at += n
    return out


def _turned(ring):
    """A ring started at its lowest, then leftmost vertex: the cycle alone."""
    k = min(range(len(ring)), key=lambda i: (ring[i][1], ring[i][0]))
    return ring[k:] + ring[:k]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_coalescing_answers_the_members_own_union(seed):
    rings = _scene(seed)
    coalesced = _merge(rings, 16)
    members = _merge(rings, 0xFFFFFFFF)
    assert len(coalesced) == len(members)
    assert [_turned(r) for r in coalesced] == [_turned(r) for r in members]
    # some clusters were coalesced: the rails, the columns, the frame
    assert len(coalesced) < len(rings) / 10


@pytest.mark.parametrize("seed", [4, 5])
def test_coalescing_against_klayout(seed):
    rings = _scene(seed)
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    reference = raw.merged()
    ours = kdb.Region()
    for r in _merge(rings, 16):  # loop-ok: test oracle
        ours.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    assert (ours ^ reference).is_empty()
    assert ours.count() == reference.count()
    # the frame keeps its hole and its island
    window = kdb.Region(kdb.Box(39900, -100, 41700, 1700))
    assert (reference & window).count() == 2
    assert (reference & window).area() == 16 * 4 * 100 * 100 - 4 * 100 * 100 + 16 * 50 * 200


def test_a_coalescing_size_is_restored():
    before = _kernel._coalesced_cluster_rings(2)
    assert _kernel._coalesced_cluster_rings(before) == 2
    assert before == 256
    with pytest.raises(ValueError):
        _kernel._coalesced_cluster_rings(1)
