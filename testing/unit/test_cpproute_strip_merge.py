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
"""A giant cluster is merged in vertical strips with exact seams.

A power mesh ties a metal layer into a few clusters as wide as the chip,
and every union of such a cluster swept the whole width on one thread:
basilisk's Metal1 (36.6 M flat rings) took most of an hour. The span merge
(``Region.from_spans``) cuts a cluster of millions of rings into strips at
seam lines no sloped edge crosses, unions each strip on its own thread
intersected with the strip, and glues the strips' polygons along the
seams: a seam edge both sides cover is interior and dropped, the rest is
walked into loops, joined where material touches at a point.

Held here with the size lowered so that every cluster of a small scene goes
through the strips (``_kernel._strip_merge_rings``): the answer covers
EXACTLY what the one-cluster merge covers where edges cross only at grid
points (within a dbu where a sloped edge crosses another: each union
rounds that crossing in its own scanbeams), with the same polygons and the
same holes -- on a mesh whose strips cut through polygons, holes spanning
seams, material touching at a point on a seam and across one, edges lying
on a seam, sloped edges near seams, rings in both windings and a ring that
crosses itself -- and within a dbu of KLayout 0.30.9's merge. A cluster whose
sloped edges leave fewer than four seams goes to the bands instead of one
union over a strip as wide as itself.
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


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c``."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _mesh(seed):
    """A mesh of crossing bars and satellites: boxes, octagons, sloped bars."""
    rnd = np.random.default_rng(seed)
    rings = []
    for k in range(16):  # loop-ok: fixture
        rings.append(_rect(0, k * 1000, 16000, k * 1000 + 200))
        rings.append(_rect(k * 1000, 0, k * 1000 + 200, 16000))
    for _ in range(500):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(0, 15500, 2))
        kind = rnd.random()
        if kind < 0.6:
            rings.append(_rect(x, y, x + int(rnd.integers(30, 600)), y + int(rnd.integers(30, 600))))
        elif kind < 0.8:
            rings.append(_octagon(x, y, int(rnd.integers(80, 300)), 50))
        else:
            # steep, so that seams survive between the bars' x ranges
            rings.append([(x, y), (x + 120, y), (x + 311, y + 591), (x + 191, y + 591)])
    return rings


def _frames():
    """Holes across seams: frames as four bars, a frame as one keyhole ring, nested."""
    rings = []
    for k in range(6):  # loop-ok: fixture
        x0, x1 = 100 + k * 50, 15900 - k * 50
        y0, y1 = 20000 + k * 1000, 20500 + k * 1000
        rings += [_rect(x0, y0, x1, y0 + 100), _rect(x0, y1 - 100, x1, y1),
                  _rect(x0, y0, x0 + 100, y1), _rect(x1 - 100, y0, x1, y1)]
    # one keyhole ring framing a hole 15 strips wide, an island inside it
    rings.append([(0, 30000), (16000, 30000), (16000, 34000), (0, 34000), (0, 30000),
                  (1000, 31000), (1000, 33000), (15000, 33000), (15000, 31000), (1000, 31000)])
    rings.append(_rect(7000, 31500, 9000, 32500))
    return rings


def _touches():
    """Material touching at points and along edges, at many x positions."""
    rings = []
    for k in range(40):  # loop-ok: fixture
        x = 400 * k + 37 * (k % 7)
        rings.append(_rect(x, 40000, x + 200, 40200))
        rings.append(_rect(x + 200, 40200, x + 400, 40400))      # corner to corner
        rings.append(_rect(x + 200, 40500, x + 400, 40700))
        rings.append(_rect(x, 40500, x + 200, 40600))            # abutting along an edge
        rings.append(_rect(x + 100, 40700, x + 300, 40900))      # a vertex on an edge
    # four bars kissing at their corners around an empty square
    rings += [_rect(5000, 42000, 6000, 42100), _rect(6000, 42100, 6100, 43100),
              _rect(5100, 43100, 6100, 43200), _rect(5000, 42100, 5100, 43200)]
    return rings


def _scene(seed):
    """Everything above, a third written clockwise, and a ring that crosses itself."""
    rings = _mesh(seed) + _frames() + _touches()
    rings.append([(9100, 9100), (9900, 9900), (9900, 9100), (9100, 9900)])  # a bow tie
    return [r[::-1] if k % 3 == 0 else r for k, r in enumerate(rings)]  # loop-ok: fixture


def _stream(rings, dtype=np.int64):
    """The product stream of ``rings`` (each reversed: product outers run clockwise)."""
    rings = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in rings for p in r], dtype=dtype)
    ys = np.array([p[1] for r in rings for p in r], dtype=dtype)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (keyholes, raw)."""
    x, y, sizes = region.rings()
    out = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.SimplePolygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


@pytest.fixture(name="strips")
def _strips():
    """Every cluster of two rings or more merged in strips, the size restored after."""
    before = _kernel._strip_merge_rings(2)
    yield
    _kernel._strip_merge_rings(before)


def _merge(rings, dtype=np.int64):
    return _kernel.Region.from_spans(KEY, *_stream(rings, dtype))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_strips_cover_what_one_union_covers(seed, dtype):
    rings = _scene(seed)
    whole = _merge(rings, dtype)
    before = _kernel._strip_merge_rings(2)
    cut_before = _kernel._strip_merges_cut()
    try:
        cut = _merge(rings, dtype)
        mesh_cut = _kernel._strip_merges_cut()
        _merge(_mesh(seed), dtype)
        assert _kernel._strip_merges_cut() == mesh_cut + 1, "the mesh is cut in strips"
    finally:
        _kernel._strip_merge_rings(before)
    assert mesh_cut > cut_before
    # Within a dbu where a sloped bar crosses a mesh edge: each union rounds
    # such a crossing inside its own scanbeams, and a strip's beams are not
    # the whole cluster's (seed 2: four slivers a dbu thin; both answers are
    # within a dbu of KLayout's, the strips' closer). Exact without them:
    assert ((_kl_of(cut) ^ _kl_of(whole)).sized(-1)).is_empty()
    manhattan = _frames() + _touches()
    before = _kernel._strip_merge_rings(2)
    try:
        manhattan_cut = _merge(manhattan, dtype)
    finally:
        _kernel._strip_merge_rings(before)
    assert (_kl_of(manhattan_cut) ^ _kl_of(_merge(manhattan, dtype))).is_empty()
    # The polygons are KLayout 0.30.9's: every merged polygon its own row.
    # (The one union has one polygon more on seed 1: a sloped bar touching
    # the mesh at a single point of a mesh edge stays apart there, where
    # KLayout -- and the strips, which cut that edge at the touching vertex
    # on a seam -- join it.)
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    assert cut.count() == raw.merged().count()
    assert abs(cut.count() - whole.count()) <= 1


@pytest.mark.parametrize("seed", [4, 5])
def test_the_strips_against_klayout(strips, seed):
    rings = _scene(seed)
    cut = _merge(rings)
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    reference = raw.merged()
    assert ((_kl_of(cut) ^ reference).sized(-1)).is_empty()
    # the four kissing bars: one polygon with one hole, as KLayout merges them
    window = kdb.Region(kdb.Box(4900, 41900, 6200, 43300))
    ours = _kl_of(cut) & window
    ours.merged_semantics = False
    kl_window = reference & window
    assert ours.count() == kl_window.count()


def _blocked():
    """One rhombus as wide as the cluster, bars across it: no x is free of a sloped edge."""
    rings = [[(0, 5000), (10000, 0), (20000, 5000), (10000, 10000)]]
    for x in range(2000, 18000, 500):  # loop-ok: fixture
        rings.append(_rect(x, 4000, x + 300, 6000))
    return rings


def test_a_cluster_whose_seams_are_all_blocked_goes_to_the_bands(strips):
    """Fewer than four seams survive the sloped edges: the bands merge the cluster, not one strip."""
    rings = _blocked()
    cut_before = _kernel._strip_merges_cut()
    merged = _merge(rings)
    assert _kernel._strip_merges_cut() == cut_before, "no seam survives: no strip merge"
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    assert merged.count() == raw.merged().count() == 1
    assert ((_kl_of(merged) ^ raw.merged()).sized(-1)).is_empty()
    # the bands' answer is the one a size above the cluster gives (one union)
    _kernel._strip_merge_rings(1 << 15)
    try:
        assert (_kl_of(_merge(rings)) ^ _kl_of(merged)).is_empty()
    finally:
        _kernel._strip_merge_rings(2)
    # a Manhattan mesh keeps its seams and is cut
    bars = [_rect(0, k * 1000, 16000, k * 1000 + 200) for k in range(16)]  # loop-ok: fixture
    bars += [_rect(k * 1000, 0, k * 1000 + 200, 16000) for k in range(16)]  # loop-ok: fixture
    _merge(bars)
    assert _kernel._strip_merges_cut() == cut_before + 1


def _lattice(x0):
    """A 3 x 3 diagonal lattice of 100 dbu squares kissing at their corners, from ``x0``.

    Merged it is one polygon with four holes, each touching two others at a
    corner.
    """
    return [_rect(x0 + 100 * (i + j), 100 * (i - j), x0 + 100 * (i + j) + 100, 100 * (i - j) + 100)
            for i in range(3) for j in range(3)]  # loop-ok: fixture


def _parts_with_holes():
    """Polygons with holes, unmerged, as a split ``-`` answer holds its pieces.

    Thirty lattices in a row, each merged alone (one hull, four holes), each
    overlapping the next by one square, so that the row is one cluster of
    150 rings when exported hull by hull and hole by hole; joined, never
    merged together.

    Returns
    -------
    tuple
        ``(parts, reference)``: the flat-engine region and KLayout 0.30.9's
        merge of every square.
    """
    raw = kdb.Region()
    parts = None
    for k in range(30):  # loop-ok: fixture
        squares = _lattice(400 * k)
        for r in squares:  # loop-ok: test oracle
            raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
        one = _kernel.Region.from_rings(KEY, *_stream(squares), merge=True)
        parts = one if parts is None else parts.boolean(one, "join")
    return parts, raw.merged()


@pytest.mark.parametrize("merge", ["clusters", "bands", "strips"])
def test_a_polygons_holes_merge_with_its_hull(merge):
    """Hulls and holes as rings of their own: one union, the bands and the strips keep every hole.

    A band holding a hole without its hull would union it to material of
    its own and give its hull back filled, so the bands (seven rings each
    here, over groups of five) move their cuts to a polygon's start; a
    strip takes every ring its x range meets, and a hole's box lies in its
    hull's.
    """
    parts, reference = _parts_with_holes()
    x, y, sizes = parts.hull_and_hole_rings()
    assert len(sizes) == 30 * 5 and sizes.tolist()[1:5] == [4, 4, 4, 4], "a hull, then its four holes"
    counts_before = _kernel._band_merge_counts()
    if merge == "bands":
        restore = _kernel._band_merge_rings(2, 7)
    elif merge == "strips":
        restore = _kernel._strip_merge_rings(2)
    try:
        merged = _kernel.Region.from_spans(KEY, x, y, sizes, clockwise=True)
    finally:
        if merge == "bands":
            _kernel._band_merge_rings(*restore)
        elif merge == "strips":
            _kernel._strip_merge_rings(restore)
    merges, cuts_moved = (now - was for now, was in zip(_kernel._band_merge_counts(), counts_before))
    if merge == "bands":
        assert merges == 1 and cuts_moved > 0, "the bands ran, cuts moved to a polygon's start"
    assert reference.area() == 30 * 90000 - 29 * 10000
    assert (_kl_of(merged) ^ reference).is_empty(), (merged.area(), reference.area())
    assert merged.count() == reference.count()


def test_a_band_size_is_restored():
    before = _kernel._band_merge_rings(2, 7)
    assert _kernel._band_merge_rings(*before) == (2, 7)
    assert _kernel._band_merge_rings(*before) == before == (131072, 16384)
    with pytest.raises(ValueError):
        _kernel._band_merge_rings(1, 7)
    with pytest.raises(ValueError):
        _kernel._band_merge_rings(2, 0)


def test_a_cluster_below_the_size_is_not_cut():
    rings = _scene(6)
    assert _kernel._strip_merge_rings(1 << 15) == 1 << 15
    assert _kernel._strip_merge_rings(1 << 15) == 1 << 15
    with pytest.raises(ValueError):
        _kernel._strip_merge_rings(1)
    whole = _merge(rings)
    assert whole.count() > 0
