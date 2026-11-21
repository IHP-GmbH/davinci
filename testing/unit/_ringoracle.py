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
"""Set equality of two merged answers as multisets of CANONICAL rings.

Two merges of the same point set may write a polygon differently: another
start vertex, the other way round, a collinear vertex more or less (a
polygon unioned alone against one unioned inside a larger input). A ring is
therefore reduced first -- collinear and spike vertices dropped to a
fixpoint, turned to positive signed area, started at its smallest (y, x)
vertex -- and hashed with its vertex positions (a 64-bit mix per vertex,
XOR-folded per ring). Two answers are equal when their hash multisets are;
:func:`compare_hashes` counts the rings each side has that the other lacks,
so a difference is bounded to a ring class, not just a count.

:func:`canonical_polygon_hashes` hashes POLYGONS instead -- a hull's ring and
the multiset of its holes' -- so a hole filed under another hull, which
leaves the ring multiset as it was, is a difference too.
"""

import numpy as np

_HALF = np.int64(1) << np.int64(31)


def _first_index(sizes):
    """Exclusive prefix sum: the first vertex of each ring, plus the total."""
    out = np.empty(sizes.size + 1, dtype=np.int64)
    out[0] = 0
    np.cumsum(sizes, out=out[1:])
    return out


def _mix64(v):
    """A 64-bit mixer (splitmix finaliser) over a uint64 array."""
    v = v.copy()
    v ^= v >> np.uint64(30)
    v *= np.uint64(0xBF58476D1CE4E5B9)
    v ^= v >> np.uint64(27)
    v *= np.uint64(0x94D049BB133111EB)
    v ^= v >> np.uint64(31)
    return v


def _hash_chunk(x, y, sizes):
    """The canonical hash of every ring of one chunk of whole rings.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices (any integer width).
    sizes : numpy.ndarray
        Vertices per ring.

    Returns
    -------
    numpy.ndarray
        uint64, one per ring that keeps three vertices or more.
    """
    x = x.astype(np.int64, copy=False)
    y = y.astype(np.int64, copy=False)
    sizes = sizes.astype(np.int64, copy=False)
    while True:  # loop-ok: reduction to a fixpoint
        n = sizes.size
        starts = _first_index(sizes)[:-1]
        rid = np.repeat(np.arange(n, dtype=np.int64), sizes)
        pos = np.arange(x.size, dtype=np.int64) - starts[rid]
        sz = sizes[rid]
        prev = starts[rid] + (pos - 1) % sz
        nxt = starts[rid] + (pos + 1) % sz
        cross = (x - x[prev]) * (y[nxt] - y) - (y - y[prev]) * (x[nxt] - x)
        keep = cross != 0
        if keep.all():
            break
        new_sizes = np.bincount(rid[keep], minlength=n).astype(np.int64)
        alive = new_sizes >= 3
        keep &= alive[rid]
        x, y = x[keep], y[keep]
        sizes = new_sizes[alive]
        if sizes.size == 0:
            return np.zeros(0, dtype=np.uint64)
    # every ring turned to a positive signed area
    area2 = np.add.reduceat(x * y[nxt] - x[nxt] * y, starts)
    newpos = np.where((area2 < 0)[rid], sz - 1 - pos, pos)
    order = starts[rid] + newpos
    x2 = np.empty_like(x)
    y2 = np.empty_like(y)
    x2[order] = x
    y2[order] = y
    # started at the smallest (y, x) vertex
    key = ((y2 + _HALF).astype(np.uint64) << np.uint64(32)) | (x2 + _HALF).astype(np.uint64)
    at_min = np.flatnonzero(key == np.minimum.reduceat(key, starts)[rid])
    _ring, first_hit = np.unique(rid[at_min], return_index=True)
    shift = pos[at_min[first_hit]]
    order = starts[rid] + (pos - shift[rid]) % sz
    x3 = np.empty_like(x)
    y3 = np.empty_like(y)
    x3[order] = x2
    y3[order] = y2
    h = _mix64((x3 + _HALF).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
               ^ (y3 + _HALF).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
               ^ pos.astype(np.uint64) * np.uint64(0x165667B19E3779F9))
    return np.bitwise_xor.reduceat(h, starts) ^ _mix64(sizes.astype(np.uint64) + np.uint64(0x1234567))


def canonical_hashes(x, y, sizes, chunk_vertices=6_000_000):
    """The sorted canonical hashes of a ring stream.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices.
    sizes : numpy.ndarray
        Vertices per ring.
    chunk_vertices : int, optional
        Rings are hashed in chunks of about this many vertices (memory stays
        bounded on a large answer).

    Returns
    -------
    numpy.ndarray
        uint64, sorted.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    sizes = np.asarray(sizes, dtype=np.int64)
    first = _first_index(sizes)
    out = []
    r0 = 0
    while r0 < sizes.size:  # loop-ok: chunks
        v0 = first[r0]
        r1 = int(np.searchsorted(first, v0 + chunk_vertices, side="right")) - 1
        r1 = min(max(r1, r0 + 1), sizes.size)
        out.append(_hash_chunk(x[v0:first[r1]], y[v0:first[r1]], sizes[r0:r1]))
        r0 = r1
    if not out:
        return np.zeros(0, dtype=np.uint64)
    return np.sort(np.concatenate(out))


def _ring_hashes_in_order(x, y, sizes, first, chunk_vertices):
    """The canonical hash of every ring, in stream order (not sorted)."""
    out = []
    r0 = 0
    while r0 < sizes.size:  # loop-ok: chunks
        v0 = first[r0]
        r1 = int(np.searchsorted(first, v0 + chunk_vertices, side="right")) - 1
        r1 = min(max(r1, r0 + 1), sizes.size)
        h = _hash_chunk(x[v0:first[r1]], y[v0:first[r1]], sizes[r0:r1])
        assert h.size == r1 - r0, "a ring of a merged answer reduced below three vertices"
        out.append(h)
        r0 = r1
    return np.concatenate(out) if out else np.zeros(0, dtype=np.uint64)


def _signed_areas(x, y, sizes, first):
    """Twice each ring's signed area as written, from its first vertex (int64)."""
    rid = np.repeat(np.arange(sizes.size, dtype=np.int64), sizes)
    starts = first[:-1]
    nxt = starts[rid] + (np.arange(x.size, dtype=np.int64) - starts[rid] + 1) % sizes[rid]
    dx = x.astype(np.int64) - x.astype(np.int64)[starts][rid]
    dy = y.astype(np.int64) - y.astype(np.int64)[starts][rid]
    return np.add.reduceat(dx * dy[nxt] - dx[nxt] * dy, starts)


def canonical_polygon_hashes(x, y, sizes, chunk_vertices=6_000_000):
    """The sorted canonical hashes of the POLYGONS of a hull-and-hole ring stream.

    A polygon is its hull's canonical ring and the multiset of its holes'
    (order-free), so two answers that hold the same rings with a hole filed
    under another hull differ here, where :func:`canonical_hashes` cannot see
    it.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices: each polygon's hull (clockwise, negative area as
        written) followed by its holes (counter-clockwise).
    sizes : numpy.ndarray
        Vertices per ring.
    chunk_vertices : int, optional
        Rings are hashed in chunks of about this many vertices.

    Returns
    -------
    numpy.ndarray
        uint64, one per polygon, sorted.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    sizes = np.asarray(sizes, dtype=np.int64)
    if sizes.size == 0:
        return np.zeros(0, dtype=np.uint64)
    first = _first_index(sizes)
    ring = _ring_hashes_in_order(x, y, sizes, first, chunk_vertices)
    is_hull = _signed_areas(x, y, sizes, first) < 0
    assert is_hull[0], "a hole before any hull"
    polygon = np.cumsum(is_hull) - 1
    holes = np.zeros(int(is_hull.sum()), dtype=np.uint64)
    np.add.at(holes, polygon[~is_hull], _mix64(ring[~is_hull] ^ np.uint64(0x5851F42D4C957F2D)))
    return np.sort(_mix64(ring[is_hull] * np.uint64(0x9E3779B97F4A7C15) + holes))


def compare_hashes(ours, theirs):
    """The multiset difference of two hash arrays.

    Parameters
    ----------
    ours, theirs : numpy.ndarray
        uint64 hashes.

    Returns
    -------
    tuple of int
        ``(ours only, theirs only)``: rings one side has more often than the
        other. ``(0, 0)`` is set equality.
    """
    ua, ca = np.unique(ours, return_counts=True)
    ub, cb = np.unique(theirs, return_counts=True)
    every = np.union1d(ua, ub)
    count_a = np.zeros(every.size, dtype=np.int64)
    count_b = np.zeros(every.size, dtype=np.int64)
    count_a[np.searchsorted(every, ua)] = ca
    count_b[np.searchsorted(every, ub)] = cb
    d = count_a - count_b
    return int(np.clip(d, 0, None).sum()), int(np.clip(-d, 0, None).sum())
