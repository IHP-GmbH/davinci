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
"""The merge's ring clustering takes a thread team only for large inputs, and answers the same either way.

Every merge and every split boolean first clusters its rings by touching
boxes. Below 2,048 boxes the clustering runs on the calling thread: a thread
team per pass cost several times the work of a small merge (a 16-ring merge
took 183 us at 12 threads against 31 us on one). The answers on both sides of
that line, at one and at twelve threads, are the same path for path and cover
what KLayout 0.30.9's merge covers.
"""

import time

import klayout.db as kdb
import numpy as np
import pytest

from davinci import _kernel

KEY = 8 << 16


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a clockwise ring (the product's outers)."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _rings(count):
    """`count` boxes: chains of eleven overlapping or abutting boxes, then isolated ones, interleaved."""
    rings = []
    for k in range(count):  # loop-ok: fixture
        chain, step = divmod(k, 11)
        x0 = chain * 2000 + step * (90 if step % 2 else 100)
        y0 = (chain % 37) * 500
        rings.append(_rect(x0, y0, x0 + 100, y0 + 60))
    order = np.random.default_rng(3).permutation(count)
    return [rings[i] for i in order]  # loop-ok: fixture


def _stream(rings, dtype):
    """Product ring stream columns of `rings` at `dtype`."""
    x = np.array([p[0] for r in rings for p in r], dtype=dtype)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=dtype)  # loop-ok: fixture
    return x, y, np.full(len(rings), 4, dtype=np.int64)


def _paths(region):
    """A region's every hull and hole as it holds them."""
    x, y, sizes = region.hull_and_hole_rings()
    return x.tolist(), y.tolist(), sizes.tolist()


def _merge(rings, dtype, threads):
    """The merged region of `rings` at `threads` threads, the thread setting restored after."""
    before = _kernel.max_threads()
    _kernel.set_threads(threads)
    try:
        return _kernel.Region.from_spans(KEY, *_stream(rings, dtype), clockwise=True)
    finally:
        _kernel.set_threads(before)


@pytest.mark.parametrize("dtype", (np.int32, np.int64))
@pytest.mark.parametrize("count", (16, 2047, 2048, 2049, 4500))
def test_cluster_answer_is_the_same_on_both_sides_of_the_team_line(count, dtype):
    """One thread and twelve give the same paths; both cover exactly what KLayout's merge covers."""
    rings = _rings(count)
    alone, team = _merge(rings, dtype, 1), _merge(rings, dtype, 12)
    assert _paths(team) == _paths(alone)
    raw = kdb.Region()
    for ring in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    reference = raw.merged()
    x, y, sizes = team.rings()
    got = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        got.insert(kdb.SimplePolygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    assert (got ^ reference).is_empty()
    assert team.count() == reference.count()


def _holed(count):
    """`count` disjoint boxes, each with a square hole cut in from its bottom edge (one keyholed ring)."""
    rings = []
    for k in range(count):  # loop-ok: fixture
        x0, y0 = (k % 97) * 300, (k // 97) * 300
        rings.append([(x0, y0), (x0, y0 + 200), (x0 + 200, y0 + 200), (x0 + 200, y0), (x0 + 50, y0),
                      (x0 + 50, y0 + 50), (x0 + 150, y0 + 50), (x0 + 150, y0 + 150), (x0 + 50, y0 + 150),
                      (x0 + 50, y0)])
    return rings


def _streamed(rings, threads):
    """The merged region's ring stream at `threads` threads (the thread setting restored after)."""
    before = _kernel.max_threads()
    _kernel.set_threads(threads)
    try:
        x, y, sizes = _stream(rings, np.int64)
        sizes = np.array([len(r) for r in rings], dtype=np.int64)  # loop-ok: fixture
        region = _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)
        return tuple(column.tolist() for column in region.rings())  # loop-ok: three columns
    finally:
        _kernel.set_threads(before)


@pytest.mark.parametrize("count", (8, 2040, 2060, 3000))
def test_ring_stream_is_the_same_on_both_sides_of_the_team_line(count):
    """Holed regions below and above 16,384 held vertices (eight a polygon) stream the same bytes at one and
    twelve threads, one keyholed ring a polygon."""
    rings = _holed(count)
    alone = _streamed(rings, 1)
    assert _streamed(rings, 12) == alone
    assert len(alone[2]) == count


@pytest.mark.performance
def test_small_merges_do_not_pay_a_thread_team():
    """A 16-ring merge at twelve threads costs at most three times its one-thread time (it was over six)."""
    x, y, sizes = _stream(_rings(16), np.int64)

    def per_merge(threads):
        before = _kernel.max_threads()
        _kernel.set_threads(threads)
        try:
            best = float("inf")
            for _ in range(3):  # loop-ok: three timing rounds
                start = time.perf_counter()
                for _ in range(2000):  # loop-ok: the measured repeats
                    _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)
                best = min(best, (time.perf_counter() - start) / 2000)
            return best
        finally:
            _kernel.set_threads(before)

    assert per_merge(12) <= 3 * per_merge(1)
