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
"""The span merge's schedule decides which thread answers a cluster, never the answer.

``Region.from_spans`` merges a ring stream cluster by cluster. A giant
cluster is cut into bands across the threads, and the one union of the
bands' answers (its last pass) runs beside the other clusters; clusters of
a thousand rings or more are handed one at a time to the first threads,
under a budget of input vertices running at once, the rest in chunks to
every thread. Held here on
a scene with two banded giants (the band size lowered,
``_kernel._band_merge_rings``), clusters past a thousand rings, a cluster
one ring covers, and thousands of small ones: the merged region is the same
path for path -- every hull and hole, in order -- at one, two, four and
twelve threads, under budgets that make the large unions wait and with the
large unions on one, two, four or eight of the threads, and covers
exactly what KLayout 0.30.9's merge covers.
"""

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel

KEY = 8 << 16

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices, clockwise (the product's outers)."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _scene():
    """Rings of every cluster size the schedule tells apart, in a shuffled order."""
    rnd = np.random.default_rng(7)
    rings = []
    for g in range(2):  # loop-ok: fixture; two giants of 1,402 rings, a comb each
        x0 = g * 400000
        for k in range(700):  # loop-ok: fixture; a tooth, and a bar over it into the next tooth
            rings.append(_rect(x0 + k * 300, 0, x0 + k * 300 + 120, 20000))
            rings.append(_rect(x0 + k * 300, 19900 + (k % 7) * 10, x0 + k * 300 + 400, 20100 + (k % 7) * 10))
        rings.append(_rect(x0, -400, x0 + 210200, -200))
        rings.append(_rect(x0, -250, x0 + 120, 0))
    for c in range(3):  # loop-ok: fixture; chains past a thousand rings, below the bands
        y0 = 40000 + c * 2000
        for k in range(1100):  # loop-ok: fixture
            rings.append(_rect(k * 100, y0 + (k % 3) * 10, k * 100 + 130, y0 + 300 + (k % 5) * 10))
    for k in range(40):  # loop-ok: fixture; a cluster one ring covers
        rings.append(_rect(900000 + k * 10, 60000, 900000 + k * 10 + 50, 60050))
    rings.append(_rect(899990, 59990, 900500, 60100))
    for _ in range(3000):  # loop-ok: fixture; small clusters and lone rings
        x, y = (int(v) for v in rnd.integers(0, 4_000_000, 2))
        y += 100000  # above every comb and chain
        w, h = (int(v) for v in rnd.integers(20, 200, 2))
        rings.append(_rect(x, y, x + w, y + h))
        if rnd.random() < 0.6:
            rings.append(_rect(x + w // 2, y + h // 2, x + w + 40, y + h + 30))
    order = rnd.permutation(len(rings))
    return [rings[k] for k in order]


def _stream(rings):
    """The scene as int32 columns and int64 sizes."""
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _paths(region):
    """A region's every hull and hole as it holds them, as one tuple of lists."""
    x, y, sizes = region.hull_and_hole_rings()
    return x.tolist(), y.tolist(), sizes.tolist()


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (keyholes)."""
    x, y, sizes = region.rings()
    out = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.SimplePolygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


@pytest.fixture(name="banded")
def _banded():
    """Clusters of 1,200 rings or more (the two combs) in bands of 64 rings, the sizes restored after."""
    before = _kernel._band_merge_rings(1200, 64)
    yield
    _kernel._band_merge_rings(*before)


def test_the_answer_does_not_depend_on_the_thread_count(banded):
    rings = _scene()
    stream = _stream(rings)
    threads_before = _kernel.max_threads()
    merges_before = _kernel._band_merge_counts()[0]
    answers = {}
    try:
        for threads in (1, 2, 4, 12):  # loop-ok: four thread counts
            _kernel.set_threads(threads)
            answers[threads] = _paths(_kernel.Region.from_spans(KEY, *stream, clockwise=True))
    finally:
        _kernel.set_threads(threads_before)
    assert _kernel._band_merge_counts()[0] - merges_before == 2 * 4, "two giants banded per merge"
    for threads in (2, 4, 12):  # loop-ok: three comparisons
        assert answers[threads] == answers[1], f"{threads} threads"


@pytest.mark.parametrize("budget", [1, 6000, 12000])
def test_the_answer_does_not_depend_on_the_vertex_budget(banded, budget):
    """The large unions waiting for room (1: one at a time; 6,000 and 12,000: one or two chains, or a
    giant's last pass, beside each other) answer path for path what the default budget answers."""
    stream = _stream(_scene())
    threads_before = _kernel.max_threads()
    _kernel.set_threads(8)
    try:
        default = _paths(_kernel.Region.from_spans(KEY, *stream, clockwise=True))
        before = _kernel._large_union_vertex_budget(budget)
        try:
            tight = _paths(_kernel.Region.from_spans(KEY, *stream, clockwise=True))
        finally:
            assert _kernel._large_union_vertex_budget(before) == budget
    finally:
        _kernel.set_threads(threads_before)
    assert tight == default


@pytest.mark.parametrize("lanes", [1, 2, 8])
def test_the_answer_does_not_depend_on_the_large_union_threads(banded, lanes):
    """An explicit worker limit preserves the default answer, path for path."""
    stream = _stream(_scene())
    threads_before = _kernel.max_threads()
    _kernel.set_threads(8)
    try:
        default = _paths(_kernel.Region.from_spans(KEY, *stream, clockwise=True))
        before = _kernel._large_union_threads(lanes)
        try:
            other = _paths(_kernel.Region.from_spans(KEY, *stream, clockwise=True))
        finally:
            assert _kernel._large_union_threads(before) == lanes
    finally:
        _kernel.set_threads(threads_before)
    assert other == default


def test_the_answer_covers_what_klayout_covers(banded):
    rings = _scene()
    merged = _kernel.Region.from_spans(KEY, *_stream(rings), clockwise=True)
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    reference = raw.merged()
    assert (_kl_of(merged) ^ reference).is_empty()
    assert merged.count() == reference.count()


def _mixed_stream(dtype):
    """Mixed sizes, sloped overlaps, point touches and explicit hull/hole groups."""
    rings = _scene()
    for c in range(36):  # loop-ok: fixture; disjoint clusters with differing work
        y = 5_000_000 + c * 1000
        for k in range((3, 72, 288)[c % 3]):  # loop-ok: fixture
            x = k * 20
            rings.append([(x, y), (x + 3, y + 29), (x + 31, y + 27), (x + 28, y - 2)])
    for c in range(12):  # loop-ok: fixture; hull, hole, island, touching and overlapping rings
        x, y = c * 1000, 6_000_000
        rings += [_rect(x, y, x + 300, y + 300),
                  _rect(x + 50, y + 50, x + 250, y + 250)[::-1],
                  _rect(x + 100, y + 100, x + 200, y + 200),
                  _rect(x + 300, y + 300, x + 400, y + 400),
                  _rect(x + 350, y + 350, x + 450, y + 450)]
    y = 7_000_000
    rings.append([(0, y), (15000, y + 10000), (30000, y), (15000, y - 10000)])
    for k in range(1400):  # loop-ok: fixture; a giant with every possible seam blocked
        rings.append(_rect(k * 20, y - 10, k * 20 + 30, y + 10))
    x, y, sizes = _stream(rings)
    return x.astype(dtype), y.astype(dtype), sizes


def _row_bytes(region):
    """Both row exports, including winding, starting vertices and row order."""
    return tuple(a.tobytes() for a in region.hull_and_hole_rings() + region.rings())


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("route", ["clusters", "bands", "strips"])
def test_mixed_rows_are_byte_identical_across_the_team(dtype, route):
    """Scheduling and reusable engines preserve every exported byte."""
    stream = _mixed_stream(dtype)
    old_threads = _kernel.max_threads()
    old_bands = _kernel._band_merge_rings(1200 if route == "bands" else 131072, 64)
    old_strips = _kernel._strip_merge_rings(1200 if route == "strips" else 32768)
    try:
        answers = []
        for threads in (1, 2, 4, 12):  # loop-ok: thread-count equivalence
            _kernel.set_threads(threads)
            merged = _kernel.Region.from_spans(KEY, *stream, clockwise=True)
            answers.append((_row_bytes(merged), merged.count(), merged.area()))
        assert all(answer == answers[0] for answer in answers)
    finally:
        _kernel._strip_merge_rings(old_strips)
        _kernel._band_merge_rings(*old_bands)
        _kernel.set_threads(old_threads)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_empty_rows_are_byte_identical_across_the_team(dtype):
    """An empty stream has no work or topology to distribute."""
    old_threads = _kernel.max_threads()
    try:
        answers = []
        for threads in (1, 2, 4, 12):  # loop-ok: thread-count equivalence
            _kernel.set_threads(threads)
            merged = _kernel.Region.from_spans(
                KEY, np.array([], dtype=dtype), np.array([], dtype=dtype), np.array([], dtype=np.int64))
            assert merged.count() == 0
            answers.append(_row_bytes(merged))
        assert all(answer == answers[0] for answer in answers)
    finally:
        _kernel.set_threads(old_threads)
