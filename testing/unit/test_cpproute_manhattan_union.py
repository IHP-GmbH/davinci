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
"""The Manhattan union of a coalesced cluster answers exactly what Clipper2's union answers.

THE PATH (``bridge/manhattan_union.cpp``, taken where ``DAVINCI_GPU_ROUTE``
names ``union`` or the nets' device lane is open): a coalesced cluster of rectangles is unioned on the grid of
its distinct x and y values -- the rectangles counted over every cell, the
vertices where the union's boundary turns listed, walked into rings -- and
answered only where the CPU's own answer is canonical: one ring, or one ring
and one hole, with no ring touching another or itself at a point. Every other
cluster goes to Clipper2 as before.

HOW IT IS SHOWN, on the CPU: ``DAVINCI_LANE_UNION_HOST=1`` lists the corners
from a host raster instead of the device, so the walk, the canonical test and
the answer's form are held here against the span merge with the path off,
ring for ring and vertex for vertex, both as keyholed rings and as hulls with
their holes -- rails with pins, frames with one hole, frames with two holes,
rectangles kissing at a corner, and random clusters of every shape -- with the
coalescing threshold lowered so that small clusters are coalesced. The
counters show which clusters the path answered and which it gave back. The
device's own corners are held in ``testing/gpu/test_device_merges.py``.
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 8 << 16

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _rails(x, y, seed):
    """A rail of abutting pins with pins standing out: one ring."""
    rnd = np.random.default_rng(seed)
    rings, at = [], x
    for _ in range(40):  # loop-ok: fixture
        w = int(rnd.integers(1, 9)) * 100
        rings.append(_rect(at, y, at + w, y + 200))
        if rnd.random() < 0.3:
            rings.append(_rect(at + 20, y + 150, at + 80, y + 600))
        at += w
    return rings


def _frame(x, y, holes):
    """A frame of bars around ``holes`` windows side by side (a middle bar between them)."""
    rings = []
    width = 1600 * holes
    for k in range(16 * holes):  # loop-ok: fixture
        rings.append(_rect(x + 100 * k, y, x + 100 * k + 100, y + 100))
        rings.append(_rect(x + 100 * k, y + 1500, x + 100 * k + 100, y + 1600))
    for k in range(16):  # loop-ok: fixture
        for bar in range(holes + 1):  # loop-ok: fixture
            bx = x + min(1600 * bar, width - 100)
            rings.append(_rect(bx, y + 100 * k, bx + 100, y + 100 * k + 100))
    return rings


def _kissing(x, y):
    """Abutting boxes, then a staircase of boxes meeting corner to corner: a pinch."""
    rings = [_rect(x + 100 * k, y, x + 100 * k + 100, y + 100) for k in range(8)]  # loop-ok: fixture
    rings += [_rect(x + 800 + 100 * k, y + 100 + 100 * k, x + 900 + 100 * k, y + 200 + 100 * k)
              for k in range(6)]  # loop-ok: fixture
    return rings


def _random(x, y, seed):
    """Rectangles on a coarse lattice in a small window: holes, pinches, combs, everything."""
    rnd = np.random.default_rng(seed)
    rings = []
    for _ in range(int(rnd.integers(4, 48))):  # loop-ok: fixture
        x0, y0 = int(rnd.integers(0, 12)) * 50, int(rnd.integers(0, 12)) * 50
        w, h = int(rnd.integers(1, 6)) * 50, int(rnd.integers(1, 6)) * 50
        rings.append(_rect(x + x0, y + y0, x + x0 + w, y + y0 + h))
    return rings


def _scene(seed):
    """Clusters far apart, a third of the rings written clockwise."""
    rings = []
    for k in range(4):  # loop-ok: fixture
        rings += _rails(0, 5000 * k, seed + k)
    rings += _frame(100000, 0, 1) + _frame(100000, 5000, 2) + _frame(100000, 10000, 3)
    rings += _kissing(200000, 0)
    for k in range(60):  # loop-ok: fixture
        rings += _random(300000 + 2000 * (k % 10), 2000 * (k // 10), seed * 100 + k)
    return [r[::-1] if k % 3 == 0 else r for k, r in enumerate(rings)]  # loop-ok: fixture


def _stream(rings):
    """The product stream of ``rings`` (each reversed: product outers run clockwise)."""
    rings = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _merge(rings, monkeypatch, union):
    """The span merge's answer (keyholed rings, then hulls and holes), small clusters coalesced."""
    if union:
        monkeypatch.setenv("DAVINCI_GPU_ROUTE", "union")
        monkeypatch.setenv("DAVINCI_LANE_UNION_HOST", "1")
        monkeypatch.setenv("DAVINCI_LANE_UNION_MIN_BOXES", "1")
    else:
        # the path off: not named, and its threshold past every cluster (it is taken by default
        # wherever the nets' lane is open, which an earlier test in this process may have opened)
        monkeypatch.delenv("DAVINCI_GPU_ROUTE", raising=False)
        monkeypatch.setenv("DAVINCI_LANE_UNION_MIN_BOXES", "4294967296")
    before = _kernel._coalesced_cluster_rings(4)
    try:
        region = _kernel.Region.from_spans(KEY, *_stream(rings))
    finally:
        _kernel._coalesced_cluster_rings(before)
        monkeypatch.delenv("DAVINCI_GPU_ROUTE", raising=False)
    return [np.asarray(a) for a in (*region.rings(), *region.hull_and_hole_rings())]


def _counts():
    """The union path's answered and given-back clusters so far."""
    c = _kernel.lane_counters()
    return c["merge_union_calls"], c["merge_union_declined"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_the_union_path_answers_clipper2s_rings(seed, monkeypatch):
    rings = _scene(seed)
    answered0, declined0 = _counts()
    on = _merge(rings, monkeypatch, union=True)
    answered1, declined1 = _counts()
    off = _merge(rings, monkeypatch, union=False)
    assert _counts() == (answered1, declined1)  # the path off answers nothing
    for a, b in zip(on, off):  # loop-ok: the six columns
        assert a.dtype == b.dtype and np.array_equal(a, b)
    # the rails and the one-hole frame at least were answered; the frames of two and three
    # holes and the kissing staircase were given back
    assert answered1 - answered0 >= 5
    assert declined1 - declined0 >= 3


def test_only_a_canonical_union_is_answered(monkeypatch):
    for rings, answered in ((_frame(0, 0, 1), 1), (_frame(0, 0, 2), 0), (_kissing(0, 0), 0)):  # loop-ok: cases
        answered0, declined0 = _counts()
        on = _merge(rings, monkeypatch, union=True)
        answered1, declined1 = _counts()
        off = _merge(rings, monkeypatch, union=False)
        for a, b in zip(on, off):  # loop-ok: the six columns
            assert np.array_equal(a, b)
        assert (answered1 - answered0, declined1 - declined0) == (answered, 1 - answered)


def test_a_cluster_below_the_coalescing_threshold_never_reaches_the_path(monkeypatch):
    monkeypatch.setenv("DAVINCI_GPU_ROUTE", "union")
    monkeypatch.setenv("DAVINCI_LANE_UNION_HOST", "1")
    monkeypatch.setenv("DAVINCI_LANE_UNION_MIN_BOXES", "1")
    before = _counts()
    _kernel.Region.from_spans(KEY, *_stream(_frame(0, 0, 1)))  # 64 rings, under the default 256
    assert _counts() == before
