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
"""The merges' device work answers the CPU's merges exactly, and the device did it.

THE TWO PIECES (``checks/lane/lane.hpp``, MergeWork), both exact, so both
taken by default wherever the nets' lane is open (the owner's migration
rule: an exact device path runs on the GPU even where it is not faster), and
where ``DAVINCI_GPU_ROUTE`` names them -- ``clusters``, ``union`` or
``merges`` for both:

``clusters``
    the box clusters every merge starts from, labelled on the device: each
    box gets the smallest index of its component of touching boxes, so the
    labels are the CPU's by construction;
``union``
    a coalesced cluster of rectangles unioned on its compressed grid on the
    device -- the corners of the union listed there, walked into rings on
    the host -- and answered only where the CPU's answer is canonical (one
    ring, or one ring and one hole, nothing touching at a point).

HOW IT IS SHOWN. The span merge (``Region.from_spans``) of a scene of rails,
frames of one, two and three holes, kissing corners and random clusters --
small clusters coalesced, the device thresholds lowered -- runs with each
piece alone, both, and nothing named, and then with neither piece: the rings,
and the hulls with their holes, must be the same arrays; the lane's counters
must show that the device labelled the boxes and answered the canonical
unions (and gave the others back), and that with nothing named both are
taken. The arm every other is held to raises both device thresholds past
every merge.
"""

import os

import numpy as np
import pytest

from davinci import _kernel

KEY = 8 << 16


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _frame(x, y, holes):
    """A frame of bars around ``holes`` windows side by side."""
    rings, width = [], 1600 * holes
    for k in range(16 * holes):  # loop-ok: fixture
        rings.append(_rect(x + 100 * k, y, x + 100 * k + 100, y + 100))
        rings.append(_rect(x + 100 * k, y + 1500, x + 100 * k + 100, y + 1600))
    for k in range(16):  # loop-ok: fixture
        for bar in range(holes + 1):  # loop-ok: fixture
            bx = x + min(1600 * bar, width - 100)
            rings.append(_rect(bx, y + 100 * k, bx + 100, y + 100 * k + 100))
    return rings


def _scene(seed, rows=8, windows=400):
    """Rails, frames, a kissing staircase and random clusters, a third written clockwise.

    ``rows`` rails and ``windows`` random windows; at most 2,048 rings in all (4 and 40) and the
    merge unions its clusters on one thread, so which clusters the device answers is fixed (on
    a team, a thread that finds the device busy unions its cluster on the CPU).
    """
    rnd = np.random.default_rng(seed)
    rings = []
    for row in range(rows):  # loop-ok: fixture
        at = 0
        for _ in range(60):  # loop-ok: fixture
            w = int(rnd.integers(1, 9)) * 100
            rings.append(_rect(at, 4000 * row, at + w, 4000 * row + 200))
            if rnd.random() < 0.3:
                rings.append(_rect(at + 20, 4000 * row + 150, at + 80, 4000 * row + 600))
            at += w
    for holes in (1, 2, 3):  # loop-ok: fixture
        rings += _frame(100000, 5000 * holes, holes)
    # a staircase of boxes meeting corner to corner: pinches
    rings += [_rect(200000 + 100 * k, 100 * k, 200100 + 100 * k, 100 * k + 100) for k in range(8)]  # loop-ok: fixture
    for k in range(windows):  # loop-ok: fixture
        x, y = 300000 + 2000 * (k % 20), 2000 * (k // 20)
        for _ in range(int(rnd.integers(4, 40))):  # loop-ok: fixture
            x0, y0 = int(rnd.integers(0, 12)) * 50, int(rnd.integers(0, 12)) * 50
            w, h = int(rnd.integers(1, 6)) * 50, int(rnd.integers(1, 6)) * 50
            rings.append(_rect(x + x0, y + y0, x + x0 + w, y + y0 + h))
    return [r[::-1] if k % 3 == 0 else r for k, r in enumerate(rings)]  # loop-ok: fixture


def _stream(rings):
    """The product stream of ``rings`` (each reversed: product outers run clockwise)."""
    rings = [r[::-1] for r in rings]
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


KEYS = ("merge_cluster_calls", "merge_cluster_boxes", "merge_union_calls", "merge_union_declined")


def _merge(stream, monkeypatch, named, device_clusters=True, device_union=True):
    """The span merge's answer and the lane's merge counts, with ``named`` added to the route.

    ``device_clusters`` (``device_union``) False raises the device's cluster (union) threshold
    past every merge: the CPU's clusters (unions); both False is the arm every other is held to.
    """
    route = os.environ.get("DAVINCI_GPU_ROUTE")
    monkeypatch.setenv("DAVINCI_GPU_ROUTE", ",".join(t for t in (route, named) if t) or "auto")
    monkeypatch.setenv("DAVINCI_LANE_MERGE_MIN_BOXES", "2" if device_clusters else "4294967296")
    monkeypatch.setenv("DAVINCI_LANE_UNION_MIN_BOXES", "1" if device_union else "4294967296")
    monkeypatch.delenv("DAVINCI_LANE_UNION_HOST", raising=False)
    coalesce = _kernel._coalesced_cluster_rings(4)
    before = _kernel.lane_counters()
    try:
        region = _kernel.Region.from_spans(KEY, *stream)
    finally:
        _kernel._coalesced_cluster_rings(coalesce)
        if route is None:
            monkeypatch.delenv("DAVINCI_GPU_ROUTE", raising=False)
        else:
            monkeypatch.setenv("DAVINCI_GPU_ROUTE", route)
    after = _kernel.lane_counters()
    answer = [np.asarray(a) for a in (*region.rings(), *region.hull_and_hole_rings())]
    return answer, {k: after[k] - before[k] for k in KEYS}


def _same(on, off):
    """Whether two answers are the same arrays, dtype and all."""
    return all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(on, off))  # loop-ok: six columns


@pytest.mark.parametrize("seed", [1, 2])
def test_the_device_clusters_answer_the_cpus_merge(on_the_gpu, monkeypatch, seed):
    assert on_the_gpu
    stream = _stream(_scene(seed))
    on, used = _merge(stream, monkeypatch, "clusters", device_union=False)
    off, idle = _merge(stream, monkeypatch, None, device_clusters=False, device_union=False)
    assert _same(on, off)
    assert used["merge_cluster_calls"] >= 1 and used["merge_cluster_boxes"] >= len(stream[2])
    assert used["merge_union_calls"] == 0 and idle == dict.fromkeys(KEYS, 0)


def test_auto_takes_both(on_the_gpu, monkeypatch):
    """Nothing named, the lane open: the clusters and the canonical unions on the device, the CPU's answer."""
    assert on_the_gpu
    stream = _stream(_scene(3, rows=4, windows=40))
    auto, used = _merge(stream, monkeypatch, None)  # the device thresholds lowered (2 boxes, 1 box)
    off, idle = _merge(stream, monkeypatch, None, device_clusters=False, device_union=False)
    assert _same(auto, off)
    assert used["merge_cluster_calls"] >= 1 and used["merge_union_calls"] >= 5
    assert idle == dict.fromkeys(KEYS, 0)


@pytest.mark.parametrize("seed", [1, 2])
def test_the_device_union_answers_the_cpus_merge(on_the_gpu, monkeypatch, seed):
    assert on_the_gpu
    stream = _stream(_scene(seed, rows=4, windows=40))
    assert len(stream[2]) <= 2048  # one thread: every coalesced cluster reaches the device
    on, used = _merge(stream, monkeypatch, "union", device_clusters=False)
    off, idle = _merge(stream, monkeypatch, None, device_clusters=False, device_union=False)
    assert _same(on, off)
    # the rails and the one-hole frame at least answered; the frames of two and three holes
    # and the kissing staircase given back
    assert used["merge_union_calls"] >= 5 and used["merge_union_declined"] >= 3
    assert used["merge_cluster_calls"] == 0 and idle == dict.fromkeys(KEYS, 0)


def test_both_named_at_once(on_the_gpu, monkeypatch):
    assert on_the_gpu
    stream = _stream(_scene(3, rows=4, windows=40))
    on, used = _merge(stream, monkeypatch, "merges")
    off, _ = _merge(stream, monkeypatch, None, device_clusters=False, device_union=False)
    assert _same(on, off)
    assert used["merge_cluster_calls"] >= 1 and used["merge_union_calls"] >= 5


@pytest.mark.parametrize("seed", [4, 5])
def test_a_team_shares_the_device_and_still_answers_the_cpus_merge(on_the_gpu, monkeypatch, seed):
    """Thousands of rings: the clusters are unioned on a team, each on the device when free."""
    assert on_the_gpu
    stream = _stream(_scene(seed))
    assert len(stream[2]) > 2048
    on, used = _merge(stream, monkeypatch, "merges")
    off, _ = _merge(stream, monkeypatch, None, device_clusters=False, device_union=False)
    assert _same(on, off)
    assert used["merge_cluster_calls"] >= 1
    assert used["merge_union_calls"] + used["merge_union_declined"] >= 400
