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
"""The antenna totals' component sweep in batches of whole components.

``_kernel.component_totals(..., batch_vertices=b)`` sweeps the components
in component order, a batch of whole components of at most ``b`` vertices at
a time (a larger component alone) -- 1.2.0's ``_totals_batches`` partition --
and holds one batch's tasks and answers at a time. What is pinned: the totals
are the unbatched sweep's, value for value, for any budget (banded components
included); the batches are COUNTED (W324: how many, and the most vertices one
held) and follow the greedy whole-component partition; the native route's
sweep (``_port_p5_cmds.swept_totals``) takes the budget 1.2.0's rule gives
(``_port_p5_cmds.totals_batch_vertices``).
"""

import numpy as np
import pytest

from davinci import _kernel
from davinci import _port_p5_cmds as P5


def _scene(seed, components=300, big=400):
    """Random axis boxes: ``components`` small clusters (1-6 overlapping boxes each, some components
    empty) and one large component of ``big`` boxes, shuffled; int64 stream and component per ring."""
    rng = np.random.default_rng(seed)
    boxes, comp = [], []
    for c in range(components):  # loop-ok: fixture
        if c % 7 == 3:
            continue  # a component with no copy
        cx, cy = int(rng.integers(0, 10**6)), int(rng.integers(0, 10**6))
        for _ in range(int(rng.integers(1, 7))):  # loop-ok: fixture
            x0, y0 = cx + int(rng.integers(-50, 50)), cy + int(rng.integers(-50, 50))
            boxes.append((x0, y0, x0 + int(rng.integers(1, 80)), y0 + int(rng.integers(1, 80))))
            comp.append(c)
    for _ in range(big):  # loop-ok: fixture
        x0, y0 = int(rng.integers(0, 3000)), int(rng.integers(0, 3000))
        boxes.append((x0, y0, x0 + int(rng.integers(1, 400)), y0 + int(rng.integers(1, 400))))
        comp.append(components)
    order = rng.permutation(len(boxes))
    boxes, comp = [boxes[i] for i in order], np.asarray(comp, dtype=np.int64)[order]
    x = np.array([v for a, _b, c, _d in boxes for v in (a, c, c, a)], dtype=np.int64)
    y = np.array([v for _a, b, _c, d in boxes for v in (b, b, d, d)], dtype=np.int64)
    sizes = np.full(len(boxes), 4, dtype=np.int64)
    return x, y, sizes, comp, components + 1


def _greedy(sizes, comp, budget):
    """1.2.0's partition (``_weighted_ranges`` over the components in order): the batches and the
    most vertices one holds."""
    work = np.bincount(comp, weights=sizes).astype(np.int64)
    work = work[work > 0]
    batches, used, most = 0, 0, 0
    for w in work:  # loop-ok: oracle
        if batches and used + w > budget:
            most, used = max(most, used), 0
            batches += 1
        if not batches:
            batches = 1
        used += w
    return batches, max(most, used)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("budget", [4, 64, 1000, 1 << 20])
def test_batched_totals_equal_the_whole_sweep(seed, budget):
    x, y, sizes, comp, n = _scene(seed)
    whole = _kernel.component_totals(x, y, sizes, comp, n, True)
    _kernel.component_totals_batches(reset=True)
    got = _kernel.component_totals(x, y, sizes, comp, n, True, batch_vertices=budget)
    assert np.array_equal(got[0], whole[0]) and np.array_equal(got[1], whole[1])
    batches, most = _kernel.component_totals_batches(reset=True)
    assert (batches, most) == _greedy(sizes, comp, budget)


@pytest.mark.parametrize("budget", [4, 200])
def test_a_banded_component_in_a_batch_keeps_its_totals(budget):
    """The large component swept in bands across threads (band_vertices lowered) inside a batch."""
    x, y, sizes, comp, n = _scene(5, components=40, big=600)
    whole = _kernel.component_totals(x, y, sizes, comp, n, True, band_vertices=16)
    got = _kernel.component_totals(x, y, sizes, comp, n, True, band_vertices=16, batch_vertices=budget)
    assert np.array_equal(got[0], whole[0]) and np.array_equal(got[1], whole[1])
    area_only = _kernel.component_totals(x, y, sizes, comp, n, False, batch_vertices=budget)
    assert np.array_equal(area_only[0], whole[0]) and not area_only[1].any()


@pytest.mark.parametrize("budget", [0, 64])
def test_int32_coordinates_are_read_in_place_with_the_same_totals(budget):
    """An int32 layout's columns go to the sweep unwidened; the totals are the int64 columns' -- an L ring
    among them (six vertices: the self-crossing test runs on a widened copy of the ring)."""
    x, y, sizes, comp, n = _scene(4, components=60, big=80)
    lx = np.array([0, 300, 300, 100, 100, 0], dtype=np.int64) + 5_000_000
    ly = np.array([0, 0, 100, 100, 300, 300], dtype=np.int64) + 5_000_000
    x, y = np.concatenate([x, lx]), np.concatenate([y, ly])
    sizes, comp = np.concatenate([sizes, [6]]), np.concatenate([comp, [n]])
    wide = _kernel.component_totals(x, y, sizes, comp, n + 1, True, batch_vertices=budget)
    narrow = _kernel.component_totals(x.astype(np.int32), y.astype(np.int32), sizes, comp, n + 1, True,
                                      batch_vertices=budget)
    assert np.array_equal(narrow[0], wide[0]) and np.array_equal(narrow[1], wide[1])
    assert (wide[0][n], wide[1][n]) == (50_000, 1_200)


def test_work_per_batch_is_bounded_by_the_budget():
    """W324: 4,000 one-box components at a budget of 400 vertices -- 40 batches, none above 400."""
    n = 4000
    x = np.repeat(np.arange(n, dtype=np.int64) * 10, 4) + np.tile(np.array([0, 5, 5, 0], dtype=np.int64), n)
    y = np.tile(np.array([0, 0, 5, 5], dtype=np.int64), n)
    sizes = np.full(n, 4, dtype=np.int64)
    comp = np.arange(n, dtype=np.int64)
    _kernel.component_totals_batches(reset=True)
    area, length = _kernel.component_totals(x, y, sizes, comp, n, True, batch_vertices=400)
    assert (area == 25).all() and (length == 20).all()
    assert _kernel.component_totals_batches(reset=True) == (40, 400)


def test_the_native_sweep_takes_the_budget(monkeypatch):
    """`_port_p5_cmds.swept_totals` (the route's sweep) batches at `totals_batch_vertices`."""
    x, y, sizes, comp, n = _scene(3)
    monkeypatch.setattr(P5, "totals_batch_vertices", lambda vertices: 0)
    whole = P5.swept_totals(x, y, sizes, comp, n, True)
    _kernel.component_totals_batches(reset=True)
    assert _kernel.component_totals_batches()[0] == 0
    monkeypatch.setattr(P5, "totals_batch_vertices", lambda vertices: 100)
    got = P5.swept_totals(x, y, sizes, comp, n, True)
    assert np.array_equal(got[0], whole[0]) and np.array_equal(got[1], whole[1])
    assert _kernel.component_totals_batches(reset=True) == _greedy(sizes, comp, 100)


@pytest.mark.parametrize("box,vertices,want", [
    (64 << 30, 1 << 20, 0),                # the whole layer fits the C++ cap: one batch, as 1.2.0
    (64 << 30, (1 << 20) + 1, 1 << 20),    # past it: batches at the cap
    (200_000 * 1024, 10**6, 200_000),      # a box between floor and cap decides (2 x 512 B a vertex)
    (1024, 10**6, 1 << 16),                # never below 1.2.0's floor
])
def test_the_budget_is_1_2_0s_rule(monkeypatch, box, vertices, want):
    """min(_TOTALS_BATCH_VERTICES, _CPP_TOTALS_BATCH_VERTICES, the box's budget at _TOTALS_VERTEX_BYTES and the batch
    reserve, at least 1 << 16), 0 when it all fits -- computed on the native route's own memory figure."""
    from davinci import placement

    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: box)
    assert P5.totals_batch_vertices(vertices) == want
