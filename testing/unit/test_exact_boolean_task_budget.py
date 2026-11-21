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
"""The exact boolean's heavy-task bounds change WHEN tasks run, never WHAT they answer.

The exact boolean runs its tasks in parallel, the largest first. Spread
over every thread, the heaviest tasks of one call add up their transient
memory -- those running together, and those that ran before on other
threads, whose freed memory stays in those threads' allocator arenas (on a
photonics submission whose placed cells are packed into one merge, 0.7-1.1
GiB on 12 threads). So the heavy tasks go to the first few threads only,
bounded by the vertices they list; a thread that must wait for room takes
light tasks meanwhile.

What is pinned, on a scene of HEAVY tasks (strips across a comb of 1,603
vertices) and LIGHT ones (strips across a comb of 19 vertices), for ``and``
and ``not``: the rows -- vertex for vertex, in order -- the merged view and
the area are the same at 1, 3 and 8 threads, with the heavy tasks on the
default count of threads, on one, and on eight, under
- the default budget (nothing waits on this scene);
- 4,000 vertices (two heavy tasks at a time; light ones run while a third
  waits);
- 1,000 (every heavy task is larger than the budget: it runs alone among
  the heavy ones);
- 1 (every task is heavy and oversized: strictly one task at a time).
And both knobs are checked (at least 1) and restored.
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 1 << 16
PITCH = 20
WIDTH = 8
HEIGHT = 2_000
STRIP_PITCH = 15
STRIP_HEIGHT = 6
BIG_TEETH = 400
SMALL_TEETH = 4
SMALL_X = BIG_TEETH * PITCH + 1_000      # the small comb, clear of the big one and its strips
# 48 tasks of 1,607 listed vertices and 32 of 23: 77,872 listed in all, past
# the 65,536 from which the task loop opens its threads (it has few items)
BIG_STRIPS = 48
SMALL_STRIPS = 32


def _box(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _comb(x0, teeth):
    """One polygon: a spine along y = 0..100 from x0 and `teeth` upright teeth rising from it."""
    ring = [(x0, 0), (x0 + teeth * PITCH, 0), (x0 + teeth * PITCH, 100)]
    for k in reversed(range(teeth)):                      # loop-ok: fixture
        x = x0 + k * PITCH
        ring += [(x + WIDTH, 100), (x + WIDTH, 100 + HEIGHT), (x, 100 + HEIGHT), (x, 100)]
    return ring


def _strips(x0, x1, count):
    """`count` horizontal strips from x0 to x1, each crossing every tooth below it."""
    return [_box(x0, 200 + k * STRIP_PITCH, x1, 200 + k * STRIP_PITCH + STRIP_HEIGHT)
            for k in range(count)]                        # loop-ok: fixture


def _region(rings):
    """Our exact merge of ``rings``."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)       # loop-ok: fixture
    return _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)


def _rows(region):
    """The region's rows exactly as answered: every ring, in order, vertex for vertex."""
    if region is None:
        return None
    x, y, sizes = region.rings()
    return (x.tolist(), y.tolist(), sizes.tolist())


@pytest.mark.parametrize("op", ["and", "not"])
def test_the_heavy_task_bounds_change_no_row_at_any_thread_count(op):
    strips = _region(_strips(-50, BIG_TEETH * PITCH + 50, BIG_STRIPS)
                     + _strips(SMALL_X - 50, SMALL_X + SMALL_TEETH * PITCH + 50, SMALL_STRIPS))
    combs = _region([_comb(0, BIG_TEETH), _comb(SMALL_X, SMALL_TEETH)])
    threads_before = _kernel.max_threads()
    budget_before = _kernel._heavy_task_vertex_budget(1 << 24)
    heavy_threads_before = _kernel._heavy_task_threads(4)
    answers = {}
    try:
        for budget in (budget_before, 4_000, 1_000, 1):   # loop-ok: four budgets
            _kernel._heavy_task_vertex_budget(budget)
            for heavy_threads in (heavy_threads_before, 1, 8):  # loop-ok: three heavy-thread counts
                _kernel._heavy_task_threads(heavy_threads)
                for threads in (1, 3, 8):                  # loop-ok: three thread counts
                    _kernel.set_threads(threads)
                    pieces, merged = strips.boolean_split(combs, op)
                    answers[budget, heavy_threads, threads] = (
                        _rows(pieces), _rows(merged), pieces.exact_area())
    finally:
        _kernel.set_threads(threads_before)
        _kernel._heavy_task_vertex_budget(budget_before)
        _kernel._heavy_task_threads(heavy_threads_before)
    first = answers[budget_before, heavy_threads_before, 1]
    for key, answer in answers.items():                    # loop-ok: 36 comparisons
        assert answer == first, f"budget {key[0]}, heavy tasks on {key[1]} threads, {key[2]} threads"
    covered = (BIG_STRIPS * BIG_TEETH + SMALL_STRIPS * SMALL_TEETH) * WIDTH * STRIP_HEIGHT
    whole = (BIG_STRIPS * (BIG_TEETH * PITCH + 100) + SMALL_STRIPS * (SMALL_TEETH * PITCH + 100)) * STRIP_HEIGHT
    assert first[2] == (covered if op == "and" else whole - covered)


def test_the_heavy_task_knobs_are_at_least_one_and_restore():
    budget = _kernel._heavy_task_vertex_budget(1_000)
    threads = _kernel._heavy_task_threads(3)
    try:
        assert (budget, threads) == (1 << 24, 4)          # the defaults
        assert _kernel._heavy_task_vertex_budget(budget) == 1_000
        assert _kernel._heavy_task_threads(threads) == 3
        for bad in (0, -5):                                # loop-ok: two refusals each
            with pytest.raises(ValueError):
                _kernel._heavy_task_vertex_budget(bad)
            with pytest.raises(ValueError):
                _kernel._heavy_task_threads(bad)
    finally:
        _kernel._heavy_task_vertex_budget(budget)
        _kernel._heavy_task_threads(threads)
