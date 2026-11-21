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
"""An exact ``and`` / ``not`` of FEW items in HEAVY tasks answers the same rows on any thread count.

The exact boolean runs its tasks in parallel. It used to open its threads
only past 2,048 items, so a boolean of few items whose every task lists a
large polygon ran on one thread: on IHP's OpenTestChip, ``nact_fet &
gatpoly`` was 1,224 tasks of one diffusion box against two poly combs of
15,646 vertices -- 29 s on one thread. The loop now also opens on the
vertices its tasks list.

What is pinned: a scene of that shape -- 120 strips (fewer than 2,048
items) each crossing every tooth of one comb (about 1,600 vertices, listed
by every strip's task) -- answers, for ``and`` and ``not``, the SAME rows
vertex for vertex and in the same order, and the same merged view, at 1,
2, 3 and 8 threads; and the covered area is the one the scene's geometry
gives.
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 1 << 16
TEETH = 400
PITCH = 20
WIDTH = 8
HEIGHT = 2_000
STRIPS = 120
STRIP_PITCH = 15
STRIP_HEIGHT = 6


def _box(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _comb():
    """One polygon: a spine along y = 0..100 and TEETH upright teeth rising from it."""
    ring = [(0, 0), (TEETH * PITCH, 0), (TEETH * PITCH, 100)]
    for k in reversed(range(TEETH)):                      # loop-ok: fixture
        x = k * PITCH
        ring += [(x + WIDTH, 100), (x + WIDTH, 100 + HEIGHT), (x, 100 + HEIGHT), (x, 100)]
    return [ring]


def _strips():
    """STRIPS horizontal strips, each crossing every tooth of the comb."""
    return [_box(-50, 200 + k * STRIP_PITCH, TEETH * PITCH + 50, 200 + k * STRIP_PITCH + STRIP_HEIGHT)
            for k in range(STRIPS)]                       # loop-ok: fixture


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
def test_few_items_in_heavy_tasks_answer_alike_on_every_thread_count(op):
    strips, comb = _region(_strips()), _region(_comb())
    threads_before = _kernel.max_threads()
    answers = {}
    try:
        for threads in (1, 2, 3, 8):                      # loop-ok: four thread counts
            _kernel.set_threads(threads)
            pieces, merged = strips.boolean_split(comb, op)
            answers[threads] = (_rows(pieces), _rows(merged), pieces.exact_area())
    finally:
        _kernel.set_threads(threads_before)
    for threads in (2, 3, 8):                             # loop-ok: three comparisons
        assert answers[threads] == answers[1], f"{threads} threads"
    covered = STRIPS * TEETH * WIDTH * STRIP_HEIGHT
    whole = STRIPS * (TEETH * PITCH + 100) * STRIP_HEIGHT
    assert answers[1][2] == (covered if op == "and" else whole - covered)
    assert len(answers[1][0][2]) == (STRIPS * TEETH if op == "and" else STRIPS * (TEETH + 1))
