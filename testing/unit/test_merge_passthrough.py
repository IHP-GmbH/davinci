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
"""The exact merge's lone rectangles pass through: the same answer, path for path, as the full path.

A row that is a positive axis-aligned rectangle with no hole, whose closed box meets no other row's closed box,
is copied into the answer at its own place without a task or a part (the release before's singletons, carried
through the union untouched) -- when such rows are at least as many as the merge's other clusters, where it pays.
Everything else -- a duplicate, a corner contact, an abutment, a rectangle inside another row, a polygon with a
hole, a clockwise or non-rectangular row -- takes the full path. Pinned byte for byte against the full path (``_merge_passthrough(False)``) on named fixtures and on
random sets, the group handback included, with a negative control; the rows passed are counted (W324).
"""
import numpy as np
import pytest

from davinci import _kernel


def _source(rings):
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    return _kernel.Region.from_rings(0, x, y, sizes, merge=False)


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _answers(source):
    """The merge's rings and the handback's columns, as plain lists."""
    merged = _kernel.port_p2_merge(source, 1)
    handed, groups = _kernel.port_p2_merge_groups(source)
    start, rows = groups.columns()
    return ([a.tolist() for a in merged.rings()], [a.tolist() for a in handed.rings()],
            start.tolist(), rows.tolist())


def _both(source):
    """(pass-through answers, full-path answers, rows passed through)."""
    before = _kernel._merge_passthrough_counts()[1]
    fast = _answers(source)
    passed = _kernel._merge_passthrough_counts()[1] - before
    old = _kernel._merge_passthrough(False)
    try:
        full = _answers(source)
    finally:
        _kernel._merge_passthrough(old)
    return fast, full, passed


# (rings, how many rows pass through -- counted once per merge, and _answers merges twice)
FIXTURES = {
    "isolated": ([_box(0, 0, 10, 10), _box(20, 0, 30, 10), _box(0, 20, 10, 30)], 3),
    "abutting": ([_box(0, 0, 10, 10), _box(10, 0, 20, 10), _box(40, 0, 50, 10)], 1),
    "corner contact": ([_box(0, 0, 10, 10), _box(10, 10, 20, 20), _box(40, 0, 50, 10)], 1),
    "duplicates": ([_box(0, 0, 10, 10), _box(0, 0, 10, 10), _box(40, 0, 50, 10)], 1),
    # the inner box is dropped before clustering; its holder passes in the plain merge and stays in the handback
    "nested": ([_box(0, 0, 40, 40), _box(10, 10, 20, 20), _box(50, 0, 60, 10)], None),
    "overlapping": ([_box(0, 0, 10, 10), _box(5, 5, 20, 20), _box(40, 0, 50, 10)], 1),
    "clockwise": ([list(reversed(_box(0, 0, 10, 10))), _box(40, 0, 50, 10)], None),
    # one lone rectangle against two other clusters: fewer than the rest, so nothing passes (it would not pay)
    "not rectangles": ([[(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)], [(20, 0), (30, 0), (25, 8)],
                        _box(40, 0, 50, 10)], 0),
    "between clusters": ([_box(0, 0, 10, 10), _box(5, 5, 15, 15), _box(30, 0, 40, 10), _box(60, 0, 70, 10),
                          _box(65, 5, 75, 15), _box(90, 0, 100, 10)], 2),
    "a box meets only a short row": ([_box(0, 0, 10, 10), [(10, 10), (12, 12)], _box(40, 0, 50, 10)], 1),
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_a_fixture_answers_what_the_full_path_answers(name):
    """Every fixture: the merge, the handback's merge and its groups, byte for byte; and how many rows passed."""
    rings, lone = FIXTURES[name]
    fast, full, passed = _both(_source(rings))
    assert fast == full
    if lone is not None:
        assert passed == 2 * lone


def test_a_polygon_with_a_hole_takes_the_full_path():
    """A rectangle with a hole (a merged donut, its sidecar holding the hole) is not a lone rectangle."""
    donut = [[(0, 0), (30, 0), (30, 30), (0, 30), (0, 10), (10, 10), (10, 20), (20, 20), (20, 10), (0, 10)]]
    merged = _kernel.port_p2_merge(_source(donut + [_box(50, 0, 60, 10)]), 1)
    before = _kernel._merge_passthrough_counts()[1]
    again = _kernel.port_p2_merge(merged, 1)
    assert _kernel._merge_passthrough_counts()[1] - before == 1      # the box only
    old = _kernel._merge_passthrough(False)
    try:
        full = _kernel.port_p2_merge(merged, 1)
    finally:
        _kernel._merge_passthrough(old)
    assert [a.tolist() for a in again.rings()] == [a.tolist() for a in full.rings()]


def _random_rings(rng):
    """Rectangles on a coarse grid (isolated, abutting, at corners, nested, duplicated), mixed with L shapes,
    triangles, clockwise rectangles and short rows."""
    rings = []
    for _ in range(int(rng.integers(1, 50))):
        kind = rng.integers(0, 10)
        x0, y0 = (int(v) * 5 for v in rng.integers(0, 30, size=2))
        w, h = (int(v) * 5 for v in rng.integers(1, 4, size=2))
        if kind < 6:
            ring = _box(x0, y0, x0 + w, y0 + h)
        elif kind == 6:
            ring = [(x0, y0), (x0 + 2 * w, y0), (x0 + 2 * w, y0 + 5), (x0 + 5, y0 + 5), (x0 + 5, y0 + 2 * h),
                    (x0, y0 + 2 * h)]
        elif kind == 7:
            ring = [(x0, y0), (x0 + w, y0), (x0, y0 + h)]
        elif kind == 8:
            ring = list(reversed(_box(x0, y0, x0 + w, y0 + h)))
        else:
            ring = [(x0, y0), (x0 + w, y0 + h)]
        rings.append(ring)
        if rng.integers(0, 8) == 0:
            rings.append(list(ring))                                   # a duplicate
    return rings


@pytest.mark.parametrize("seed", range(300))
def test_random_sets_answer_what_the_full_path_answers(seed):
    """Random sets: the merge, the handback's merge and its groups, byte for byte against the full path."""
    fast, full, _ = _both(_source(_random_rings(np.random.default_rng(seed))))
    assert fast == full


def test_the_comparison_can_fail():
    """The negative control: the full path's answers for another set, and one ring moved, are told apart."""
    rings = FIXTURES["between clusters"][0]
    fast, full, _ = _both(_source(rings))
    assert fast == full
    _, other, _ = _both(_source(FIXTURES["isolated"][0]))
    assert fast != other
    moved = [list(part) for part in fast]
    moved[0] = moved[0][1:] + moved[0][:1]
    assert moved != full


def test_most_rows_of_a_field_of_lone_rectangles_pass_through():
    """A field of 10,000 separate rectangles: every row passes through, the answer is the full path's."""
    xs, ys = np.meshgrid(np.arange(100) * 20, np.arange(100) * 20)
    rings = [_box(int(x), int(y), int(x) + 10, int(y) + 10) for x, y in zip(xs.ravel(), ys.ravel())]
    fast, full, passed = _both(_source(rings))
    assert fast == full
    assert passed == 2 * len(rings)
