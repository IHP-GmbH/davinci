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
"""The vendored Clipper2's fast sweep walks (patches 0011+) against upstream's own code, byte for byte.

Clipper2's sweep walked its active edge list from the head for every edge it inserted on a scanline, so a scanline
holding the edges of n boxes cost n^2 -- a row of overlapping boxes (CHAIN) took 36 s at 30,000 boxes where KLayout
takes 0.2 s. The patched walks start from a hint and must place every edge exactly where upstream's walk does, so
the sweep's every later decision -- and the output rings, their start vertices and their order -- is the same.

THE ORACLE IS UPSTREAM, IN THE SAME BUILD: ``_clipper_fast_sweep(False)`` runs upstream's code verbatim (the patches'
``else`` branches). Every case merges (and runs the four booleans) both ways and compares the rings byte for byte,
with each fast walk's precondition checked by a full scan at every use (``_clipper_sweep_checks``) and no violation
allowed. Materials: CHAIN, the turned chain, a staircase, abutting rows sharing whole edges (joins happen there),
donuts as keyholes, random axis-parallel sets, sloped and photonics-like rings, and empty / degenerate cases; a
check that can fail; and the work counted (W324): the insertion walk and the search for a maximum's pair grow linearly
on CHAIN, quadratically upstream.
"""
import math

import numpy as np
import pytest

from davinci import _kernel


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _region(rings, merge):
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    return _kernel.Region.from_rings(1 << 16, x, y, sizes, merge=merge)


def _rings(region):
    x, y, sizes = region.rings()
    return [np.asarray(x).tolist(), np.asarray(y).tolist(), np.asarray(sizes).tolist()]


def _answers(rings, other):
    """The merge of `rings`, and the four booleans of it against the merge of `other`, as plain lists."""
    a = _region(rings, True)
    out = {"merge": _rings(a)}
    if other is not None:
        b = _region(other, True)
        for op in ("and", "not", "or", "xor"):
            out[op] = _rings(a.boolean(b, op))
    return out


def _both(rings, other=None):
    """(fast answers, upstream answers, precondition violations while the fast ones ran)."""
    checks = _kernel._clipper_sweep_checks(True)
    try:
        before = _kernel._clipper_sweep_counts()["check_violations"]
        fast = _answers(rings, other)
        violations = _kernel._clipper_sweep_counts()["check_violations"] - before
        old = _kernel._clipper_fast_sweep(False)
        try:
            upstream = _answers(rings, other)
        finally:
            _kernel._clipper_fast_sweep(old)
    finally:
        _kernel._clipper_sweep_checks(checks)
    return fast, upstream, violations


def _turned(rings):
    return [[(y, x) for x, y in reversed(ring)] for ring in rings]


def _chain(n):
    return [_box(50 * k, 50 * (k % 2), 50 * k + 100, 50 * (k % 2) + 100) for k in range(n)]


def _staircase(n):
    return [_box(50 * k, 50 * k, 50 * k + 100, 50 * k + 100) for k in range(n)]


def _rows(n):
    """Boxes sharing whole vertical edges on one baseline, a second row sharing their top edge, and a third row
    offset by half a box: abutments and shared horizontal edges, where the sweep joins horizontal runs."""
    return ([_box(10 * k, 0, 10 * k + 10, 10) for k in range(n)]
            + [_box(10 * k, 10, 10 * k + 10, 20) for k in range(n)]
            + [_box(10 * k + 5, 20, 10 * k + 15, 30) for k in range(n)])


def _donut(x0, y0, size, hole):
    s, a, b = size, (size - hole) // 2, (size + hole) // 2
    return [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0 + a), (x0 + a, y0 + a),
            (x0 + a, y0 + b), (x0 + b, y0 + b), (x0 + b, y0 + a), (x0, y0 + a)]


def _donuts(n):
    return [_donut(30 * k, 0, 40, 10) for k in range(n)]


def _circle(cx, cy, r, n=112):
    """A photonics-like ring: n vertices on a circle, rounded to the grid."""
    return [(int(round(cx + r * math.cos(2 * math.pi * k / n))), int(round(cy + r * math.sin(2 * math.pi * k / n))))
            for k in range(n)]


def _rotated(cx, cy, w, h, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [(int(round(cx + x * c - y * s)), int(round(cy + x * s + y * c)))
            for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]


def _sloped(rng, n):
    rings = []
    for _ in range(n):
        kind = rng.integers(0, 3)
        cx, cy = (int(v) for v in rng.integers(0, 2000, size=2))
        if kind == 0:
            rings.append(_circle(cx, cy, int(rng.integers(20, 200))))
        elif kind == 1:
            rings.append(_rotated(cx, cy, int(rng.integers(5, 100)), int(rng.integers(5, 100)),
                                  float(rng.uniform(0, math.pi))))
        else:
            rings.append([(cx, cy), (cx + int(rng.integers(10, 300)), cy + int(rng.integers(-50, 50))),
                          (cx + int(rng.integers(-50, 50)), cy + int(rng.integers(10, 300)))])
    return rings


def _random_axis(rng, n):
    rings = []
    for _ in range(n):
        kind = rng.integers(0, 10)
        x0, y0 = int(rng.integers(0, 300)) * 10, int(rng.integers(0, 8)) * 10
        w, h = (int(v) * 10 for v in rng.integers(1, 5, size=2))
        if kind < 6:
            rings.append(_box(x0, y0, x0 + w, y0 + h))
        elif kind == 6:
            rings.append(_donut(x0, y0, 40, 20))
        elif kind == 7:
            rings.append([(x0, y0), (x0 + 3 * w, y0), (x0 + 3 * w, y0 + 10), (x0 + 10, y0 + 10),
                          (x0 + 10, y0 + 3 * h), (x0, y0 + 3 * h)])
        elif kind == 8:
            rings.append(list(reversed(_box(x0, y0, x0 + w, y0 + h))))
        else:
            rings.append(list(rings[-1]) if rings else _box(x0, y0, x0 + w, y0 + h))
    return rings


FIXTURES = {
    "chain": (_chain(800), _staircase(300)),
    "chain turned": (_turned(_chain(800)), _turned(_staircase(300))),
    "staircase": (_staircase(800), _chain(300)),
    "abutting rows": (_rows(300), _chain(200)),
    "abutting rows turned": (_turned(_rows(300)), _turned(_chain(200))),
    "donuts": (_donuts(300), _rows(100)),
    "photonics-like": (_sloped(np.random.default_rng(7), 120), _sloped(np.random.default_rng(8), 80)),
    "empty": ([], _chain(10)),
    "one ring": ([_box(0, 0, 10, 10)], [_box(5, 5, 15, 15)]),
    "degenerate rows": ([[(0, 0), (10, 10)], [(0, 0), (10, 0), (20, 0), (10, 0)], _box(0, 0, 10, 10),
                         _box(0, 0, 10, 10), [(0, 0), (10, 0), (10, 10), (0, 0), (0, 10), (10, 10)]],
                        [_box(5, 0, 15, 10)]),
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_a_fixture_answers_what_upstream_answers(name):
    """Every fixture: the merge and the four booleans, byte for byte; the fast walks' preconditions all held."""
    rings, other = FIXTURES[name]
    fast, upstream, violations = _both(rings, other)
    assert fast == upstream
    assert violations == 0


@pytest.mark.parametrize("seed", range(80))
def test_random_sets_answer_what_upstream_answers(seed):
    """W326a: random axis-parallel sets (every third turned) and random sloped sets, merge and booleans."""
    rng = np.random.default_rng(seed)
    if seed % 4 == 3:
        rings, other = _sloped(rng, int(rng.integers(20, 200))), _sloped(rng, int(rng.integers(20, 100)))
    else:
        rings, other = _random_axis(rng, int(rng.integers(50, 800))), _random_axis(rng, int(rng.integers(20, 300)))
        if seed % 3 == 2:
            rings, other = _turned(rings), _turned(other)
    fast, upstream, violations = _both(rings, other)
    assert fast == upstream
    assert violations == 0


def test_the_check_can_fail():
    """The negative control: another material's answers, a ring rotated by one vertex and a ring dropped are each
    told apart by the comparison."""
    fast, upstream, _ = _both(_chain(800), _staircase(300))
    assert fast == upstream
    other, _, _ = _both(_chain(801), _staircase(300))
    assert other != fast
    rotated = {k: [list(c) for c in v] for k, v in fast.items()}
    rotated["xor"][0] = rotated["xor"][0][1:] + rotated["xor"][0][:1]
    assert rotated != upstream
    dropped = {k: [list(c) for c in v] for k, v in fast.items()}
    dropped["and"][2] = dropped["and"][2][:-1]
    assert dropped != upstream


def _steps(rings, fast, counter="insert_steps"):
    old = _kernel._clipper_fast_sweep(fast)
    counting = _kernel._clipper_sweep_counting(True)
    try:
        before = _kernel._clipper_sweep_counts()[counter]
        _region(rings, True)
        return _kernel._clipper_sweep_counts()[counter] - before
    finally:
        _kernel._clipper_sweep_counting(counting)
        _kernel._clipper_fast_sweep(old)


def test_the_counts_stay_off_unless_a_test_counts():
    """0016: with neither counting nor checks on, a sweep adds nothing to the totals (production pays no shared
    atomic additions per Clipper2 call); with counting on, the same merge does."""
    counting = _kernel._clipper_sweep_counting(False)
    checks = _kernel._clipper_sweep_checks(False)
    try:
        before = _kernel._clipper_sweep_counts()
        _region(_chain(1_000), True)
        assert _kernel._clipper_sweep_counts() == before
        _kernel._clipper_sweep_counting(True)
        _region(_chain(1_000), True)
        assert _kernel._clipper_sweep_counts()["insert_steps"] > before["insert_steps"]
    finally:
        _kernel._clipper_sweep_counting(counting)
        _kernel._clipper_sweep_checks(checks)


def _insert_steps(rings, fast):
    return _steps(rings, fast)


def test_the_maxima_pair_search_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the search for a maximum's pair steps over a few edges per box with
    the count of active edges at each vertex, where upstream's walks to the end of the list at every box top."""
    fast_small = _steps(_chain(1_000), True, "maxima_pair_steps")
    fast_large = _steps(_chain(10_000), True, "maxima_pair_steps")
    slow_small = _steps(_chain(1_000), False, "maxima_pair_steps")
    slow_large = _steps(_chain(10_000), False, "maxima_pair_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small


def test_the_owner_walks_are_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the output records' owner walks (SetOwner's cycle check, the
    horizontal-join pass resolving emptied records) step over a few links per box, where upstream's walk chains as
    long as the boxes made so far."""
    fast_small = _steps(_chain(1_000), True, "owner_steps")
    fast_large = _steps(_chain(10_000), True, "owner_steps")
    slow_small = _steps(_chain(1_000), False, "owner_steps")
    slow_large = _steps(_chain(10_000), False, "owner_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small


def test_the_previous_hot_edge_search_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the search for the hot edge left of a new or closing record steps
    over a few edges per box and numbers the list a few times, where upstream's walk crosses the row's cold interior
    edges at every box."""
    fast_small = _steps(_chain(1_000), True, "prev_hot_steps")
    fast_large = _steps(_chain(10_000), True, "prev_hot_steps")
    slow_small = _steps(_chain(1_000), False, "prev_hot_steps")
    slow_large = _steps(_chain(10_000), False, "prev_hot_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 100 * 10_000
    assert slow_large >= 50 * slow_small


@pytest.mark.parametrize("material, small", [(_chain, 1_000), (_rows, 300)], ids=["chain", "abutting rows"])
def test_the_horizontal_run_walks_are_linear(material, small):
    """W324: CHAIN (1,000 and 10,000 boxes) and abutting rows (300 and 3,000 per row) -- the horizontal-join pass
    walks each horizontal run of the outline once, where upstream's walks the whole run from every trial segment on
    it."""
    large = 10 * small
    fast_small = _steps(material(small), True, "run_steps")
    fast_large = _steps(material(large), True, "run_steps")
    slow_small = _steps(material(small), False, "run_steps")
    slow_large = _steps(material(large), False, "run_steps")
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 100 * large
    assert slow_large >= 50 * slow_small


def test_the_insertion_walk_is_linear_on_a_chain():
    """W324: CHAIN at 1,000 and 10,000 boxes -- the fast insertion walk steps over a few edges per box at both, where
    upstream's grows with the boxes squared (its count is the reference the counter is read against)."""
    fast_small, fast_large = _insert_steps(_chain(1_000), True), _insert_steps(_chain(10_000), True)
    slow_small, slow_large = _insert_steps(_chain(1_000), False), _insert_steps(_chain(10_000), False)
    assert fast_large <= 12 * fast_small + 1_000
    assert fast_large <= 10 * 10_000
    assert slow_large >= 50 * slow_small
