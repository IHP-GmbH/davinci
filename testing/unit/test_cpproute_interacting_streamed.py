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
"""A counted ``interacting`` against a much larger argument, answered streamed.

``Region.interacting(other, lo, hi, negate)`` with a window other than
``[1, unlimited]`` and an argument of at least 65,536 rings (8 times the
receiver's) indexes only the receiver and visits each argument polygon once
(``src/kernel/filtering/polygon_relation.cpp``). The prepared relation it
replaces there built group lists, an intersection sweep and a touch grid over
both layers and kept them with the receiver: on a GF180 caravel's 4x4 via
array rule (28 K candidate arrays against 9.2 M merged vias) 86 s and +2 GB
transient, +1.4 GB kept.

The oracle is the prepared relation itself, switched back on for the same
call (``_kernel._streamed_interacting(False)``): the same rows in the same
order, over every contact a count must see -- an argument inside a receiver,
a receiver inside an argument, a shared edge, a shared corner only, a one-dbu
gap, an argument in a receiver's hole (apart) and on the hole's border
(touching), a receiver in an argument's hole, sloped edges crossing and
touching squares -- and over random polygons, in both forms and several
windows. A call counter proves the streamed form answered.

Two receivers and arguments never stream, and the counter proves that too: an
UNMERGED argument (the prepared relation counts duplicate argument polygons
once, a stream would count each), and a DENSE receiver index (long sloped
wires listed in many bins each -- a stream there scanned long bin lists for
every argument polygon: 8,192 diagonal wires against 73 K squares took more
than 900 s against the relation's 78 s).
"""

import numpy as np
import pytest

from davinci import _kernel

# THE ROUTE IS THE HOST: the geometry core's own selection, read on the CPU.
pytestmark = pytest.mark.host

KEY = 7 << 16
UNLIMITED = (1 << 63) - 1


def _region(rings):
    """A merged region over a list of rings (vertex lists)."""
    xs = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    ys = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=True)


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _frame(x0, y0, x1, y1, w):
    """Four boxes that merge into a square ring of width ``w`` (a polygon with one hole)."""
    return [_rect(x0, y0, x1, y0 + w), _rect(x0, y1 - w, x1, y1),
            _rect(x0, y0, x0 + w, y1), _rect(x1 - w, y0, x1, y1)]


def _argument():
    """270 x 270 squares of 10 dbu at a 30 dbu pitch, plus two square rings (holes).

    Returns
    -------
    list
        Rings: 72,900 squares, then the frames' boxes.
    """
    rings = [_rect(30 * i, 30 * j, 30 * i + 10, 30 * j + 10)
             for i in range(270) for j in range(270)]  # loop-ok: test data
    # two argument polygons with a hole, far right of the grid
    rings += _frame(9000, 0, 9400, 400, 40)
    rings += _frame(9000, 1000, 9400, 1400, 40)
    return rings


def _receivers():
    """Receiver polygons placed on every kind of contact with the argument.

    Returns
    -------
    list
        Rings (merged afterwards: none of them touch each other).
    """
    rings = [
        _rect(-5, -5, 125, 125),            # holds 5 x 5 squares whole
        _rect(310, 300, 320, 340),           # shares the edge x = 310 of a column of squares
        _rect(610, 610, 615, 615),           # shares one corner (610, 610) only
        _rect(911, 900, 918, 950),           # one dbu right of the squares ending at x = 910
        _rect(1202, 1202, 1208, 1208),       # inside one square (1200..1210)
        # a sloped quad: crossing several squares and touching others at corners
        [(1500, 1500), (1800, 1800), (1810, 1790), (1510, 1490)],
        # a triangle whose sloped edge passes exactly through square corners
        [(2100, 2100), (2400, 2400), (2400, 2100)],
        # a receiver inside an argument ring's hole, apart from it
        _rect(9100, 100, 9300, 300),
        # a receiver inside the other ring's hole touching its inner border
        _rect(9040, 1100, 9200, 1300),
    ]
    # a receiver with a hole: argument squares in the hole stay apart, the
    # hole's border touches one column
    rings += _frame(3000 - 5, 3000 - 5, 3300 + 5, 3300 + 5, 25)
    rings += _frame(4200, 4200, 4520, 4520, 10)
    # a receiver holding an argument ring whole
    rings.append(_rect(8990, 990, 9410, 1410 + 200))
    return rings


def _random_receivers(seed, count):
    """Random triangles and boxes over the grid (they may merge)."""
    rng = np.random.default_rng(seed)
    rings = []
    for _ in range(count):  # loop-ok: test data
        x, y = (int(v) for v in rng.integers(0, 8000, size=2))  # loop-ok: two
        w, h = (int(v) for v in rng.integers(1, 120, size=2))  # loop-ok: two
        if rng.random() < 0.5:
            rings.append(_rect(x, y, x + w, y + h))
        else:
            rings.append([(x, y), (x + w, y + h), (x + w, y - h)])
    return rings


def _both(receiver, argument, lo, hi, negate):
    """The streamed answer and the prepared relation's, as ring streams."""
    before = _kernel._streamed_interacting_calls()
    streamed = receiver.interacting(argument, lo, hi, negate).rings()
    assert _kernel._streamed_interacting_calls() == before + 1, "the streamed form did not answer"
    previous = _kernel._streamed_interacting(False)
    try:
        prepared = receiver.interacting(argument, lo, hi, negate).rings()
    finally:
        _kernel._streamed_interacting(previous)
    return streamed, prepared


def _same(a, b):
    for x, y in zip(a, b):  # loop-ok: three columns
        np.testing.assert_array_equal(x, y)


@pytest.fixture(scope="module")
def argument():
    return _region(_argument())


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("window", [(1, 1), (2, 3), (4, 30), (16, UNLIMITED), (0, 0), (0, 2)])
def test_contacts_counted_as_the_prepared_relation(argument, window, negate):
    receiver = _region(_receivers())
    streamed, prepared = _both(receiver, argument, window[0], window[1], negate)
    _same(streamed, prepared)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_receivers_counted_as_the_prepared_relation(argument, seed):
    receiver = _region(_random_receivers(seed, 400))
    for window in ((1, 1), (2, 4), (5, UNLIMITED)):  # loop-ok: three windows
        for negate in (False, True):  # loop-ok: two forms
            streamed, prepared = _both(receiver, argument, window[0], window[1], negate)
            _same(streamed, prepared)


def test_counts_of_the_known_contacts(argument):
    """The counts themselves, read through one-count windows: edge and corner touches count."""
    receiver = _region(_receivers())
    exactly = {n: receiver.interacting(argument, n, n, False).count() for n in (0, 1, 2, 25)}  # loop-ok: four
    # 25 squares inside the first box; the shared-corner box and the inside one
    # meet one square each; the one-dbu-gap box and the hole-only ones meet none
    assert exactly[25] >= 1
    assert exactly[1] >= 2
    assert exactly[0] >= 2


def _prepared_rings(receiver, argument, lo, hi, negate):
    previous = _kernel._streamed_interacting(False)
    try:
        return receiver.interacting(argument, lo, hi, negate).rings()
    finally:
        _kernel._streamed_interacting(previous)


def test_unmerged_argument_keeps_the_prepared_relation():
    """Duplicates in an UNMERGED argument count once (the prepared relation): never streamed.

    Every 7th square is drawn twice; streamed, each copy would count.
    """
    rings = _argument()
    rings += rings[:72_900:7]
    xs = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    ys = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    unmerged = _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=False)
    receiver = _region(_random_receivers(4, 600))
    for window in ((1, 1), (2, 6), (16, UNLIMITED)):  # loop-ok: three windows
        before = _kernel._streamed_interacting_calls()
        got = receiver.interacting(unmerged, window[0], window[1], False).rings()
        assert _kernel._streamed_interacting_calls() == before
        _same(got, _prepared_rings(receiver, unmerged, window[0], window[1], False))


def test_dense_receiver_keeps_the_prepared_relation():
    """Long 45-degree wires across the field (each edge in ~64 bins) fall back, same answer."""
    wires = [[(x, 0), (x + 3, 0), (x + 8003, 8000), (x + 8000, 8000)]
             for x in range(-4000, 4000, 8)]  # loop-ok: test data
    receiver = _region(wires)
    argument = _region(_argument())
    before = _kernel._streamed_interacting_calls()
    got = receiver.interacting(argument, 16, UNLIMITED, False).rings()
    assert _kernel._streamed_interacting_calls() == before
    _same(got, _prepared_rings(receiver, argument, 16, UNLIMITED, False))


def test_small_argument_keeps_the_prepared_relation():
    """Below 65,536 argument rings the prepared relation answers (no streamed call)."""
    small = _region([_rect(30 * i, 0, 30 * i + 10, 10) for i in range(100)])  # loop-ok: test data
    receiver = _region([_rect(-5, -5, 500, 20)])
    before = _kernel._streamed_interacting_calls()
    assert receiver.interacting(small, 16, UNLIMITED, False).count() == 1
    assert _kernel._streamed_interacting_calls() == before
