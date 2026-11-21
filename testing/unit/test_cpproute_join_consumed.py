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
"""A join whose two operand regions are made for it moves them, and answers the copy's rows.

``Region.join_consumed`` is ``boolean(other, "join")`` with each operand's
paths moved into the answer: the same polygons, in the same order, with
the same holes. The C++ route takes it when neither operand holds its rows
as a handle (two deep answers, flattened for the join alone); a held
handle is shared with its layer and is joined by copy.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import random

import numpy as np
import pytest

import davinci
import davinci._cppcmds as cppcmds
from davinci import _cppresolve, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

KEY = (1 << 16) | 0
FLOOR = cppcmds._DEEP_PAIR_FLAT_FLOOR               # noqa: SLF001 -- as shipped


def _stream(seed):
    """A random unmerged ring stream: boxes both ways round, an L, a keyhole.

    Parameters
    ----------
    seed : int
        The draw.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64.
    """
    rng = random.Random(seed)
    xs, ys, sizes = [], [], []
    for _ in range(rng.randint(3, 12)):              # loop-ok: test shapes
        x0, y0 = rng.randint(-50, 50), rng.randint(-50, 50)
        w, h = rng.randint(1, 30), rng.randint(1, 30)
        ring = [(x0, y0), (x0, y0 + h), (x0 + w, y0 + h), (x0 + w, y0)]
        if rng.random() < 0.5:
            ring.reverse()
        xs += [p[0] for p in ring]                   # loop-ok: test ring
        ys += [p[1] for p in ring]                   # loop-ok: test ring
        sizes.append(4)
    # an L, and a frame with its hole cut in as a keyhole (clockwise outer)
    for ring in ([(0, 0), (0, 20), (10, 20), (10, 10), (20, 10), (20, 0)],
                 [(60, 60), (60, 90), (90, 90), (90, 60), (70, 60), (70, 70),
                  (80, 70), (80, 80), (70, 80), (70, 60)]):  # loop-ok: two rings
        xs += [p[0] for p in ring]                   # loop-ok: test ring
        ys += [p[1] for p in ring]                   # loop-ok: test ring
        sizes.append(len(ring))
    return (np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64),
            np.asarray(sizes, dtype=np.int64))


def _region(stream):
    """The stream as an unmerged region, the join's carrier."""
    return _kernel.Region.from_rings(KEY, *stream, merge=False)


def _same_rings(a, b):
    """Two ring streams equal column for column, in order."""
    return all(np.array_equal(p, q) for p, q in zip(a, b))  # loop-ok: three columns


@pytest.mark.parametrize("seed", range(8))
def test_a_consumed_join_answers_the_copying_join(seed):
    """Two regions joined by move: the copy's rings, in order; both operands emptied."""
    a, b = _stream(seed), _stream(seed + 100)
    want = _region(a).boolean(_region(b), "join").rings()
    left, right = _region(a), _region(b)
    got = left.join_consumed(right)
    assert _same_rings(got.rings(), want)
    assert got.count() == _region(a).count() + _region(b).count()
    assert left.count() == 0 and right.count() == 0


def test_a_region_joined_to_itself_by_move_answers_the_copy():
    """``r.join_consumed(r)``: r's polygons twice, as the copying join gives them."""
    a = _stream(7)
    want = _region(a).boolean(_region(a), "join").rings()
    same = _region(a)
    assert _same_rings(same.join_consumed(same).rings(), want)


@pytest.fixture
def _deep_cpp_route(monkeypatch):
    """Deep, on a CPU run, the deep forms' floors at 0.

    Yields
    ------
    None
        Nothing; the session's mode and device afterwards.
    """
    before = (settings.mode, settings.device)
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    yield
    settings.mode, settings.device = before


def _array(path):
    """A 4 x 4 array of one cell (layers 1 and 2 overlapping squares), opened.

    Parameters
    ----------
    path : str
        The GDS file to write.

    Returns
    -------
    tuple of Layer
        Layers 1/0 and 2/0, read.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("L")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    leaf.shapes(layout.layer(2, 0)).insert(kdb.Box(500, 500, 1500, 1500))
    leaf.shapes(layout.layer(2, 0)).insert(kdb.Polygon(
        [kdb.Point(-400, -400), kdb.Point(-400, 200), kdb.Point(200, 200),
         kdb.Point(200, -100), kdb.Point(-100, -100), kdb.Point(-100, -400)]))
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(),
                                 kdb.Vector(3000, 0), kdb.Vector(0, 3000), 4, 4))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(kdb.Trans.M90, 20000, 0)))
    layout.write(path)
    opened = davinci.Layout(path)
    return opened.read_layer(1, 0), opened.read_layer(2, 0)


def test_the_route_joins_two_deep_answers_by_move(tmp_path, monkeypatch, _deep_cpp_route):
    """``(a & b).join(a - b)``: taken by move, the rows the copying join answers."""
    a, b = _array(str(tmp_path / "array.gds"))
    made = []
    joined_rows = cppcmds._rows_joined               # noqa: SLF001

    def watching(layer, theirs):
        made.append(not layer._cpp_hollow() and not theirs._cpp_hollow())  # noqa: SLF001
        return joined_rows(layer, theirs)

    def copying(layer, theirs):
        return layer._cpp_rows_region().boolean(      # noqa: SLF001
            theirs._cpp_rows_region(), "join")       # noqa: SLF001

    monkeypatch.setattr(cppcmds, "_rows_joined", watching)
    x, y = a & b, a - b
    # the booleans deep (the floor at 0); the join of their small answers
    # flat, as OpenTestChip's diode join is (the floor as shipped)
    monkeypatch.setattr(cppcmds, "_DEEP_PAIR_FLAT_FLOOR", FLOOR)
    joined = x.join(y)
    got = joined._cpp_rows_handle().rings()        # noqa: SLF001
    assert made == [True], "both operands are deep answers: the join moves their rows"
    monkeypatch.setattr(cppcmds, "_rows_joined", copying)
    want = x.join(y)._cpp_rows_handle().rings()     # noqa: SLF001
    assert _same_rings(got, want)
    assert int(joined.area().value) == int(x.area().value) + int(y.area().value)
