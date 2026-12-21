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
"""The streaming OASIS writer's admission: one layer converted and written at a time.

``write_oasis`` converts each layer's columns with one native call (``facade_column``) and hands
the layer to the native writer before it asks the caller's iterable for the next one. Checked by
reading the file back: rows, widths, an empty layer beside populated ones and a polygon past the
8,190-point GDS cap.
"""

import numpy as np
import pytest

import davinci
from davinci.writer import write_oasis


def staircase(steps, scale=10):
    """A ring of ``2 * steps + 2`` corners, no three collinear."""
    points = [(0, 0)]
    for i in range(steps):
        points += [(i, i + 1), (i + 1, i + 1)]
    points.append((steps, 0))
    x, y = np.array(points, np.int64).T * scale
    return x, y


def canonical(x, y, sizes):
    """Rings as sorted tuples, each started at its least vertex in either direction."""
    out, start = [], 0
    for count in np.asarray(sizes).tolist():
        ring = list(zip(np.asarray(x)[start:start + count].tolist(), np.asarray(y)[start:start + count].tolist()))
        start += count
        rotations = [tuple(r[k:] + r[:k]) for r in (ring, ring[::-1]) for k in range(len(r))]
        out.append(min(rotations))
    return sorted(out)


def boxes(count, dtype, step=3000):
    """``count`` 1x2 um boxes, every other column entry dropped by a stride."""
    x = np.zeros(8 * count, dtype)
    y = np.zeros(8 * count, dtype)
    for i in range(count):
        x[8 * i:8 * i + 8:2] = [i * step, i * step + 1000, i * step + 1000, i * step]
        y[8 * i:8 * i + 8:2] = [0, 0, 2000, 2000]
    return x[::2], y[::2], np.full(count, 4, np.int64)


def test_layers_round_trip_through_the_file(tmp_path):
    path = str(tmp_path / "out.oas")
    big_x, big_y = staircase(5000)
    x32, y32, sizes32 = boxes(3, np.int32)
    x64, y64, sizes64 = boxes(2, np.int64, step=-4000)
    layers = [(1, 0, x32, y32, sizes32), (2, 0, np.array([], np.int32), np.array([], np.int32), np.array([], np.int64)),
              (3, 5, x64, y64, sizes64[::1]), (4, 0, big_x, big_y, np.array([len(big_x)], np.int64))]
    written = write_oasis(path, "TOP", 1000, iter(layers))
    assert written == 3 + 2 + 1
    layout = davinci.Layout(path)
    for number, datatype, x, y, sizes in layers:
        if not len(sizes):
            assert layout.read_layer(number, datatype).size == 0
            continue
        rows = layout.read_layer(number, datatype).raw().row_vertices()
        assert canonical(*rows[:3]) == canonical(x, y, sizes)
    assert len(big_x) > 8190


def test_the_layers_are_asked_for_one_at_a_time(tmp_path):
    path = str(tmp_path / "stream.oas")
    log = []
    x, y, sizes = boxes(2, np.int32)

    def layers():
        log.append("first asked")
        yield 1, 0, x, y, sizes
        log.append("second asked")
        raise RuntimeError("the caller's iterable failed")

    with pytest.raises(RuntimeError, match="the caller's iterable failed"):
        write_oasis(path, "TOP", 1000, layers())
    assert log == ["first asked", "second asked"]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_strided_columns_keep_their_width(tmp_path, dtype):
    path = str(tmp_path / "strided.oas")
    x, y, sizes = boxes(4, dtype)
    assert not x.flags.c_contiguous
    assert write_oasis(path, "TOP", 1000, [(7, 0, x, y, sizes)]) == 4
    rows = davinci.Layout(path).read_layer(7, 0).raw().row_vertices()
    assert canonical(*rows[:3]) == canonical(x, y, sizes)
