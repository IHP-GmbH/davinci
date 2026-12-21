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
"""The component totals read plain columns where they lie, and answer and refuse as with a copy.

The per-net totals hand the kernel a layer's expanded copies and its labels as plain NumPy
columns. A call whose arguments are all NumPy arrays (exactly ndarray; ``take`` an array or None)
reads its int64 sizes, wide coordinates and labels where they lie; any other argument keeps the
copies the call owns, because converting it could change a column already checked. Both forms
must give the same totals, the same split and the same refusals, and neither may write the
caller's columns.
"""
import numpy as np
import pytest

from davinci import _kernel


class _Column(np.ndarray):
    """An ndarray subclass: a column the call does not take as plain, so it copies it."""


def _wrapped(column):
    return np.asarray(column).view(_Column)


def _boxes(count, dx, dy, dtype):
    """``count`` 200 x 100 boxes on a 300-dbu pitch, moved by (dx, dy): a layer's stream."""
    k = np.arange(count, dtype=np.int64)
    x0, y0 = k * 300 + dx, np.full(count, dy, dtype=np.int64)
    xs = np.stack([x0, x0, x0 + 200, x0 + 200], axis=1).ravel().astype(dtype)
    ys = np.stack([y0, y0 + 100, y0 + 100, y0], axis=1).ravel().astype(dtype)
    return xs, ys, np.full(count, 4, dtype=np.int64)


def _layer(dtype):
    """40 boxes in a row and 39 bridging them: every ring of one component but the last box."""
    a, b = _boxes(40, 0, 0, dtype), _boxes(39, 150, 50, dtype)
    xs, ys = np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
    sizes = np.concatenate([a[2], b[2]])
    comp = np.zeros(79, dtype=np.int64)
    comp[39] = 1                      # the last box of the row stands alone in component 1
    return xs, ys, sizes, comp


def _outcome(call):
    """``("answer", columns)`` or ``(error class, text)``."""
    try:
        got = call()
    except Exception as error:  # noqa: BLE001 -- the refusal is what is compared
        return type(error), str(error)
    if isinstance(got, str):
        return "refused", got
    return "answer", [np.asarray(column).tolist() for column in got]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("perimeter", [True, False])
def test_plain_columns_total_as_copied_ones(dtype, perimeter):
    xs, ys, sizes, comp = _layer(dtype)
    kept = [column.copy() for column in (xs, ys, sizes, comp)]
    plain = _outcome(lambda: _kernel.component_totals(xs, ys, sizes, comp, 2, perimeter))
    assert plain[0] == "answer"
    area, boundary = plain[1]
    assert area[1] == 200 * 100 and area[0] > 39 * 200 * 100     # the row and its bridges, merged
    assert boundary[1] == (600 if perimeter else 0)
    copied = _outcome(lambda: _kernel.component_totals(_wrapped(xs), _wrapped(ys), _wrapped(sizes),
                                                       _wrapped(comp), 2, perimeter))
    assert copied == plain
    assert _outcome(lambda: _kernel.component_totals(xs, ys, sizes, comp.tolist(), 2, perimeter)) == plain
    for column, before in zip((xs, ys, sizes, comp), kept):   # neither form writes the caller's columns
        assert np.array_equal(column, before)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_a_plain_split_and_merge_answer_as_copied_ones(dtype):
    xs, ys, sizes, comp = _layer(dtype)
    take = np.ones(79, dtype=np.uint8)
    take[:5] = 0
    for call in (lambda a, b, c, d: _kernel.component_ring_split(a, b, c, d),
                 lambda a, b, c, d: _kernel.component_merged_totals(a, b, c, d, 2, True, take=take)):
        plain = _outcome(lambda: call(xs, ys, sizes, comp))
        assert plain[0] == "answer"
        assert _outcome(lambda: call(_wrapped(xs), _wrapped(ys), _wrapped(sizes), _wrapped(comp))) == plain


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("kind", ["negative size", "total", "component", "read-only"])
def test_plain_columns_are_refused_as_copied_ones(dtype, kind):
    xs, ys, sizes, comp = _layer(dtype)
    if kind == "negative size":
        sizes = sizes.copy()
        sizes[3], sizes[4] = -4, 12
    elif kind == "total":
        sizes = sizes[:-1].copy()
        comp = comp[:-1].copy()
    elif kind == "component":
        comp = comp.copy()
        comp[7] = 2
    else:
        sizes = sizes.copy()
        sizes.setflags(write=False)
    plain = _outcome(lambda: _kernel.component_totals(xs, ys, sizes, comp, 2, True))
    assert plain[0] is ValueError, plain
    copied = _outcome(lambda: _kernel.component_totals(_wrapped(xs), _wrapped(ys), _wrapped(sizes),
                                                       _wrapped(comp), 2, True))
    assert copied == plain
