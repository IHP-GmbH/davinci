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
"""``net_components`` reads a plain stack where it lies, and answers and refuses as with a copy.

The net extraction hands the kernel the stack's flat copies as plain NumPy columns. A call
whose arguments convert without running code -- a list or tuple of ``(x, y, sizes)`` ndarrays
and pairs that are tuples of two ints -- reads their int64 sizes and wide coordinates where they
lie, as release 1.3.1 did; any other argument keeps the copies the call owns, because converting
it could change a column already checked. Both forms must give the same labels, the same report
and the same refusals in the same order, and neither may write the caller's columns.
"""

import numpy as np
import pytest

from davinci import _kernel


class _Stack(list):
    """A list subclass: a stack the call does not take as plain, so it copies its columns."""


def _boxes(count, dx, dy, dtype):
    """``count`` 200 x 100 boxes on a 300-dbu pitch, moved by (dx, dy): one layer's stream."""
    k = np.arange(count, dtype=np.int64)
    x0, y0 = k * 300 + dx, np.full(count, dy, dtype=np.int64)
    xs = np.stack([x0, x0, x0 + 200, x0 + 200], axis=1).ravel().astype(dtype)
    ys = np.stack([y0, y0 + 100, y0 + 100, y0], axis=1).ravel().astype(dtype)
    return xs, ys, np.full(count, 4, dtype=np.int64)


def _layers(dtype):
    """Three layers: the middle one bridges neighbours of the first, the third stands apart."""
    return [_boxes(40, 0, 0, dtype), _boxes(39, 150, 50, dtype), _boxes(10, 0, 5000, dtype)]


def _outcome(call):
    """``("answer", labels, report)`` or ``(error class, text)``."""
    try:
        labels, report = call()
    except Exception as error:  # noqa: BLE001 -- the refusal is what is compared
        return type(error), str(error)
    stable = {key: report[key] for key in ("nets", "indexed_rings")}
    return "answer", np.asarray(labels).tolist(), stable


PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1)]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_plain_stack_labels_as_a_copied_one(dtype, threads):
    layers = _layers(dtype)
    before = [tuple(column.copy() for column in layer) for layer in layers]
    plain = _outcome(lambda: _kernel.net_components(layers, PAIRS, threads))
    assert plain[0] == "answer" and plain[2]["nets"] == 1 + 10   # one bridged net, ten lone boxes
    assert _outcome(lambda: _kernel.net_components(_Stack(layers), PAIRS, threads)) == plain
    assert _outcome(lambda: _kernel.net_components(layers, set(PAIRS), threads)) == plain
    for layer, kept in zip(layers, before):     # neither form writes the caller's columns
        assert all(np.array_equal(column, copy) for column, copy in zip(layer, kept))


def _broken(kind, dtype):
    """A stack whose second layer the call refuses, by the refusal named."""
    layers = _layers(dtype)
    xs, ys, sizes = layers[1]
    if kind == "negative size":
        sizes = sizes.copy()
        sizes[3], sizes[4] = -4, 12
    elif kind == "large ring":
        sizes = sizes.copy()
        sizes[0] = xs.shape[0] + 4
    elif kind == "total":
        sizes = sizes[:-1].copy()
    elif kind == "coordinate":
        xs = xs.astype(np.int64)
        ys = ys.astype(np.int64)
        xs[5] = 1 << 61
    layers[1] = (xs, ys, sizes)
    return layers


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("kind", ["negative size", "large ring", "total", "coordinate"])
def test_a_plain_stack_is_refused_as_a_copied_one(dtype, kind):
    layers = _broken(kind, dtype)
    plain = _outcome(lambda: _kernel.net_components(layers, PAIRS, 2))
    assert plain[0] in (ValueError, OverflowError), plain
    assert _outcome(lambda: _kernel.net_components(_Stack(layers), PAIRS, 2)) == plain


def test_a_pair_past_the_layers_is_refused_after_the_columns_alike():
    layers = _layers(np.int64)
    pairs = PAIRS + [(0, 3)]
    plain = _outcome(lambda: _kernel.net_components(layers, pairs, 1))
    assert plain == (IndexError, "net_components: the pair (0, 3) names a layer past the 3 given")
    assert _outcome(lambda: _kernel.net_components(_Stack(layers), pairs, 1)) == plain
