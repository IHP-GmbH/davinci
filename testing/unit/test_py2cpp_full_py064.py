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
"""The edge xor of the layer boolean in one native call, against the reference composition (67173255)."""
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.settings import settings

import _gdsgen as G

pytestmark = pytest.mark.host

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def base_xor(mine, theirs):
    """The reference body's edge xor (``Mixin._cpp_boolean``, 67173255): three native calls."""
    left = _kernel.port_p2_edges(mine, theirs, "not")
    right_part = _kernel.port_p2_edges(theirs, mine, "not")
    return _kernel.port_p2_edges(left, right_part, "or")


def edges(rows, key=1 << 16):
    return _kernel.Edges.from_rows(key, np.asarray(rows, dtype=np.int64).reshape(-1, 4))


def random_rows(rng, count, step=50, span=20, sloped=0.3):
    """Edge rows on a coarse grid, so collinear overlaps, shared ends and duplicates are common."""
    a = rng.integers(0, span, (count, 2)) * step
    b = a.copy()
    axis = rng.random(count) >= sloped
    horizontal = rng.random(count) < 0.5
    length = rng.integers(1, 6, count) * step
    b[axis & horizontal, 0] += length[axis & horizontal]
    b[axis & ~horizontal, 1] += length[axis & ~horizontal]
    b[~axis] += rng.integers(-3, 4, (int((~axis).sum()), 2)) * step
    keep = (a != b).any(axis=1)
    return np.hstack((a, b))[keep]


def same(got, want):
    g, w = got.rows(), want.rows()
    assert g.dtype == w.dtype and g.shape == w.shape
    np.testing.assert_array_equal(g, w, strict=True)
    assert got.count() == want.count()


@pytest.mark.parametrize("seed", range(30))
def test_xor_matches_the_reference_on_random_sets(seed):
    rng = np.random.default_rng(seed)
    mine, theirs = edges(random_rows(rng, int(rng.integers(0, 60)))), edges(random_rows(rng, int(rng.integers(0, 60))))
    same(_kernel.port_p2_edges(mine, theirs, "xor"), base_xor(mine, theirs))


@pytest.mark.parametrize("left,right", [
    ([], []),
    ([], [[0, 0, 100, 0]]),
    ([[0, 0, 100, 0]], []),
    ([[0, 0, 100, 0], [100, 0, 100, 100]], [[0, 0, 100, 0], [100, 0, 100, 100]]),   # identical: nothing
    ([[0, 0, 100, 0]], [[50, 0, 150, 0]]),                                         # a collinear overlap
    ([[0, 0, 100, 0]], [[100, 0, 0, 0]]),                                          # the same edge, reversed
    ([[0, 0, 100, 0], [0, 0, 100, 0]], [[0, 0, 100, 0]]),                          # a duplicate
    ([[0, 0, 100, 100]], [[50, 50, 150, 150]]),                                    # sloped, collinear
    ([[0, 0, 100, 100]], [[0, 100, 100, 0]]),                                      # crossing
    ([[INT32_MIN, INT32_MIN, INT32_MAX, INT32_MIN]], [[0, INT32_MIN, INT32_MAX, INT32_MIN]]),
    ([[INT32_MIN, 0, INT32_MIN, INT32_MAX]], [[INT32_MIN, INT32_MIN, INT32_MIN, INT32_MAX]]),
])
def test_xor_matches_the_reference_on_edge_cases(left, right):
    mine, theirs = edges(left), edges(right)
    same(_kernel.port_p2_edges(mine, theirs, "xor"), base_xor(mine, theirs))
    same(_kernel.port_p2_edges(theirs, mine, "xor"), base_xor(theirs, mine))


def test_xor_keeps_the_first_operands_layer_key_and_leaves_the_operands_unchanged():
    rng = np.random.default_rng(99)
    mine, theirs = edges(random_rows(rng, 40), key=7 << 16), edges(random_rows(rng, 40), key=9 << 16)
    before = (mine.rows().copy(), theirs.rows().copy())
    got = _kernel.port_p2_edges(mine, theirs, "xor")
    assert got.layer_key == base_xor(mine, theirs).layer_key == mine.layer_key
    np.testing.assert_array_equal(mine.rows(), before[0], strict=True)
    np.testing.assert_array_equal(theirs.rows(), before[1], strict=True)


def test_an_unknown_operation_is_still_refused():
    with pytest.raises(ValueError, match="unknown edge operation"):
        _kernel.port_p2_edges(edges([]), edges([]), "nand")


def edge_layers(tmp_path):
    box = lambda layer, x0, y0, x1, y1: G.boundary(layer, 0, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])  # noqa: E731
    path = tmp_path / "two.gds"
    path.write_bytes(G.library(G.structure("TOP", box(1, 0, 0, 1000, 1000) + box(1, 2000, 0, 2600, 500)
                                           + box(2, 500, 0, 1500, 1000) + box(2, 2000, 0, 2600, 500))))
    layout = davinci.Layout(str(path))
    return layout.read_layer(1, 0).to_edges(), layout.read_layer(2, 0).to_edges()


def test_the_layer_xor_takes_one_native_call_and_answers_as_the_reference(tmp_path, monkeypatch):
    from davinci.cpproute import CppLayer

    a, b = edge_layers(tmp_path)
    want = base_xor(a._cpp_edges(), CppLayer.adopt(b)._cpp_edges())
    calls = []
    native = _kernel.port_p2_edges

    def spy(first, second, operation):
        calls.append(operation)
        return native(first, second, operation)

    monkeypatch.setattr(_kernel, "port_p2_edges", spy)
    got = a.xor(b)
    assert calls == ["xor"]
    assert want.count() > 0
    same(got._cpp_edges(), want)
