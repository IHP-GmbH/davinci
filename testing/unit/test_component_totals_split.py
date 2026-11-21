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
"""1.2.0's Manhattan / sloped split of the antenna totals, on the compiled route.

When a layer holds a sloped copy the sweep refuses it; 1.2.0 then swept the
Manhattan copies M and merged only the sloped copies B and the Manhattan copies
S near them (``|M| - |S| + |B u S|``). ``_kernel.component_ring_split`` classes
the rings (1.2.0's ``sloped_copies`` / ``copies_near_sloped`` rule) and
``_port_p5_cmds.split_totals`` sums the three parts. What is pinned: the
classes on 1.2.0's own scene; the totals equal the whole layer's merge, the
area value for value and the perimeter within one dbu (1.2.0's contract); the
merge is COUNTED (W324) and receives B u S alone -- the triangle and its two
boxes out of a power net of 400; ``component_totals`` takes the split, not the
whole-layer merge, when the sweep refuses.
"""

import numpy as np
import pytest

from davinci import _kernel
from davinci import _port_p5_cmds as P5


def _box(x0, y0, x1, y1):
    """An axis box as a point list."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _stream(rings, comp):
    """int32 columns, int64 sizes and components of point lists."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return x, y, sizes, np.asarray(comp, dtype=np.int64)


def _whole(x, y, sizes, comp, n_comp):
    """The whole layer's per-net merge totals (the port's former fallback)."""
    got = _kernel.port_p5_net_geometry(x, y, sizes, comp, n_comp, True, geometry=False)
    return np.asarray(got[2]), np.asarray(got[3])


def test_the_near_copies_are_the_same_net_within_one_dbu():
    """1.2.0's scene: near a sloped copy's box -- a box overlapping it, one touching its corner, one a dbu away;
    not one two dbu away, nor another net's box over it, nor the sloped copy itself."""
    tri = [(10, 10), (20, 10), (10, 20)]
    rings = [tri, _box(15, 15, 30, 30), _box(20, 20, 25, 25), _box(21, 12, 25, 15), _box(22, 12, 25, 15),
             _box(12, 12, 14, 14)]
    x, y, sizes, comp = _stream(rings, [0, 0, 0, 0, 0, 1])
    sloped, near = _kernel.component_ring_split(x, y, sizes, comp)
    assert sloped.tolist() == [1, 0, 0, 0, 0, 0]
    assert near.tolist() == [0, 1, 1, 1, 0, 0]


def test_one_sloped_copy_takes_only_its_neighbours_to_the_merge():
    """1.2.0's scene: a power net of 400 abutting boxes with one triangle over two of them, beside a net of boxes
    one of which lies over the triangle -- the merge receives the triangle and the two boxes (counted), and the
    totals are the whole merge's value for value."""
    rings = [_box(10 * i, 0, 10 * i + 10, 10) for i in range(400)]
    rings.append([(5, 2), (17, 8), (9, 9)])
    comp = [0] * 401
    rings += [_box(0, 40 + 10 * i, 8, 48 + 10 * i) for i in range(30)]
    rings.append(_box(6, 3, 12, 9))
    comp += [1] * 31
    x, y, sizes, comp = _stream(rings, comp)
    before = dict(P5.SPLIT_COUNTS)
    got = P5.split_totals((x, y, sizes), comp, 2, True)
    assert P5.SPLIT_COUNTS["calls"] == before["calls"] + 1
    assert P5.SPLIT_COUNTS["merged_rings"] - before["merged_rings"] == 3
    whole = _whole(x, y, sizes, comp, 2)
    np.testing.assert_array_equal(got[0], whole[0])
    np.testing.assert_array_equal(got[1], whole[1])


def _sloped_scene(seed):
    """1.2.0's scene: components of overlapping boxes with several triangles each."""
    rng = np.random.default_rng(seed)
    rings, comp = [], []
    for c in range(12):  # loop-ok: fixture
        ox, oy = int(rng.integers(0, 300)), int(rng.integers(0, 300))
        for _ in range(int(rng.integers(4, 30))):  # loop-ok: fixture
            x0, y0 = ox + int(rng.integers(0, 120)), oy + int(rng.integers(0, 120))
            rings.append(_box(x0, y0, x0 + int(rng.integers(1, 40)), y0 + int(rng.integers(1, 40))))
            comp.append(c)
        for _ in range(int(rng.integers(0, 4))):  # loop-ok: fixture
            p = [(ox + int(rng.integers(0, 150)), oy + int(rng.integers(0, 150))) for _ in range(3)]
            if (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) == (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]):
                continue
            rings.append(p)
            comp.append(c)
    return _stream(rings, comp)


def _klayout(x, y, sizes, comp, n_comp):
    """klayout.db's merged area and perimeter per component (the oracle)."""
    import klayout.db as kdb

    starts = np.concatenate([[0], np.cumsum(sizes)])
    regions = [kdb.Region() for _ in range(n_comp)]
    for r in range(len(sizes)):  # loop-ok: oracle
        points = [kdb.Point(int(x[v]), int(y[v])) for v in range(starts[r], starts[r + 1])]  # loop-ok: oracle
        regions[int(comp[r])].insert(kdb.Polygon(points))
    for region in regions:  # loop-ok: oracle
        region.merge()
    return (np.array([region.area() for region in regions]),  # loop-ok: oracle
            np.array([region.perimeter() for region in regions]))  # loop-ok: oracle


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("budget", [0, 16])
def test_split_totals_are_as_exact_as_the_whole_merge(seed, budget, monkeypatch):
    """Against klayout.db (the oracle): per component the split's area and perimeter are no further from KLayout's
    than the whole layer's merge is (within one dbu^2 / dbu more), and equal the whole merge wherever it is
    KLayout's; the merge read fewer rings than the scene -- batched or not. (A sloped crossing is rounded by each
    merge that meets it: on seed 8 the whole merge answers 8,515 for KLayout's 8,491, the split 8,500 -- its
    B u S merge rounds fewer crossings. 1.2.0 noted two merges of one sloped scene differ by up to 11 dbu^2.)"""
    monkeypatch.setattr(P5, "totals_batch_vertices", lambda vertices: budget)
    x, y, sizes, comp = _sloped_scene(seed)
    before = P5.SPLIT_COUNTS["merged_rings"]
    got = P5.split_totals((x, y, sizes), comp, 12, True)
    merged = P5.SPLIT_COUNTS["merged_rings"] - before
    whole = _whole(x, y, sizes, comp, 12)
    oracle = _klayout(x, y, sizes, comp, 12)
    for k in (0, 1):  # loop-ok: area, perimeter
        split_off = np.abs(np.asarray(got[k]) - oracle[k])
        whole_off = np.abs(whole[k] - oracle[k])
        assert (split_off <= whole_off + 1).all(), (k, got[k], whole[k], oracle[k])
        exact = whole_off == 0
        assert (np.abs(np.asarray(got[k])[exact] - whole[k][exact]) <= k).all()
    assert 0 < merged < len(sizes)
    area_only = P5.split_totals((x, y, sizes), comp, 12, False)
    np.testing.assert_array_equal(area_only[0], got[0])
    assert not np.asarray(area_only[1]).any()


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_the_merged_share_in_batches_is_the_one_batch_answer(seed):
    """B u S forced across several batches of whole components (W324: counted) answers exactly what one batch does,
    and each component's merge is port_p5_net_geometry's -- area and perimeter value for value."""
    x, y, sizes, comp = _sloped_scene(seed)
    sloped, near = _kernel.component_ring_split(x, y, sizes, comp)
    rest = ((sloped | near) != 0).view(np.uint8)
    one = _kernel.component_merged_totals(x, y, sizes, comp, 12, True, take=rest)
    _kernel.merged_totals_batches(reset=True)
    many = _kernel.component_merged_totals(x, y, sizes, comp, 12, True, take=rest, batch_vertices=8)
    batches, most = _kernel.merged_totals_batches(reset=True)
    np.testing.assert_array_equal(many[0], one[0])
    np.testing.assert_array_equal(many[1], one[1])
    assert batches > 1
    keep = rest.astype(bool)
    on_vertex = np.repeat(keep, sizes)
    reference = _whole(x[on_vertex], y[on_vertex], sizes[keep], comp[keep], 12)
    np.testing.assert_array_equal(one[0], reference[0])
    np.testing.assert_array_equal(one[1], reference[1])
    # a component is never split: a batch holds at most the budget, or one component past it
    largest = int(np.bincount(comp[keep], weights=sizes[keep]).max())
    assert most <= max(8, largest)


def test_a_photonics_like_layer_is_merged_in_batches(monkeypatch):
    """Every copy sloped (an all-angle layer: B u S is the whole layer): the merge still goes batch by batch."""
    rng = np.random.default_rng(11)
    rings, comp = [], []
    for c in range(40):  # loop-ok: fixture
        ox, oy = 1000 * c, 0
        for _ in range(5):  # loop-ok: fixture
            rings.append([(ox + int(rng.integers(0, 50)), oy), (ox + 60, oy + int(rng.integers(5, 40))),
                          (ox + int(rng.integers(0, 30)), oy + 70)])
            comp.append(c)
    x, y, sizes, comp = _stream(rings, comp)
    monkeypatch.setattr(P5, "totals_batch_vertices", lambda vertices: 30)
    _kernel.merged_totals_batches(reset=True)
    got = P5.split_totals((x, y, sizes), comp, 40, True)
    batches, most = _kernel.merged_totals_batches(reset=True)
    whole = _whole(x, y, sizes, comp, 40)
    np.testing.assert_array_equal(got[0], whole[0])
    np.testing.assert_array_equal(got[1], whole[1])
    assert batches == 40 // 2 and most == 30  # 15 vertices a component, two components a batch


def test_a_manhattan_layer_is_not_split():
    """No sloped copy: the split answers None (the sweep answers such a layer itself)."""
    x, y, sizes, comp = _stream([_box(0, 0, 10, 10), _box(5, 5, 20, 20)], [0, 0])
    assert P5.split_totals((x, y, sizes), comp, 1, True) is None


def test_component_totals_takes_the_split_when_the_sweep_refuses(monkeypatch):
    """The route's `component_totals` (deep copies): a layer with a sloped copy is answered by the split, never by
    the whole layer's merge."""
    x, y, sizes, comp = _sloped_scene(1)
    copies = {"streams": [(x, y, sizes)], "cbounds": [0, len(sizes)], "comp": comp}
    whole = _whole(x, y, sizes, comp, 12)
    real = _kernel.port_p5_net_geometry

    def merge(xs, ys, ss, cs, *args, **kwargs):
        assert len(ss) < len(sizes), "the whole layer was handed to the merge"
        return real(xs, ys, ss, cs, *args, **kwargs)

    monkeypatch.setattr(_kernel, "port_p5_net_geometry", merge)
    got = P5.component_totals(copies, 0, 12, comp, True)
    np.testing.assert_array_equal(np.asarray(got[0]), whole[0])
    assert np.abs(np.asarray(got[1]) - whole[1]).max() <= 1
