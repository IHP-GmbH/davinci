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
"""The edge-pair tables a hierarchical check appends and tiles, against the reference bodies, and their scaling."""
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier, _kernel
from davinci.arrays import EdgePairArray
from davinci.settings import settings

pytestmark = pytest.mark.host

WIDE = 1 << 62
NAMES = tuple(f"{side}_{axis}{n}" for side in "ab" for n in (1, 2) for axis in "xy")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def ref_with_pairs(first, second, layer):
    """The reference body of ``_with_pairs`` (67173255): the layer's two edge tables, each appended to a pass's."""
    theirs = _kernel.hier_pair_columns(layer.edge_pair_array, False)
    return (_kernel.p7_concat((first, theirs[0]), width=4),
            _kernel.p7_concat((second, theirs[1]), width=4))


def ref_owned(layer, tile):
    """The reference body of the end of ``_hier_tile_pairs`` (67173255): the answer's tables, then the tile's pairs."""
    first, second = _kernel.hier_pair_columns(layer.edge_pair_array, False)
    return _kernel.p7_owned_pairs(first, second, tile)


def tables(count, seed, low=-1000, high=1000):
    rng = np.random.default_rng(seed)
    return (rng.integers(low, high, (count, 4)).astype(np.int64),
            rng.integers(low, high, (count, 4)).astype(np.int64))


def packed_layer(first, second, wide=True):
    """A layer whose edge-pair answer is the CPU pair owner a distance check returns: int64-stored (an OASIS
    answer) or, ``wide=False``, int32-stored (a GDS answer: the route's ``_width(layout) is np.int64`` is false)."""
    a = _kernel.port_p3_gather(first.ravel(), np.arange(first.size), _owned=True)
    b = _kernel.port_p3_gather(second.ravel(), np.arange(second.size), _owned=True)
    layer = SimpleNamespace(edge_pair_array=EdgePairArray._from_native(_kernel._p3_marker_pairs(a, b, wide)))
    assert _kernel._p8_packed_pair_owner(layer.edge_pair_array) is not None
    return layer


def packed_narrow_layer(first, second):
    """``packed_layer`` on an int32-stored owner, whose view yields narrow columns (int32-range values only)."""
    return packed_layer(first, second, wide=False)


def plain_layer(first, second):
    """A layer whose edge-pair answer holds eight host columns (no pair owner)."""
    cols = tuple(first[:, i].copy() for i in range(4)) + tuple(second[:, i].copy() for i in range(4))
    layer = SimpleNamespace(edge_pair_array=EdgePairArray(*cols))
    assert _kernel._p8_packed_pair_owner(layer.edge_pair_array) is None
    return layer


LAYERS = [packed_layer, packed_narrow_layer, plain_layer]
WIDE_LAYERS = [packed_layer, plain_layer]   # values past int32, which an int32-stored owner cannot hold
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def outcome(call):
    try:
        return "ok", call()
    except Exception as err:  # noqa: BLE001 -- the error class and text are the compared value
        return type(err), str(err)


def same_tables(got, want):
    assert len(got) == len(want) == 2
    for a, b in zip(got, want):
        assert a.dtype == b.dtype == np.int64
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b, strict=True)


def same_outcome(got, want):
    assert got[0] == want[0]
    if want[0] == "ok":
        same_tables(got[1], want[1])
    else:
        assert got[1] == want[1]


# ------------------------------------------------------------------ appended tables

@pytest.mark.parametrize("make", LAYERS)
@pytest.mark.parametrize("rows_first,rows_second,pairs", [
    (0, 0, 0), (0, 0, 3), (4, 4, 0), (1, 1, 1), (7, 2, 5), (0, 5, 5), (3, 0, 1), (5000, 5000, 5000)])
def test_appended_pairs_match_the_reference(make, rows_first, rows_second, pairs):
    first, second = tables(rows_first, 1)[0], tables(rows_second, 2)[1]
    layer = make(*tables(pairs, 3))
    want = ref_with_pairs(first, second, layer)
    same_tables(hier._with_pairs(first, second, layer), want)
    # the tables are the pass's rows, then the answer's
    mine = tables(pairs, 3)
    np.testing.assert_array_equal(want[0], np.concatenate((first, mine[0])))
    np.testing.assert_array_equal(want[1], np.concatenate((second, mine[1])))


@pytest.mark.parametrize("make", WIDE_LAYERS)
def test_appended_pairs_with_extreme_coordinates(make):
    extreme = np.array([[-WIDE, WIDE, -(1 << 31), (1 << 31) - 1], [WIDE - 1, -WIDE, 0, 7]], dtype=np.int64)
    layer = make(extreme, extreme[::-1].copy())
    same_tables(hier._with_pairs(extreme, extreme, layer), ref_with_pairs(extreme, extreme, layer))


def test_appended_pairs_at_the_int32_limits_of_a_narrow_owner():
    # an int32-stored answer at both int32 limits, appended to wide pass tables: the answer's narrow columns are
    # widened into the int64 tables unchanged
    limits = np.array([[INT32_MIN, INT32_MAX, 0, -1], [INT32_MAX, INT32_MIN, 7, INT32_MIN],
                       [INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN]], dtype=np.int64)
    layer = packed_narrow_layer(limits, limits[::-1].copy())
    passes = np.array([[-WIDE, WIDE, 1, 2]], dtype=np.int64)
    want = ref_with_pairs(passes, passes, layer)
    same_tables(hier._with_pairs(passes, passes, layer), want)
    np.testing.assert_array_equal(want[0][1:], limits)
    np.testing.assert_array_equal(want[1][1:], limits[::-1])


@pytest.mark.parametrize("make", LAYERS)
def test_appended_pairs_inputs_as_the_callers_give_them(make):
    big, other = tables(6, 4)[0], tables(6, 5)[0]
    layer = make(*tables(3, 6))
    both = np.hstack((big, other))
    inputs = [(both[:, :4], both[:, 4:]),                       # strided halves of one table
              (both[:, :4].tolist(), both[:, 4:].tolist()),     # lists
              (big.astype(np.int32), other.astype(np.int32)),   # narrower dtype
              (np.asfortranarray(big), np.asfortranarray(other))]
    for first, second in inputs:
        same_outcome(outcome(lambda: hier._with_pairs(first, second, layer)),
                     outcome(lambda: ref_with_pairs(first, second, layer)))


@pytest.mark.parametrize("make", LAYERS)
@pytest.mark.parametrize("shape_first,shape_second", [
    ((3, 5), (3, 4)), ((3, 4), (2, 3)), ((3, 5), (2, 3)), ((12,), (3, 4)), ((3, 4), (12,))])
def test_appended_pairs_refusals(make, shape_first, shape_second):
    layer = make(*tables(2, 7))
    first, second = np.zeros(shape_first, dtype=np.int64), np.zeros(shape_second, dtype=np.int64)
    want = outcome(lambda: ref_with_pairs(first, second, layer))
    assert want[0] is ValueError
    same_outcome(outcome(lambda: hier._with_pairs(first, second, layer)), want)


def test_appended_pairs_error_order():
    # the answer's columns are read before either table is checked
    arr = SimpleNamespace(**dict.fromkeys(NAMES, [1]))
    del arr.b_y2
    layer = SimpleNamespace(edge_pair_array=arr)
    bad = np.zeros((3, 5), dtype=np.int64)
    want = outcome(lambda: ref_with_pairs(bad, bad, layer))
    assert want[0] is AttributeError and "b_y2" in want[1]
    same_outcome(outcome(lambda: hier._with_pairs(bad, bad, layer)), want)
    # with the columns restored, either table alone is refused with the reference's text
    arr.b_y2 = [1]
    good = np.zeros((2, 4), dtype=np.int64)
    short = np.zeros((2, 3), dtype=np.int64)
    for first, second in ((bad, good), (good, short)):
        got = outcome(lambda: hier._with_pairs(first, second, layer))
        assert got == outcome(lambda: ref_with_pairs(first, second, layer)) \
            == (ValueError, "concatenated column dimensions differ")
    # a packed answer reads the same way
    layer = packed_layer(*tables(2, 8))
    same_outcome(outcome(lambda: hier._with_pairs(bad, np.zeros((2, 3), dtype=np.int64), layer)),
                 outcome(lambda: ref_with_pairs(bad, np.zeros((2, 3), dtype=np.int64), layer)))


# ------------------------------------------------------------------ the tile's pairs

TILES = [(-10000, -10000, 10000, 10000), (0, 0, 0, 0), (0, 0, 1, 1), (-500, -500, 0, 0), (0, -2000, 400, 2000),
         (5, 5, 5, 100), (100, 100, -100, -100), (-WIDE, -WIDE, WIDE, WIDE), (-(1 << 63), -(1 << 63), (1 << 63) - 1, (1 << 63) - 1)]


@pytest.mark.parametrize("make", LAYERS)
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("pairs", [0, 1, 9, 5000])
def test_owned_pairs_match_the_reference(make, tile, pairs):
    layer = make(*tables(pairs, 11))
    same_tables(_kernel.distance_owned_pairs(layer.edge_pair_array, tile), ref_owned(layer, tile))


def wrapped(a, b):
    return ((a + b + (1 << 63)) % (1 << 64)) - (1 << 63)


def test_owned_pairs_on_the_tile_edges_of_a_narrow_owner():
    # an int32-stored answer: the tile-edge rows, and rows at the int32 limits whose doubled midpoints (the sums
    # of their end coordinates) lie past int32 -- the comparison is the wide one, as on the base's int64 tables
    first = np.array([[10, 10, 10, 10], [10, 5, 10, 5], [9, 10, 10, 10], [5, 5, 14, 14],
                      [INT32_MAX, 0, INT32_MAX, 0], [INT32_MIN, 0, INT32_MIN, 0], [INT32_MAX, INT32_MIN, INT32_MAX, 0],
                      [INT32_MIN, INT32_MAX, INT32_MIN, INT32_MAX]], dtype=np.int64)
    second = first // 2
    layer = packed_narrow_layer(first, second)
    for tile in ((10, 10, 11, 11), (10, 5, 10, 6), (9, 5, 10, 11), (0, 0, 20, 20),
                 (INT32_MAX, 0, INT32_MAX + 1, 1), (INT32_MIN, 0, 0, 1),
                 (INT32_MIN, INT32_MIN, INT32_MAX, INT32_MAX), (INT32_MIN, INT32_MIN, INT32_MAX + 1, INT32_MAX + 1),
                 (-(1 << 63), -(1 << 63), (1 << 63) - 1, (1 << 63) - 1)):
        got = _kernel.distance_owned_pairs(layer.edge_pair_array, tile)
        same_tables(got, ref_owned(layer, tile))
        keep = [r for r in range(len(first))
                if 2 * tile[0] <= int(first[r, 0]) + int(first[r, 2]) < 2 * tile[2]
                and 2 * tile[1] <= int(first[r, 1]) + int(first[r, 3]) < 2 * tile[3]]
        np.testing.assert_array_equal(got[0], first[keep].reshape(-1, 4))
        np.testing.assert_array_equal(got[1], second[keep].reshape(-1, 4))


@pytest.mark.parametrize("make", WIDE_LAYERS)
def test_owned_pairs_on_the_tile_edges_and_wrapped_midpoints(make):
    # the doubled midpoint (sum of the end coordinates) on a tile's lower bound is kept and on its upper bound is
    # dropped; sums past int64 wrap before the comparison
    first = np.array([[10, 10, 10, 10], [10, 5, 10, 5], [9, 10, 10, 10], [5, 5, 14, 14],
                      [WIDE, 0, WIDE, 0], [-WIDE, 0, -WIDE, 0], [WIDE + (WIDE >> 1), 0, WIDE, 0]], dtype=np.int64)
    second = first + 1
    layer = make(first, second)
    for tile in ((10, 10, 11, 11), (10, 5, 10, 6), (9, 5, 10, 11), (0, 0, 20, 20), (-WIDE, 0, 0, 1),
                 (0, 0, WIDE, 1), (-(1 << 63), 0, (1 << 63) - 1, 1)):
        got = _kernel.distance_owned_pairs(layer.edge_pair_array, tile)
        same_tables(got, ref_owned(layer, tile))
        keep = [r for r in range(len(first))
                if 2 * tile[0] <= wrapped(int(first[r, 0]), int(first[r, 2])) < 2 * tile[2]
                and 2 * tile[1] <= wrapped(int(first[r, 1]), int(first[r, 3])) < 2 * tile[3]]
        np.testing.assert_array_equal(got[0], first[keep].reshape(-1, 4))
        np.testing.assert_array_equal(got[1], second[keep].reshape(-1, 4))


@pytest.mark.parametrize("make", LAYERS)
def test_owned_pairs_tile_forms_and_refusals(make):
    layer = make(*tables(20, 12))
    for tile in ((-5, -5, 5, 5), [-5, -5, 5, 5], np.array([-5, -5, 5, 5], dtype=np.int64),
                 np.array([-5, -5, 5, 5], dtype=np.int32), [0, 0, 1], (0, 0, 1, 1, 1), [], [[0, 0, 1, 1]],
                 np.array([[0, 0], [1, 1]], dtype=np.int64), (0.5, 0, 1, 1)):
        same_outcome(outcome(lambda: _kernel.distance_owned_pairs(layer.edge_pair_array, tile)),
                     outcome(lambda: ref_owned(layer, tile)))
    bad = outcome(lambda: ref_owned(layer, [0, 0, 1]))
    assert bad == (ValueError, "pair rows or tile dimensions differ")


def test_owned_pairs_error_order():
    # the answer's columns are read before the tile is checked
    arr = SimpleNamespace(**dict.fromkeys(NAMES, [1]))
    del arr.b_y2
    want = outcome(lambda: ref_owned(SimpleNamespace(edge_pair_array=arr), [0, 0, 1]))
    assert want[0] is AttributeError and "b_y2" in want[1]
    same_outcome(outcome(lambda: _kernel.distance_owned_pairs(arr, [0, 0, 1])), want)


# ------------------------------------------------------------------ the native path answers

@pytest.mark.parametrize("make", [packed_layer, packed_narrow_layer])
def test_a_packed_answer_never_takes_the_host_tables(monkeypatch, make):
    first, second = tables(6, 13)
    layer = make(*tables(40, 14))
    tile = (-300, -300, 300, 300)
    want_append = ref_with_pairs(first, second, layer)
    want_owned = ref_owned(layer, tile)

    def host(*args, **kwargs):
        raise AssertionError("a packed answer must not be exported to host tables")

    for name in ("hier_pair_columns", "p7_concat", "p7_owned_pairs"):
        monkeypatch.setattr(_kernel, name, host)
    same_tables(hier._with_pairs(first, second, layer), want_append)
    same_tables(_kernel.distance_owned_pairs(layer.edge_pair_array, tile), want_owned)
    assert want_owned[0].shape[0] > 0
