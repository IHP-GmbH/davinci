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
"""Area relation rows, kernel edge tables and distance marker columns."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy19 import FIELDS, KEY, refused, same
from test_py2cpp_full_cy21 import bounds, box, columns, merged, overlap


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _edges(groups):
    rows, owners = [], []
    for i, rings in enumerate(groups):
        for r in rings:
            path = r[::-1]
            for p, q in zip(path, path[1:] + path[:1]):
                if p != q:
                    rows.append((*p, *q))
                    owners.append(i)
    dtype = np.int64 if any(v < -2**31 or v >= 2**31 for row in rows for v in row) else np.int32
    return np.array(rows, dtype=dtype).reshape(-1, 4), np.array(owners, np.int32)


@pytest.mark.parametrize("offset", [0, -2**31, 2**31 - 30, 2**31, -2**35])
def test_kernel_edge_order_and_owner(offset):
    a, b = box(offset, 0, offset + 10, 9), box(offset + 20, 0, offset + 26, 12)
    hole = box(offset + 2, 2, offset + 4, 7)[::-1]
    a.insert(1, a[0])
    groups = [[a, hole], [b]]
    for chosen in [[], groups[:1], groups]:
        region = merged([ring for rings in chosen for ring in rings], np.int64)
        table, ids = _edges(chosen)
        got, owners = region.kernel_edges()
        same(got, table)
        same(owners, ids)
        coords, held_ids = region.kernel_edges(_native=True)
        del region
        same(coords.export(), table.ravel())
        same(held_ids.export(), ids)


@pytest.mark.parametrize("negate", [False, True])
def test_shared_area(negate):
    a, b = box(0, 0, 10, 10), box(20, 0, 24, 8)
    void = box(2, 2, 8, 8)[::-1]
    region = merged([a, void, b])
    for partners in [[], [box(3, 3, 5, 6)], [box(8, 4, 10, 6)], [box(10, 2, 20, 7)], [a, b]]:
        other = merged(partners)
        ids = []
        for i, (hull, holes) in enumerate([(a, [void]), (b, [])]):
            hits = [overlap(bounds(p), bounds(hull)) - sum(overlap(bounds(p), bounds(h)) for h in holes)
                    for p in partners]
            if any(v > 0 for v in hits) != negate:
                ids.append(i)
        want = np.array(ids, np.int64)
        same(region.rows_sharing_area(other, negate), want)
        same(region.rows_sharing_area(other, negate, _native=True).export(), want)
    raw = kernel.Region.from_rings(KEY, *columns([a, a]), merge=False)
    assert raw.rows_sharing_area(region, negate) is None


def _separation(a, b, distance, inclusive, dtype, permitted=True):
    # The boxes share their y interval. Only the right and left walls face the gap.
    x0, y0, x1, y1 = bounds(a)
    u0, v0, u1, v1 = bounds(b)
    assert x0 < x1 <= u0 < u1 and (y0, y1) == (v0, v1)
    pair = (x1, y1, x1, y0, u0, v0, u0, v1)
    hits = [pair] if permitted and u0 - x1 < distance + inclusive else []
    return np.array(hits, dtype=dtype).reshape(-1, 8).T


@pytest.mark.parametrize("wide,offset", [(False, 0), (False, -2**31), (True, 2**33)])
@pytest.mark.parametrize("mode", ["any", "same", "different"])
def test_distance_order_threshold_and_nets(wide, offset, mode):
    a, b = box(offset, 0, offset + 20, 10), box(offset + 25, 0, offset + 60, 10)
    left, right = merged([a], np.int64), merged([b], np.int64)
    pin = kernel.facade_column(np.array([18], np.int32), _native=True)
    for value, inclusive in [(5, False), (5, True)]:
        args = (right, "empty", "empty", "two_layer", value, inclusive, True, "projection",
                90., "never", 0, -1, False, True, wide)
        opts = dict(net_match=mode, subject_nets=pin, partner_nets=np.array([18], dtype=">i4"))
        want = _separation(a, b, value, inclusive, np.int64 if wide else np.int32, mode != "different")
        same(left.distance_pairs(*args, **opts), want)
        held = left.distance_pairs(*args, **opts, _native=True)
        same(np.stack([getattr(held, k) for k in FIELDS]), want)
        if want.size:
            same(held.symmetric, np.zeros(want.shape[1], dtype=bool))


def test_distance_refusal_order_and_empty():
    region = merged([])
    args = [None, "empty", "empty", "self", 4, False, False, "square", 90., "never", 0, -1, False, False, False]
    same(region.distance_pairs(*args), np.empty((8, 0), np.int32))
    for at, later in [(1, 2), (2, 3), (3, 7), (7, 9)]:
        bad = args.copy()
        bad[at], bad[later] = "first", "second"
        refused(KeyError, "'first'", region.distance_pairs, *bad)
    args[3] = "two_layer"
    missing = "distance_pairs: a two-layer pool needs the other region, a single-layer pool none"
    refused(KeyError, "'missing'", lambda: region.distance_pairs(*args, net_match="missing"))
    refused(ValueError, missing, lambda: region.distance_pairs(*args, net_match="same", subject_nets=object()))
    args[0], args[8], args[4] = region, -1., 2**62
    refused(ValueError, "distance checks: the rule distance must be finite and at most 2^61 dbu",
            region.distance_pairs, *args)
