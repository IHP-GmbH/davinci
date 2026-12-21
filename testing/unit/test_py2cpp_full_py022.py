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
"""Closed-window projection through nested mirrors, including own-frame holes."""
import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, placement
from davinci.settings import settings
from test_py2cpp_full_py020 import refused, same

pytestmark = pytest.mark.host
HULL = [(0, 0), (0, 24), (16, 24), (24, 16), (24, 0)]
HOLE = [(5, 5), (14, 5), (14, 14), (5, 14)]
OUTLINE = HULL + [HULL[0], HOLE[0], *HOLE[1:], HOLE[0], HULL[0]]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def fixture(path, dx, sites=2):
    leaf = gds.structure("LEAF", gds.boundary(4, 0, OUTLINE))
    middle = gds.structure("MID", gds.sref("LEAF", 7, 3, reflect=True))
    top = gds.structure("TOP", gds.aref("MID", dx, 20, sites, 1, 64, 0, reflect=True))
    path.write_bytes(gds.library(leaf + middle + top))
    return _core.Layout(str(path)).read_layer(4, 0)


def area2(points):
    return sum(x * b - a * y for (x, y), (a, b) in zip(points, points[1:] + points[:1]))


def canonical(points):
    return min(tuple(points[k:] + points[:k]) for k in range(len(points)))


def projection_reference(layer, dx, sites, merged, windows, present=True):
    raw = list(zip(layer._x.tolist(), layer._y.tolist()))
    raw = list(reversed(raw)) if area2(raw) > 0 else raw
    contours = [HULL, HOLE] if merged else [raw]
    kept = []
    for site in range(sites if present else 0):
        ox, oy = dx + 7 + site * 64, 17
        if windows is not None and not any(x0 <= ox + 24 and x1 >= ox and y0 <= oy + 24 and y1 >= oy
                                           and x0 <= x1 and y0 <= y1 for x0, y0, x1, y1 in windows):
            continue
        kept.extend([[(x + ox, y + oy) for x, y in ring] for ring in contours])
    return kept, bool(merged and present), sites * len(contours) if present else 0


@pytest.mark.parametrize("dx", [0, -(1 << 31)])
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("query", ["full", "none", "hull", "many"])
def test_projection_and_hole_membership(tmp_path, dx, own, query):
    layer = fixture(tmp_path / "nested.gds", dx)
    windows = {"full": None, "none": [], "hull": [[dx + 7, 17, dx + 7, 17]],
               "many": [[dx + 78, 25, dx + 79, 26]] * 20}[query]
    answer = placement.route_projection(layer, own, windows)
    rings, merged, total = projection_reference(layer, dx, 2, own, windows)
    assert len(answer) == (4 if windows is None else 5)
    sizes, x, y, resolved = answer[:4]
    assert resolved is merged and x.dtype == y.dtype == layer._x.dtype
    same(sizes, np.array(list(map(len, rings)), "i8"))
    if windows is not None:
        assert answer[4] == total
    at = 0
    for ring in rings:
        got = list(zip(x[at:at + len(ring)].tolist(), y[at:at + len(ring)].tolist()))
        if own:
            # A contour's cyclic start is selected by the polygon merge.
            assert canonical(got) == canonical(ring)
        else:
            assert got == ring
        at += len(ring)
    assert at == len(x) == len(y)


def test_empty_reference_and_error_order(tmp_path):
    layer = fixture(tmp_path / "empty.gds", 0)
    empty = layer.select(np.array([], dtype=np.int64))
    sizes, x, y, changed, total = placement.route_projection(empty, True, [])
    assert not sizes.size and not x.size and not y.size and not changed and total == 0
    layer._offsets = np.array([len(layer._x) + 1, 0], dtype="i8")
    layer._polygon_array.cell_trans_id = np.array([9999], "u4")
    for own, message in [(True, "own frame: ring 0's vertices lie outside x / y"),
                         (False, "flatten: ring 0's vertices lie outside x / y")]:
        refused(ValueError, message, placement.route_projection, layer, own)
    # Own-frame selection precedes the invalid window. In raw mode window parsing comes first.
    refused(ValueError, "own frame: ring 0's vertices lie outside x / y", placement.route_projection, layer, True, [1])
    with pytest.raises(ValueError) as reference:
        np.asarray([1], dtype=np.int64).reshape(-1, 4)
    refused(ValueError, str(reference.value), placement.route_projection, layer, False, [1])


def test_budget_and_rank_error_order(tmp_path, monkeypatch):
    layer = fixture(tmp_path / "budget.gds", 0)
    rings, _, _ = projection_reference(layer, 0, 2, False, None)
    needed = sum(map(len, rings)) * 2 * layer._x.itemsize + 8 * len(rings)
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 0)
    refused(MemoryError, f"flatten: the flat projection takes {needed} bytes, over the budget of 0",
            placement.route_projection, layer)
    layer._x = layer._x.reshape(-1, 1)
    with pytest.raises(ValueError) as reference:
        np.asarray([1], dtype=np.int64).reshape(-1, 4)
    refused(ValueError, str(reference.value), placement.route_projection, layer, False, [1])
    refused(ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)",
            placement.route_projection, layer, True, [1])
