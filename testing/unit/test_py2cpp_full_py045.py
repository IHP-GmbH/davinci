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
"""Stored reads, lazy flat regions and context-pass results."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_py2cpp_full_cy25 import _columns, _placements
from test_py2cpp_full_py042 import read, rectangle, refused

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


def base(rings, dtype):
    table = _columns(rings, dtype)
    return SimpleNamespace(_x=table["x"], _y=table["y"].astype(np.int64), _sizes=table["sizes"],
                           _offsets=np.cumsum([0, *map(len, rings)], dtype=np.int64),
                           _polygon_array=SimpleNamespace(cell_trans_id=table["cell"]))


def gather(source, rows):
    positions = [j for i in rows for j in range(source._offsets[i], source._offsets[i] + int(source._sizes[i]))]
    dtype = np.int64 if source._x.dtype == np.int64 else np.int32
    return (source._x[positions].astype(dtype), source._y[positions].astype(dtype), source._sizes[rows].astype(np.int64))


@pytest.mark.parametrize("dtype,start", [(np.int32, -(2**31)), (np.int32, 2**31-33), (np.int64, 2**40)])
@pytest.mark.parametrize("positions", [[], [0], [1, 0, 1]])
def test_gather_stored_rows(dtype, start, positions):
    frame = [(0, 0), (0, 24), (24, 24), (24, 0), (0, 0), (6, 6),
             (17, 6), (17, 17), (6, 17), (6, 6), (0, 0)]
    source = base([[(start+x, y) for x, y in frame], rectangle(start+27, 1, start+31, 6)], dtype)
    rows = np.array(positions, np.int64)
    cells = np.arange(len(rows), dtype=np.int64)
    got = hier._gather_rows(source, rows, cells)
    assert got["cell"] is cells
    for key, want in zip(("x", "y", "sizes"), gather(source, rows)):
        np.testing.assert_array_equal(np.asarray(got[key]), want, strict=True)


def test_gather_error_order():
    source = base([rectangle()], np.int32)
    source._offsets[0] = -1
    source._y = source._y[:0]
    refused(ValueError, "ring table column counts differ", hier._gather_rows, source, [0, 1], [])
    source._y = source._x
    refused(IndexError, "ring outside vertices", hier._gather_rows, source, [0, 1], [])
    refused(IndexError, "ring outside table", hier._gather_rows, source, [1, 0], [])


def plan(distance):
    return SimpleNamespace(d=distance, metric="projection", angle=90., zero_distance="touching",
                           shielded=True, whole_edges=False, min_projection=0, max_projection=-1,
                           rect_modes=0, negative=False)


@pytest.mark.parametrize("check", ["enclosed", "space"])
@pytest.mark.parametrize("distance", [2, 3])
def test_context_pass(check, distance):
    offsets = [137, 392]
    boxes = [rectangle(2, 7, 18, 15)]
    far = _columns([rectangle(0, -9, 40, 33)], np.int64, 1)
    if check == "space":
        boxes.append(rectangle(20, 6, 36, 14))
        far = _columns([])
    subject = _columns(boxes, np.int32, 1)
    pairs = []
    for x in offsets:
        if distance > 2:
            if check == "space":
                pairs.append(((x+18, 14, x+18, 7), (x+20, 7, x+20, 14)))
            else:
                pairs.append(((x+2, 7, x+2, 15), (x, 7, x, 15)))
    expected = np.array(pairs, np.int64).reshape(-1, 2, 4)
    for native in (False, True):
        got = hier._run_pass(check, _placements(offsets), subject, far, plan(distance), _native=native)
        for side, table in enumerate(got):
            raw = np.asarray(table)
            assert raw.shape == ((4*len(pairs),) if native else (len(pairs), 4))
            np.testing.assert_array_equal(raw.reshape(-1, 4), expected[:, side], strict=True)


def test_pass_refusals(monkeypatch):
    notes = []
    monkeypatch.setattr(hier, "_refuse", lambda _, text: notes.append(text))
    rows = _columns([rectangle()], cell=1)
    args = plan(3)
    args.metric = "missing"
    for dx, reason in [(4, "a crossing"), (100, "pass refused")]:
        assert hier._run_pass("space", _placements([0, dx]), rows, _columns([]), args) is None
        assert notes.pop() == f"space: {reason}"


def test_unmerged_union_and_lazy_subset(tmp_path):
    rings = [rectangle(0, 0, 6, 5), rectangle(24, 1, 32, 7)]
    _, like = read(tmp_path / "rows.gds", rings, mirror=True)
    streams = [_columns([rings[i]], dtype) for i, dtype in [(1, np.int64), (0, np.int32), (1, np.int32)]]
    joined = hier._unmerged_union(like, [(c["x"], c["y"], c["sizes"]) for c in streams])
    for key, actual in zip(("x", "y", "sizes"), joined._handle.rings()):
        want = np.concatenate([c[key] for c in streams]).astype(np.int64)
        np.testing.assert_array_equal(actual, want, strict=True)
    assert joined._cpp_region().count() == len(rings)
    view = hier.hier_view(like)
    rows = np.array([0], np.int64)
    subset = view._hier_subset(rows, None)
    rows[0] = 1
    assert subset._hbase is view._hbase and subset._haudit is view._haudit
    assert hier._HANDLE_SLOT.__get__(subset, CppLayer) is None
    assert subset._hier_part("squares") is None
    handle = subset._handle
    assert handle is subset._handle is subset._cpp_region()
    assert handle.area() == 3 * (32-24) * (7-1)


def test_deferred_part_retry_and_forget(tmp_path):
    _, like = read(tmp_path / "forget.gds", [rectangle()])
    view = hier.hier_view(like)
    calls = []

    class Pending(hier.PendingPart):
        def build(self):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("part unavailable")
            return like

    pending = Pending(like, view._hbase, view._hier_rows())
    view._hpart = pending
    refused(ValueError, "part unavailable", getattr, view, "_hpart")
    assert view._hpart_held is pending
    assert view._hpart is view._hpart is like and len(calls) == 2
    view._hpart = pending
    selected = view._hier_rows()
    assert view.forget() is True and len(calls) == 2
    assert view._handle is view._hpart is view._haudit is view._hrows is view._hbase is None
    np.testing.assert_array_equal(np.asarray(selected), np.array([0], np.int64), strict=True)
    refused(RuntimeError, "layer 1/0 has been forgotten -- its arrays viewed engine memory that is now released. "
            "Read it again to get a live layer.", view.forget)
