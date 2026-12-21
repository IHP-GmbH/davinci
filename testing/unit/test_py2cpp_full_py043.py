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
"""Read views, exact stored-row projections and index lifetimes."""

import gc
import weakref

import numpy as np
import pytest

from davinci import _cpphier as hier, placement
from davinci.settings import settings
from test_py2cpp_full_py042 import read, rectangle, refused

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


class Part:
    _valid = True


def projection(base, picked, copies, mirror):
    offsets, x, y = base.offsets, base.x, base.y
    xs, ys, counts = [], [], []
    for instance in range(copies):
        for row in picked:
            start, end = offsets[row:row+2]
            xx = x[start:end].astype(np.int64) + 200 + 100 * instance
            yy = 50 + (-1 if mirror else 1) * y[start:end].astype(np.int64)
            if np.sum(xx * np.roll(yy, -1) - yy * np.roll(xx, -1)) > 0:
                xx, yy = xx[::-1], yy[::-1]
            xs.extend(xx)
            ys.extend(yy)
            counts.append(len(xx))
    return np.asarray(xs, dtype=x.dtype), np.asarray(ys, dtype=x.dtype), np.asarray(counts, dtype=np.int64)


@pytest.mark.parametrize("mirror,wide", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("picked", [[], [1], [1, 0, 1]])
def test_exact_projection(tmp_path, mirror, wide, picked):
    frame = [(0, 0), (0, 24), (24, 24), (20, 0), (0, 0), (5, 5),
             (15, 5), (15, 15), (5, 15), (5, 5), (0, 0)]
    _, layer = read(tmp_path / "frame.gds", [frame, rectangle(30, 0, 38, 11)], mirror=mirror, wide=wide)
    base, part = layer._source, Part()
    assert base.x.dtype == (np.int64 if wide else np.int32)
    rows = np.array(picked, dtype=np.int64)
    assert hier._note_projection(part, base, rows) is part
    got = hier._exact_stream(part)
    for col, expected in zip(got, projection(base, rows, 3, mirror)):
        np.testing.assert_array_equal(np.asarray(col), expected, strict=True)
    if len(rows):
        rows[:] = 1
        for col, expected in zip(hier._exact_stream(part), projection(base, rows, 3, mirror)):
            np.testing.assert_array_equal(np.asarray(col), expected, strict=True)
    part._valid = False
    assert hier._projection_of(part) is None
    key, ref = id(part), weakref.ref(part)
    del part
    gc.collect()
    assert ref() is None and key not in hier._PROJECTED_PARTS


def test_dirty_subset_and_index_lifetime(tmp_path, monkeypatch):
    monkeypatch.setattr(hier, "MAX_FLAT_SHARE", 1.)
    rings = [rectangle(), rectangle(8, 2, 15, 9), rectangle(40, 0, 44, 4)]
    _, layer = read(tmp_path / "mixed.gds", rings, mirror=True)
    view = hier.hier_view(layer)
    audit = view._haudit
    # Only distinct boxes touching another box are dirty. Every row is in one cell.
    base = layer._source
    spans = [slice(lo, hi) for lo, hi in zip(base.offsets, base.offsets[1:])]
    bounds = np.array([[min(base.x[r]), min(base.y[r]), max(base.x[r]), max(base.y[r])] for r in spans])
    a, b = bounds[:, None, :], bounds[None, :, :]
    touching = np.all(a[..., :2] <= b[..., 2:], axis=-1) & np.all(b[..., :2] <= a[..., 2:], axis=-1)
    dirty = (touching & ~np.eye(len(rings), dtype=bool)).any(axis=1)
    np.testing.assert_array_equal(audit.dirty, dirty, strict=True)
    np.testing.assert_array_equal(np.asarray(view._hier_rows()), np.flatnonzero(~dirty), strict=True)
    assert audit.images() == 3 * np.count_nonzero(~dirty)
    assert hier.hier_view(view) is view
    assert hier._audit_for_view(view) is hier._audit_for_view(layer) is audit
    pending = object.__getattribute__(view, "_hpart_held")
    assert pending._built is None
    audit.impl.release_index()
    assert audit.images() == 3 and pending._built is None
    # Recombining the part's provenance appends its stored rows to the clean selection.
    order = list(np.flatnonzero(~dirty)) + list(np.flatnonzero(dirty))
    for col, expected in zip(hier._exact_stream(view), projection(layer._source, order, 3, True)):
        np.testing.assert_array_equal(np.asarray(col), expected, strict=True)
    view.forget()
    assert hier._audit_for_view(view) is None


def test_projection_refuses_bad_position_before_budget(tmp_path, monkeypatch):
    _, layer = read(tmp_path / "budget.gds", [rectangle()])
    part = Part()
    rows = np.array([1], dtype=np.int64)
    hier._note_projection(part, layer._source, rows)
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: "bad budget")
    refused(IndexError, "ring outside table", hier._exact_stream, part)
    rows[0] = 0
    refused(ValueError, "invalid literal for int() with base 10: 'bad budget'", hier._exact_stream, part)
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: "0")
    cost = 3 * (8 + 2 * int(layer._source.sizes[0]) * layer._source.x.itemsize)
    refused(MemoryError, f"flatten: the flat projection takes {cost} bytes, over the budget of 0",
            hier._exact_stream, part)
