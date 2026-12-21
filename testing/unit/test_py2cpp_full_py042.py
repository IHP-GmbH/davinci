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
"""Read admission, weak audit ownership and slab covers."""

import gc
import weakref
from fractions import Fraction
from math import ceil, floor

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, _cppboxes as boxes, _cpphier as hier, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


def read(path, rings, *, copies=3, mirror=False, wide=False):
    cell = gds.structure("UNIT", b"".join(gds.boundary(1, 0, ring) for ring in rings))
    top_records = gds.aref("UNIT", 200, 50, copies, 1, 100, 0, reflect=mirror)
    if wide:
        hi = (1 << 31) - 1
        top_records += gds.boundary(2, 0, [(hi-10, -5), (hi-5, 10), (hi, -5)])
    top = gds.structure("TOP", top_records)
    path.write_bytes(gds.library(cell + top))
    layout = Layout(str(path))
    layer = layout.read_layer(1, 0)
    if wide:
        layout.read_layer(2, 0)
    return layout, layer


def rectangle(x0=0, y0=0, x1=10, y1=5):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def words(values):
    return np.asarray(values, dtype=np.int64)


def refused(error, message, fn, *args):
    with pytest.raises(error) as caught:
        fn(*args)
    assert type(caught.value) is error and str(caught.value) == message


def pin(values):
    return _kernel.facade_column(np.asarray(values).ravel(), _native=True)


def slabs(rings):
    edges = [(p, q) for ring in rings for p, q in zip(ring, ring[1:] + ring[:1]) if p[1] != q[1]]
    levels = sorted({p[1] for ring in rings for p in ring})
    out = []
    for low, high in zip(levels, levels[1:]):
        crossing = []
        for (x, y), (xx, yy) in edges:
            if min(y, yy) <= low and max(y, yy) >= high:
                a = x + Fraction((xx - x) * (low - y), yy - y)
                b = x + Fraction((xx - x) * (high - y), yy - y)
                crossing.append((a, b))
        crossing.sort(key=sum)
        for left, right in zip(crossing[::2], crossing[1::2]):
            out.append([floor(min(left)), low, ceil(max(right)), high])
    return words(out).reshape(-1, 4)


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("rings", [[], [rectangle()], [rectangle()] * 2,
                                   [rectangle(-20, -20, 20, 20), rectangle(-9, -8, 9, 8)[::-1]],
                                   [[(-(1 << 31), 0), (0, 4), ((1 << 31) - 1, 1)]]])
def test_ring_geometry(rings, owned):
    xy = words([point for ring in rings for point in ring]).reshape(-1, 2)
    sizes = np.array(list(map(len, rings)), dtype=np.uint32)
    cols = (xy[:, 0].astype(np.int32), xy[:, 1], sizes)
    if owned:
        cols = tuple(pin(v) for v in cols)
    bounds = words([[min(x), min(y), max(x), max(y)] for x, y in (zip(*ring) for ring in rings)]).reshape(-1, 4)
    for call, want in [(boxes._ring_boxes, bounds), (boxes._cover_boxes, slabs(rings))]:
        got = call(*cols, _native=owned)
        np.testing.assert_array_equal(got.export().reshape(-1, 4) if owned else got, want, strict=True)
    stream = boxes._box_rings(pin(bounds) if owned else bounds, _native=owned)
    for got, want in zip(stream, (bounds[:, [0, 0, 2, 2]].ravel(), bounds[:, [1, 3, 3, 1]].ravel(),
                                  np.full(len(bounds), 4, dtype=np.int64))):
        np.testing.assert_array_equal(got.export() if owned else got, want, strict=True)


def test_tile_membership_and_refusals():
    bounds = words([[0, -1, 1, 1], [10, 10, 10, 10], [10, 10, 10, 10], [-100, 0, -99, 1]])
    borders = [0, 10, 20]
    for halo in (0, 1, 10):
        table = [[i for i, (l, b, r, t) in enumerate(bounds)
                  if l - halo <= x + 10 and r + halo >= x and b - halo <= y + 10 and t + halo >= y]
                 for x in borders[:-1] for y in borders[:-1]]
        offsets, ids = boxes._boxes_by_tile(pin(bounds), borders, borders, halo, _native=True)
        np.testing.assert_array_equal(offsets.export(), np.cumsum([0] + list(map(len, table))), strict=True)
        np.testing.assert_array_equal(ids.export(), words(sum(table, [])), strict=True)
    refused(ValueError, "hier boxes must have four columns", boxes._boxes_by_tile, [1], [], [], 0)
    refused(ValueError, "tile borders must be sorted and nonempty", boxes._boxes_by_tile, bounds, [], [1, 0], 0)
    for call in (boxes._ring_boxes, boxes._cover_boxes):
        refused(ValueError, "ring x/y counts differ", call, [1], [], [-1])
        refused(ValueError, "ring stream: invalid size", call, [1], [1], [-1])


def test_audit_identity_and_abutting(tmp_path, monkeypatch):
    # The two touching nonidentical rows go flat in every occurrence.
    _, layer = read(tmp_path / "touch.gds", [rectangle(), rectangle(10, 0, 16, 3)])
    base = layer._source
    first = hier._audit_of(base)
    assert first is None and hier._AUDITS[id(base)][1] is hier._ABUTTING
    audit = hier.audit_entry(base)
    assert audit.abutting and audit.images() == 0
    assert hier.audit_entry(base, False) is audit
    assert hier._audit_of(base) is None
    clean_layout, clean = read(tmp_path / "clean.gds", [rectangle(), rectangle(30, 0, 43, 9)])
    key, ref = id(clean._source), weakref.ref(clean._source)
    assert hier.audit_entry(clean._source).images() == 2 * 3
    del clean, clean_layout
    gc.collect()
    assert ref() is None and key not in hier._AUDITS
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_flat")
    _, flat = read(tmp_path / "flat.gds", [rectangle()])
    clean_read = flat._source
    assert hier.audit_entry(clean_read) is None
    assert hier._AUDITS[id(clean_read)][1] is None


def test_admission_short_circuit():
    class Read:
        pass

    value = Read()
    for field, allowed, denied in [("_lay_type", "polygon", "edge"), ("_raw", False, True),
                                   ("_props", None, object()), ("_net", None, object()),
                                   ("_layout", object(), None), ("_valid", True, False)]:
        refused(AttributeError, f"'Read' object has no attribute '{field}'", hier._deep_polygon_read, value)
        setattr(value, field, denied)
        assert hier._deep_polygon_read(value) is False
        setattr(value, field, allowed)
    assert not hier._deep_polygon_read(value)
    value._polygon_array = object()
    assert not hier._deep_polygon_read(value)
    value._lay_id = 0
    refused(AttributeError, "'object' object has no attribute 'store'", hier._deep_polygon_read, value)


@pytest.mark.parametrize("failure,reason", [("placements", "placements not taken"),
                                            ("rows", "rows not taken"), ("index", "index refused")])
def test_first_audit_refusal(tmp_path, monkeypatch, failure, reason):
    from davinci import _cpphier_tables

    _, layer = read(tmp_path / "refusal.gds", [rectangle()])
    codes, rows = _kernel.frame_codes, _kernel.frame_driver_rows
    seen = []

    def placements(core):
        seen.append("placements")
        if failure == "placements":
            raise ValueError("missing placement table")
        return codes(core)

    def driver(*args):
        seen.append("rows")
        return rows(*args) if failure == "index" else None

    def index(core):
        seen.append("index")
        raise RuntimeError("invalid index")

    monkeypatch.setattr(_kernel, "frame_codes", placements)
    monkeypatch.setattr(_kernel, "frame_driver_rows", driver)
    monkeypatch.setattr(_cpphier_tables, "level_check", index)
    before = hier.route_counts()["refused"].get(reason, 0)
    assert hier.audit_entry(layer._source) is None
    stages = ["placements", "rows", "index"]
    assert seen == stages[:stages.index(failure) + 1]
    assert hier.route_counts()["refused"][reason] == before + 1


@pytest.mark.parametrize("floor,reuse", [(7, 1), (6, 3), (0, 4), (0, 1 << 62)])
def test_route_admission_and_counter(tmp_path, monkeypatch, floor, reuse):
    monkeypatch.setattr(hier, "_ROUTE_MODE", "constants")
    monkeypatch.setattr(hier, "F_SMALL", floor)
    monkeypatch.setattr(hier, "MIN_REUSE", reuse)
    _, layer = read(tmp_path / "threshold.gds", [rectangle(), rectangle(20, 0, 25, 5)])
    before = hier.route_counts()["refused"].get("reuse too small", 0)
    accepted = 6 >= floor and 6 >= reuse * 2
    for _ in range(2):
        assert (hier.audit_entry(layer._source) is not None) == accepted
    assert hier.route_counts()["refused"].get("reuse too small", 0) == before + int(not accepted)
