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
"""Boolean dispatch, edge-pair packing and stable placement records."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.arrays import EdgePairArray
from davinci.settings import settings
from test_py2cpp_full_py042 import pin, read, rectangle, refused, words

pytestmark = pytest.mark.host
SINGLE = ("parent", "child", "code", "x", "y")
ARRAY = SINGLE + ("cols", "rows", "cx", "cy", "rx", "ry")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


def table(values, owned=False):
    out = {"cell_count": 3, "tops": [0]}
    for prefix, fields in (("s_", SINGLE), ("a_", ARRAY)):
        for i, field in enumerate(fields):
            col = np.asarray(values, dtype=np.int64) + i
            out[prefix + field] = pin(col) if owned else col
    return out


@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize("values", [[], [5], [-(1 << 31), 1 << 31, 5, -(1 << 31), 5]])
def test_untied(values, owned):
    hier_cols = table(values, owned)
    if len(values) > 1:
        modified = np.array([0, 9, 3, 0, 4], dtype=np.int32)
        hier_cols["a_ry"] = pin(modified) if owned else modified
    got = hier._untied(hier_cols)
    assert got is not hier_cols and got["tops"] is hier_cols["tops"]
    for prefix, fields in (("s_", SINGLE), ("a_", ARRAY)):
        cols = [hier_cols[prefix + name] for name in fields]
        arrays = [col.export() if owned else col for col in cols]
        records = list(zip(*arrays))
        keep = [i for i, record in enumerate(records) if record not in records[:i]]
        for name, original, values in zip(fields, cols, arrays):
            actual = got[prefix + name]
            if len(records) == len(keep):
                assert actual is original
            want = values if actual is original else values[keep].astype(np.int64)
            np.testing.assert_array_equal(actual.export() if owned else actual, want, strict=True)


def test_placement_error_order():
    bad = table([1])
    bad["s_x"] = words([])
    del bad["a_y"]
    refused(ValueError, "placement record column counts differ", hier._untied, bad)
    bad["s_x"] = words([1])
    refused(KeyError, "'a_y'", hier._untied, bad)


def pair_layer(cols):
    return SimpleNamespace(edge_pair_array=EdgePairArray(*cols))


@pytest.mark.parametrize("n", [0, 1, 5])
def test_pair_order_and_width(n):
    a = np.array([-(1 << 31), 7, 7, 20, (1 << 31)-1], dtype=np.int32)[:n]
    cols = tuple(a if i % 2 == 0 else a.astype(np.int64) + i for i in range(8))
    layer = pair_layer(cols)
    for got, want in zip(hier._pair_columns(layer), (np.column_stack(cols[:4]), np.column_stack(cols[4:]))):
        np.testing.assert_array_equal(got, want.astype(np.int64), strict=True)
    # On packed check results both edge tables retain their original (directional) order.
    first, second = np.column_stack(cols[:4]), np.column_stack(cols[4:])
    packed = _kernel._p3_marker_pairs(_kernel.port_p3_gather(first.ravel(), np.arange(first.size), _owned=True),
                                      _kernel.port_p3_gather(second.ravel(), np.arange(second.size), _owned=True), True)
    array = EdgePairArray._from_native(packed)
    out = hier._pair_columns(SimpleNamespace(edge_pair_array=array), _native=True)
    assert array._native_pairs is packed
    for got, want in zip(out, (first, second)):
        np.testing.assert_array_equal(got.export().reshape(-1, 4), want.astype(np.int64), strict=True)


def test_pair_error_order():
    names = tuple(f"{side}_{axis}{n}" for side in "ab" for n in (1, 2) for axis in "xy")
    arr = SimpleNamespace(**dict.fromkeys(names, [1]))
    arr.a_x2 = []
    del arr.b_y2
    layer = SimpleNamespace(edge_pair_array=arr)
    refused(AttributeError, "'types.SimpleNamespace' object has no attribute 'b_y2'", hier._pair_columns, layer)
    arr.b_y2 = []
    refused(ValueError, "packed column counts differ", hier._pair_columns, layer)


@pytest.mark.parametrize("has_view,stored,lift", [(False, None, 1), (False, None, None),
                                                  (True, 0, 1), (True, None, 1), (True, None, None)])
def test_boolean_order(monkeypatch, has_view, stored, lift):
    calls = []
    recv, other = object(), object()
    monkeypatch.setattr(hier, "hier_view", lambda layer: has_view or None)
    monkeypatch.setattr(hier, "_stored_boolean", lambda *args: calls.append("stored") or stored)
    monkeypatch.setattr(cover, "cover_boolean", lambda *args: calls.append("cover") or 3)

    def lifting():
        calls.append("lift")
        return lift

    got = hier.hier_boolean(recv, other, "and", lifting)
    if has_view:
        assert got == (stored if stored is not None else lift)
        assert calls == (["stored"] if stored is not None else ["stored", "lift"])
    else:
        assert got == (3 if lift is None else lift)
        assert calls == (["lift", "cover"] if lift is None else ["lift"])
    calls.clear()
    assert hier.hier_boolean(recv, other, "or", lifting) is None and not calls


def test_filter_and_disjoint_boolean(tmp_path):
    layout, layer = read(tmp_path / "isolated.gds", [rectangle(0, 0, 4, 4), rectangle(10, 2, 20, 5)])
    partner = layout.read_layer(2, 0)
    for op, expected in [("not", [0, 1]), ("and", [])]:
        result = hier.hier_boolean(layer, partner, op)
        np.testing.assert_array_equal(np.asarray(result._hier_rows()), words(expected), strict=True)
    subset = hier.hier_filter(layer, "squares", ())
    np.testing.assert_array_equal(np.asarray(subset._hier_rows()), words([0]), strict=True)
    assert hier.hier_filter(subset, "squares", ()) is None


@pytest.mark.parametrize("partial,result", [(False, None), (True, None), (True, 0)])
def test_stored_overlap(tmp_path, monkeypatch, partial, result):
    from davinci import cpproute

    _, layer = read(tmp_path / "overlap.gds", [rectangle()])
    view = hier.hier_view(layer)
    region, calls = object(), []
    monkeypatch.setattr(hier, "_PARTIAL", [partial])
    monkeypatch.setattr(cover, "placed_partner_answer", lambda *a: calls.append("placed"))
    monkeypatch.setattr(cpproute, "region_of", lambda other: calls.append("region") or region)
    monkeypatch.setattr(type(view), "_hier_disjoint", lambda self, r: calls.append(r))
    monkeypatch.setattr(type(view), "_hier_partial", lambda self, p, op, r: calls.append((p, op, r)) or result)
    monkeypatch.setattr(hier, "_refuse", lambda v, reason: calls.append(reason))
    assert hier._stored_boolean(layer, view, layer, "and") == result
    expected = ["placed", "region", region]
    if partial:
        expected.append((layer, "and", region))
    if result is None:
        expected.append("boolean operands overlap")
    assert calls == expected


def test_audit_for_view_after_reread(tmp_path):
    layout, layer = read(tmp_path / "renew.gds", [rectangle()])
    original = hier._audit_for_view(layer)
    assert original is not None and original.images() == 3
    assert layout._forget(1, 0, "polygon")
    assert hier._audit_for_view(layer) is None
    fresh = layout.read_layer(1, 0)
    replacement = hier._audit_for_view(fresh)
    assert replacement is not original and replacement.images() == 3


def test_join_links_drop_only_the_current_entry():
    class Leaf:
        pass
    answer, a, b = Leaf(), Leaf(), Leaf()
    hier.note_join(answer, a, b)
    old_ref = hier._JOIN_OPERANDS[id(answer)][0]
    hier.note_join(answer, b, a)
    old_ref.__callback__(old_ref)
    assert hier._join_pieces(answer) == [b, a]
    key, ref = id(answer), weakref.ref(answer)
    del answer
    gc.collect()
    assert ref() is None and key not in hier._JOIN_OPERANDS


def reached(bounds, tile, halo, grow, cell_halos, limit):
    x0, y0, x1, y1 = (p + sign * halo for p, sign in zip(tile, [-1, -1, 1, 1]))
    side = max(1, cell_halos * halo, (x1-x0+limit)//limit, (y1-y0+limit)//limit)
    nx, ny = (x1-x0)//side+1, (y1-y0)//side+1
    marked = np.zeros((ny, nx), dtype=bool)
    for x, y, xx, yy in bounds:
        l, b, r, t = max(x0, x-grow), max(y0, y-grow), min(x1, xx+grow), min(y1, yy+grow)
        if l <= r and b <= t:
            marked[(b-y0)//side:(t-y0)//side+1, (l-x0)//side:(r-x0)//side+1] = True
    if marked.all():
        return words([[x0, y0, x1, y1]])
    runs = []
    for j, row in enumerate(marked):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs.extend((x0+i*side, y0+j*side, min(x1, x0+k*side), min(y1, y0+(j+1)*side))
                    for i, k in edges.reshape(-1, 2))
    return words(runs).reshape(-1, 4)


def test_reached_cells_and_loose_rings(monkeypatch):
    monkeypatch.setattr(hier, "CELL_HALOS", 2)
    monkeypatch.setattr(hier, "CELL_GRID_SIDE", 8)
    tile = [-10, -10, 20, 13]
    for bounds in ([], [[0, 0, 0, 0]] * 3, [[-200, -100, 300, 200]], [[0, 5, 5, 10], [18, 12, 20, 13]]):
        boxes = words(bounds).reshape(-1, 4)
        np.testing.assert_array_equal(hier._reached_cells(boxes, tile, 1, 2), reached(boxes, tile, 1, 2, 2, 8),
                                      strict=True)
    rings = [rectangle(), [(0, 0), (100, 90), (101, 90), (1, 0)], rectangle() * 17]
    x, y = np.array(sum(rings, [])).T
    loose = []
    for ring in rings:
        a, b = np.asarray(ring).T
        bound = [a.min(), b.min(), a.max(), b.max()]
        area2 = abs(sum(a*np.roll(b, -1) - b*np.roll(a, -1)))
        if len(ring) > hier.PART_VERTICES or 2*np.ptp(a)*np.ptp(b) > hier.PART_HOLLOW*area2:
            loose.append(bound)
    np.testing.assert_array_equal(hier._loose_ring_boxes(x.astype("i4"), y, words(list(map(len, rings)))),
                                  words(loose), strict=True)
    refused(ValueError, "tile must have four coordinates", hier._reached_cells, words([]).reshape(0, 4), [], -1, -1)
