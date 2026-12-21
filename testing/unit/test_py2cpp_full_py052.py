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
"""Differential checks for frame admission, cluster placement and hierarchical merge."""
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _cppbent, _cpphier_tables, _cpphmerge, _cppresolve, _kernel, flatness
from davinci.settings import settings
from test_numpy131_columns import plan_fixture

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def box(layer, x0, y0, x1, y1):
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def layout(tmp_path, leaf, top):
    path = tmp_path / "frames.gds"
    path.write_bytes(g.library(g.structure("LEAF", leaf) + g.structure("TOP", top)))
    return davinci.Layout(str(path), top_cell="TOP")


def mask(stream, side=16):
    """Sample even-odd fill of closed rings, including cut lines and separate holes."""
    x, y, sizes = stream
    xx, yy = np.meshgrid(np.arange(side) + .5, np.arange(side) + .5)
    inside = np.zeros(xx.shape, bool)
    pos = 0
    for n in sizes:
        ring = list(zip(x[pos:pos + n], y[pos:pos + n]))
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            if ay != by:
                inside ^= ((ay > yy) != (by > yy)) & (xx < ax + (yy - ay) * (bx - ax) / (by - ay))
        pos += n
    return inside


def _members(p):
    records = []
    for i, (cols, rows) in enumerate(zip(p["a_cols"], p["a_rows"])):
        for member in range(int(cols * rows)):
            col, row = divmod(member, int(rows))
            xy = [int(p["a_" + axis][i]) + col * int(p["a_cs" + axis][i]) + row * int(p["a_rs" + axis][i])
                  for axis in ("x", "y")]
            records.append([i, member, *((v + 2**63) % 2**64 - 2**63 for v in xy)])
    return np.asarray(records, dtype=np.int64).reshape(-1, 4).T


def _placements(core, p, members):
    ids = core.instance_columns()["instance_id"]
    live = p["_tree"].live_rows()
    sa, aa = (slice(None), slice(None)) if live is None else live
    singles = list(zip(p["s_parent_ct"], p["s_ref_ct"], ids[sa], np.zeros(len(ids[sa])), p["s_dx"], p["s_dy"]))
    aid = core.array_instance_columns()["instance_id"][aa]
    arrays = [(p["a_parent_ct"][i], p["a_ref_ct"][i], aid[i], m, x, y) for i, m, x, y in members.T]
    places = singles + arrays
    lowest = {}
    for parent, *_ in places:
        cell = p["cell_of"][parent]
        lowest[cell] = min(parent, lowest.get(cell, parent))
    out = [[] for _ in range(8)]
    for parent, child, iid, member, x, y in sorted(places, key=lambda r: (r[2], r[3])):
        if parent != lowest[p["cell_of"][parent]]:
            continue
        flip = bool(p["ct_mirror"][parent])
        angle = (p["ct_angle"][child] - p["ct_angle"][parent]) * (-1 if flip else 1) % 360
        values = (p["cell_of"][parent], p["cell_of"][child], angle, p["ct_mag"][child] / p["ct_mag"][parent],
                  flip != bool(p["ct_mirror"][child]), x, y, iid)
        for column, value in zip(out, values):
            column.append(value)
    return [np.array(col, dtype=t) for col, t in zip(out, ("i8", "i8", "f8", "f8", "?", "i8", "i8", "i8"))]


@pytest.mark.parametrize("empty,reverse", [(True, False), (False, True), (False, False)])
def test_member_order_and_linear_parts(empty, reverse):
    p, core = plan_fixture(empty, reverse)
    if not empty:
        p["a_x"] = np.array([2**31 - 1, -2**31], np.int32)
        p["a_csx"][0] = 2**63 - 1
    members = _members(p)
    np.testing.assert_array_equal(_cppbent._array_members(p), members)
    expected = _placements(core, p, members)
    for owned in (False, True):
        fields, ids = _cppbent._bent_placements(core, p, owned=owned)
        for got, want in zip((*fields, ids), expected):
            if owned:
                assert isinstance(got, _kernel._PinnedColumn)
                got = got.export()
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rows", [[], [0], [1, 0, 1], [2]])
def test_identity_admission(rows):
    p = dict(cell_of=np.array([1, 0, 1], "i4"), ident=np.array([1, 0]))
    cells = p["cell_of"][rows].astype("i8")
    got = _kernel.frame_identity_cells(np.array(rows, np.uint32), p)
    if np.array_equal(p["ident"][cells], rows):
        np.testing.assert_array_equal(got.export(), cells)
    else:
        assert got is None


def test_frame_refusals_in_order():
    with pytest.raises(IndexError) as exc:
        _kernel.frame_identity_cells([2], {"cell_of": [0]})
    assert type(exc.value) is IndexError and str(exc.value) == "column row outside bounds"
    with pytest.raises(IndexError) as exc:
        _kernel.frame_identity_cells([0, 1], {"cell_of": [0, 99], "ident": [1]})
    assert str(exc.value) == "column row outside bounds"
    assert not _cppresolve._stored(SimpleNamespace(_layout=None))
    assert not _cppbent.merges_in_clusters(SimpleNamespace(_layout=None))


@pytest.mark.parametrize("bent", [False, True])
def test_cluster_and_hierarchical_merge(tmp_path, bent, monkeypatch):
    bars = [(0, 0, 12, 2), (0, 10, 12, 12), (0, 2, 2, 10), (10, 2, 12, 10)]
    raw = b"".join(box(1, *b) for b in bars + bars[:1])
    scene = layout(tmp_path, raw, g.sref("LEAF", 0, 0, mag=2.0 if bent else 1.0))
    layer = scene.core.read_layer(1, 0)
    monkeypatch.setattr(flatness, "prefers_deep", lambda source: True)
    assert _cppresolve._stored(layer)
    assert _cppbent.merges_in_clusters(layer) is bent
    xx, yy = np.meshgrid(np.arange(16), np.arange(16))
    want = np.logical_or.reduce([(a <= xx) & (xx < c) & (b <= yy) & (yy < d) for a, b, c, d in bars])
    if bent:
        before = _cppbent.BENT_MERGES["cluster_pass"]
        made = _cppbent.host_merged_in_clusters(layer)
        np.testing.assert_array_equal(mask((made.x, made.y, made.sizes)), want)
        assert made.x.dtype == made.y.dtype == np.int32
        assert made._deep_rows and _cppbent.BENT_MERGES["cluster_pass"] == before + 1
        assert _cppbent.BENT_MERGES["stats"]["roots"] > 0
        assert _cpphmerge.hier_merge(layer, 1 << 16) is None
    else:
        merge = _cpphmerge.hier_merge(layer, 1 << 16, threads=1)
        streams = _cpphmerge.flat_view(merge), _cpphmerge.merged_region(layer, 1 << 16).hull_and_hole_rings()
        for stream in streams:
            assert all(col.dtype == np.int64 for col in stream)
            np.testing.assert_array_equal(mask(stream), want)
        with pytest.raises(ValueError) as exc:
            _cpphmerge.flat_view(merge, "bad")
        assert str(exc.value) == "flat_view: unknown mode 'bad'"


def test_shared_index_publication(tmp_path):
    core = layout(tmp_path, box(1, 0, 0, 1, 1), g.sref("LEAF", 7, 9)).core
    core.read_layer(1, 0)
    codes = _kernel.frame_codes(core)
    private = _cpphier_tables.placement_columns(core, codes, owned=True)
    assert isinstance(private["s_x"], _kernel._PinnedColumn)
    public = _cpphier_tables.placement_columns(core, codes)
    assert public is _cpphier_tables.placement_columns(core, codes)
    np.testing.assert_array_equal(public["s_x"], [7])
    public["s_x"][0] = -3
    np.testing.assert_array_equal(private["s_x"].export(), [-3])
    public["s_x"] = np.array([12], np.int64)
    assert _cpphier_tables.placement_columns(core, codes, owned=True)["s_x"] is public["s_x"]
