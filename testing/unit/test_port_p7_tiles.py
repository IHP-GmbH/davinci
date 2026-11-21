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
"""Native hierarchy tile state, streaming, counts and routed command parity."""

import gc
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier, _cpphier_join, _kernel
from test_port_p7_rows import _audit, _fail

pytestmark = pytest.mark.host


def _cursor(boxes, cap=3, halo=0, partners=None, grow=None):
    """Build a cursor over identity-frame rows without a Python tile planner."""
    audit, rows = _audit(boxes)
    return _kernel.P7TileCursor(audit, rows.mask(rows.clean()), rows.images(rows.clean()),
                                halo, partners, grow, cap=cap)


def test_native_tile_stack_order_and_boundaries():
    """Reverse grid order matches the former stack; border touches remain closed."""
    cursor = _cursor([[0, 0, 1, 1], [4, 0, 5, 1], [8, 0, 9, 1]], cap=3)
    batches = list(cursor)
    assert [b[0] for b in batches] == [(5, 0, 10, 2), (0, 0, 5, 2)]
    assert batches[0][1].tolist() == [[4, 0, 5, 1], [8, 0, 9, 1]]
    assert batches[1][1].tolist() == [[0, 0, 1, 1], [4, 0, 5, 1]]
    assert all(b[2] is None for b in batches)
    assert list(cursor) == [] and cursor.count() == 0 and cursor.gather().shape == (0, 4)


@pytest.mark.parametrize("halo", [0, 1, 10])
@pytest.mark.parametrize("cap", [1, 3, 100])
@pytest.mark.parametrize("shift", [-(2**31), -15, 2**31-30])
def test_native_count_and_gather_ignore_twins(cap, halo, shift):
    """Duplicate rows count once across tiles and halos, even beside int32 endpoints."""
    boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [10, 5, 12, 7], [20, 10, 22, 12]])
    boxes[:, (0, 2)] += shift
    expected = boxes[[0, 2, 3]].tolist()
    assert _cursor(boxes, cap, halo).gather().tolist() == expected
    assert _cursor(boxes, cap, halo).count() == 3


@pytest.mark.parametrize("grow", [None, 0, 1, 6])
def test_native_partner_buckets_and_cell_gather(grow):
    """Empty partners skip every tile; nonempty partner IDs keep their source ordering."""
    boxes = [[0, 0, 2, 2], [10, 0, 12, 2], [20, 0, 22, 2]]
    partners = np.array([[19, -1, 23, 3], [-1, -1, 3, 3], [100, 100, 101, 101]])
    cursor = _cursor(boxes, 1, 1, partners, grow)
    batches = list(cursor)
    assert batches and all(b[2].dtype == np.int64 for b in batches)
    assert all(b[2].tolist() == sorted(b[2].tolist()) for b in batches)
    got = _cursor(boxes, 1, 1, partners, grow).gather().tolist()
    assert boxes[0] in got and boxes[2] in got
    assert _cursor(boxes, 1, 1, partners[:0], grow).gather().shape == (0, 4)


def test_native_cursor_owns_inputs_and_published_buffers():
    """Caller mutations and collection cannot change the cursor or an earlier tile view."""
    audit, native = _audit([[0, 0, 2, 2], [10, 0, 12, 2]])
    keep = native.mask([0, 1])
    partners = np.array([[-1, -1, 13, 3]])
    cursor = _kernel.P7TileCursor(audit, keep, 2, 0, partners, cap=1)
    audit.release_index()
    keep[:] = 0
    partners[:] = 100
    del audit, native
    gc.collect()
    tile, held, near = next(cursor)
    saved = held.copy()
    list(cursor)
    del cursor
    gc.collect()
    assert tile == (9, 0, 13, 3) and near.tolist() == [0]
    assert held.tolist() == saved.tolist() == [[10, 0, 12, 2]]
    assert held.base is not None and not held.flags.owndata


def test_empty_and_invalid_native_cursors():
    """Bad masks, budgets and column shapes fail before any placement query."""
    assert list(_cursor([])) == []
    with pytest.raises(TypeError):
        _kernel.P7TileCursor(None, [], 0, 0)
    audit, _ = _audit([[0, 0, 2, 2]])
    with pytest.raises(ValueError, match="one keep"):
        _kernel.P7TileCursor(audit, [], 1, 0)
    for options in ({"cap": 0}, {"halo": -1}, {"grow": -1}, {"grid_side": 0}):
        args = dict(halo=0, cap=1)
        args.update(options)
        with pytest.raises(ValueError):
            _kernel.P7TileCursor(audit, [1], 1, **args)
    with pytest.raises(ValueError, match="four columns"):
        _kernel.P7TileCursor(audit, [1], 1, 0, [[0, 0]])
    with pytest.raises(ValueError, match="reversed"):
        _kernel.P7TileCursor(audit, [1], 1, 0, [[2, 0, 1, 1]])


def test_hierarchy_facades_call_native_cursor(monkeypatch):
    """Tile planning, gathered join images and tied counts bypass the former array helpers."""
    audit, native = _audit([[0, 0, 2, 2], [0, 0, 2, 2], [10, 0, 12, 2]])
    view = SimpleNamespace(_haudit=SimpleNamespace(impl=audit, native=native))
    view._hier_tiles = lambda *a, **k: _cpphier.HierCppLayer._hier_tiles(view, *a, **k)
    view._hier_present = native.clean
    original = _kernel.P7TileCursor
    calls = []

    def traced(*args, **kwargs):
        calls.append("cursor")
        return original(*args, **kwargs)

    monkeypatch.setattr(_kernel, "P7TileCursor", traced)
    monkeypatch.setattr(_cpphier, "_reached_cells", _fail)
    monkeypatch.setattr(_kernel, "p7_near_boxes", _fail)
    monkeypatch.setattr(_kernel, "p7_owned_box_count", _fail)
    monkeypatch.setattr(np, "array", _fail)
    assert _cpphier.HierCppLayer._hier_count(view) == 2
    assert _cpphier_join._DeferredHierJoin._gathered_images(
        view, native.clean(), [[-1, -1, 13, 3]], 1).tolist() == [[0, 0, 2, 2], [10, 0, 12, 2]]
    assert calls == ["cursor", "cursor"]


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("check", ["enclosed", "separation"])
def test_routed_tiles_match_old_body_and_geometry_oracle(request, tmp_path, monkeypatch, flat, check):
    """Flat and deep geometry, rotated/mirrored arrays and holes retain exact marker directions.

    The old body's markers (the check in release 1.2.0's Python bodies) are frozen in
    ``data/frozen/test_port_p7_tiles.json`` (see ``_frozen``).
    """
    import klayout.db as kdb
    import davinci
    from _frozen import Frozen
    from davinci.cpproute import CppLayer
    from davinci.settings import settings
    from test_cpphier_partial import _planted, _regions, _pairs, _pairs_kl

    path = tmp_path / "tile_native.gds"
    _planted(str(path))
    if flat:
        layout = kdb.Layout()
        layout.read(str(path))
        layout.top_cell().flatten(-1, True)
        layout.write(str(path))
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", 3)
    original, calls = _kernel.P7TileCursor, []

    def traced(*args, **kwargs):
        calls.append("cursor")
        return original(*args, **kwargs)

    monkeypatch.setattr(_kernel, "P7TileCursor", traced)
    monkeypatch.setattr(_cpphier, "_reached_cells", _fail)
    enabled = _cpphier.set_enabled(True)
    try:
        layout = davinci.Layout(str(path))
        a, b = [CppLayer.adopt(layout.read_layer(i, 0)) for i in (1, 2)]
        view = _cpphier.hier_view(a)
        assert view is not None
        got = _pairs(view._hier_tiled(check, b, (0.15,), {}))
        assert calls and _cpphier._HANDLE_SLOT.__get__(view, CppLayer) is None
        av, bv = _regions(str(path))
        want = getattr(av, check+"_check")(bv, 150)
        assert got == _pairs_kl(want)
        got, frozen = Frozen(__file__).expect(request, got)
        assert got == frozen
    finally:
        _cpphier.set_enabled(enabled)
        settings.device = before


def test_native_cursor_rejects_overflowing_query():
    """A halo beyond int64 is rejected before querying the placement index."""
    audit, native = _audit([[0, 0, 2, 2]])
    cursor = _kernel.P7TileCursor(audit, native.mask([0]), 1, 2**63-1)
    with pytest.raises(OverflowError, match="tile coordinate"):
        next(cursor)
