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
"""Native deferred-join gathering, admission and slope-cutter assembly."""

import gc

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _cpphier_join, _kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_cpphier_join import _planted_with_partners, _region_kl, _sloped_crossing
from test_cpphier_partial import _pairs, _pairs_kl
from test_port_p7_rows import _audit, _fail

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _route(monkeypatch):
    """Exercise the native hierarchy route, restoring every setting afterwards."""
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", 3)
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True),
           _cpphier.set_distance_enabled(True), _cpphier_join.set_join_relate_deferred(True))
    yield
    _cpphier_join.set_join_relate_deferred(was[3])
    _cpphier.set_distance_enabled(was[2])
    _cpphier.set_partial_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _fixture(path, flat, sloped):
    """Add nested transforms and arrays, then optionally flatten the small fixture."""
    import klayout.db as kdb

    (_sloped_crossing if sloped else _planted_with_partners)(str(path))
    layout = kdb.Layout()
    layout.read(str(path))
    child = layout.top_cell()
    for level in range(2):  # loop-ok: fixture
        parent = layout.create_cell("WRAP" + str(level))
        for orient in range(8 if level == 0 else 1):  # loop-ok: fixture
            parent.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(orient, orient*500000, 0),
                                            kdb.Vector(0, 500000), kdb.Vector(500000, 0), 2 if level == 0 else 1, 1))
        child = parent
    if flat:
        child.flatten(-1, True)
    layout.write(str(path))


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("sloped", [True, False])
@pytest.mark.parametrize("metric", ["euclidean", "square", "projection"])
def test_native_near_join_matches_old_body(request, tmp_path, monkeypatch, flat, sloped, metric):
    """No former gathering/assembly helper can run; both marker edges match the old body.

    The old body's markers (``join`` then ``separation`` in release
    1.2.0's Python bodies) are frozen in ``data/frozen/test_port_p7_near_join.json``.
    """
    from _frozen import Frozen

    path = tmp_path / "near_join.gds"
    _fixture(path, flat, sloped)
    layout = davinci.Layout(str(path))
    via, other, partner = [CppLayer.adopt(layout.read_layer(i, 0)) for i in (1, 2, 3)]
    joined = via.join(other)
    assert isinstance(joined, _cpphier_join._DeferredHierJoin)
    original, calls = _kernel.P7NearJoin, []

    def traced(*args, **kwargs):
        calls.append("native")
        return original(*args, **kwargs)

    monkeypatch.setattr(_kernel, "P7NearJoin", traced)
    monkeypatch.setattr(_cpphier_join, "_rows_near", _fail)
    monkeypatch.setattr(_cpphier_join, "_sloped_ring_boxes", _fail)
    monkeypatch.setattr(_cpphier_join._DeferredHierJoin, "_gathered_images", _fail)
    monkeypatch.setattr(_cpphier_join._DeferredHierJoin, "_touching_images", _fail)
    monkeypatch.setattr(_cpphier_join, "_unmerged_union", _fail)
    before = _cpphier.route_counts()["hier"].get("separation near the partner", 0)
    got = _pairs(joined.separation(partner, 0.35, metric=getattr(davinci, metric)))
    assert calls and _cpphier.route_counts()["hier"]["separation near the partner"] == before + 1
    assert joined._waiting() and _cpphier._HANDLE_SLOT.__get__(joined, CppLayer) is None
    got, want = Frozen(__file__).expect(request, got)
    assert got == want


@pytest.mark.parametrize("flat", [True, False])
def test_native_join_matches_geometry_oracle(tmp_path, flat):
    """Nested sloped crossings retain the independent geometry oracle's exact markers."""
    path = tmp_path / "crossings.gds"
    _fixture(path, flat, True)
    layout = davinci.Layout(str(path))
    via, other, partner = [layout.read_layer(i, 0) for i in (1, 2, 3)]
    got = _pairs(via.join(other).separation(partner, 0.35))
    union = (_region_kl(str(path), (1, 0)) + _region_kl(str(path), (2, 0))).merged()
    want = union.separation_check(_region_kl(str(path), (3, 0)), 350)
    assert got and got == _pairs_kl(want)


def _native(boxes, partner, reach=1):
    """Construct native streaming state over small identity-frame boxes."""
    audit, rows = _audit(boxes)
    return _kernel.P7NearJoin(audit, rows.mask(rows.clean()), rows.images(rows.clean()),
                              partner, 0, reach, reach, 3, True, 8, 32, 32)


def test_native_join_state_validation_and_ownership():
    """Invalid columns leave the state usable; results and inputs have independent lifetimes."""
    partner = _kernel.Region.from_rings(0, [11, 11, 20, 20], [0, 10, 10, 0], [4])
    native = _native([[0, 0, 10, 10], [100, 0, 110, 10], [200, 0, 210, 10]], partner)
    del partner
    gc.collect()
    with pytest.raises(ValueError, match="not ready"):
        native.finish()
    with pytest.raises(ValueError, match="columns differ"):
        native.add([1], [], [1])
    with pytest.raises(ValueError, match="invalid size"):
        native.add([1], [2], [2])
    x, y = np.array([1000, 1000, 1010, 1010]), np.array([0, 10, 10, 0])
    native.add(x, y, [4])
    x[:] = 0
    y[:] = 0
    assert native.prepare() == 1
    with pytest.raises(ValueError, match="already prepared"):
        native.prepare()
    with pytest.raises(ValueError, match="not accepting"):
        native.add([], [], [])
    picked, merged, images, operands = native.finish()
    with pytest.raises(ValueError, match="not ready"):
        native.finish()
    del native
    gc.collect()
    assert picked.count() == merged.count() == images == 1 and operands == 0
    assert picked.rings()[0].tolist() == [0, 0, 10, 10]


def test_native_join_declines_dense_reach_and_handles_empty_columns():
    """Admission preserves the half-of-all-rows rule, including an empty native stream."""
    partner = _kernel.Region.from_rings(0, [0, 0, 10, 10], [0, 10, 10, 0], [4])
    native = _native([[0, 0, 10, 10]], partner)
    assert native.prepare() == 0
    with pytest.raises(ValueError, match="not ready"):
        native.finish()
    empty = _native([], _kernel.Region.empty(0))
    empty.add([], [], [])
    assert empty.prepare() == 1
    picked, merged, images, operands = empty.finish()
    assert picked.is_empty() and merged.is_empty() and images == operands == 0
    with pytest.raises(ValueError, match="invalid reach"):
        _native([], _kernel.Region.empty(0), reach=-1)
