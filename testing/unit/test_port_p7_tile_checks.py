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
"""Whole native tiled checks retain the reference markers and deep source state."""

import gc

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_cpphier_partial import _planted, _regions, _pairs, _pairs_kl
from test_port_p7_rows import _audit, _fail

pytestmark = pytest.mark.host


def _matches(request, got):
    """Whether a native answer equals the old body's frozen answer (see _frozen)."""
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got)
    return got == want


@pytest.fixture(autouse=True)
def _route(monkeypatch):
    """Keep the source deep and restore the process settings after every test."""
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", 3)
    enabled = _cpphier.set_enabled(True)
    yield
    _cpphier.set_enabled(enabled)
    settings.device = before


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("check", ["enclosed", "separation"])
@pytest.mark.parametrize("options", [
    {}, {"metric": davinci.square}, {"metric": davinci.projection},
    {"shielded": False}, {"whole_edges": True},
    {"angle_limit": 45}, {"without_touching_edges": True},
    {"projection_limits": (0.02, 0.12)}, {"rect_filter": "one_side_allowed"},
    {"negative": True, "rect_filter": "one_side_allowed"},
])
def test_tiled_checks_bypass_python_dispatch(request, tmp_path, monkeypatch, flat, check, options):
    """The former per-tile facade cannot run; both marker edges match the old body."""
    import klayout.db as kdb

    path = tmp_path / "native_checks.gds"
    _planted(str(path))
    if flat:
        layout = kdb.Layout()
        layout.read(str(path))
        layout.top_cell().flatten(-1, True)
        layout.write(str(path))
    layout = davinci.Layout(str(path))
    a, b = [CppLayer.adopt(layout.read_layer(i, 0)) for i in (1, 2)]
    view = _cpphier.hier_view(a)
    assert view is not None
    monkeypatch.setattr(_cpphier.HierCppLayer, "_hier_tile_pairs", _fail)
    monkeypatch.setattr(_kernel, "p7_owned_pairs", _fail)
    before = _cpphier.route_counts()["hier"].get("tiles", 0)
    got = _pairs(view._hier_tiled(check, b, (0.15,), options))
    assert _cpphier.route_counts()["hier"]["tiles"] > before
    assert _cpphier._HANDLE_SLOT.__get__(view, CppLayer) is None
    # the frozen answer is the old body's pairs on the same layout
    assert _matches(request, got)
    if not options:
        av, bv = _regions(str(path))
        assert got == _pairs_kl(getattr(av, check+"_check")(bv, 150))


def test_native_check_buffers_empty_and_validation():
    """Results own their buffers; rejected settings leave the stream unconsumed."""
    from davinci._cppchecks import plan_distance_check
    from types import SimpleNamespace
    from fractions import Fraction

    audit, native = _audit([[0, 0, 10, 10], [30, 0, 40, 10]])
    partner = _kernel.Region.from_rings(0, [12, 12, 20, 20], [0, 10, 10, 0], [4])
    plan = plan_distance_check(SimpleNamespace(_dbu=lambda: Fraction(1, 1)), "separation", (5,), {})
    cursor = _kernel.P7TileCursor(audit, native.mask([0, 1]), 2, 16, cap=1)
    with pytest.raises(ValueError, match="one partner box"):
        cursor.check(partner, 0, plan, True, 6, 6, 16, True)
    first, second, tiles = cursor.check(partner, 0, plan, False, 6, 6, 16, True)
    assert tiles > 0 and first.shape == second.shape == (1, 4)
    saved = first.copy(), second.copy()
    assert cursor.check(partner, 0, plan, False, 6, 6, 16, True)[2] == 0
    del audit, native, cursor, partner
    gc.collect()
    assert np.array_equal(first, saved[0]) and np.array_equal(second, saved[1])
    assert first.base is not None and second.base is not None


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("check", ["separation", "enclosed"])
def test_negative_tiles_with_empty_partner(request, tmp_path, monkeypatch, flat, check):
    """An empty partner retains the reference result through the native negative path."""
    import klayout.db as kdb

    path = tmp_path / "empty_partner.gds"
    _planted(str(path))
    fixture = kdb.Layout()
    fixture.read(str(path))
    fixture.clear_layer(fixture.layer(2, 0))
    if flat:
        fixture.top_cell().flatten(-1, True)
    fixture.write(str(path))
    layout = davinci.Layout(str(path))
    a, b = [CppLayer.adopt(layout.read_layer(i, 0)) for i in (1, 2)]
    view = _cpphier.hier_view(a)
    assert view is not None
    monkeypatch.setattr(_cpphier.HierCppLayer, "_hier_tile_pairs", _fail)
    options = {"negative": True, "rect_filter": "one_side_allowed"}
    got = _pairs(view._hier_tiled(check, b, (0.15,), options))
    # the frozen answer is the old body's pairs on the same layout
    assert _matches(request, got)
