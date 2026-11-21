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
"""Native interface and hierarchy regressions against preserved command bodies.

The bodies' answers are frozen in ``data/frozen/test_port_p3_regressions.json``
(see ``_frozen``). That each native answer ran no preserved body and fell
back nowhere is proven by ``_routecheck.answered_natively``, from the route
counters and the native guard rather than by patching the bodies.
"""

import pytest

import _gdsgen as g
import davinci
from davinci._port_p3_cmds import COMMANDS
from davinci.settings import settings
from _frozen import Frozen
from _routecheck import answered_natively
from test_refusals import _malformed, _outcome, _subjects, _wrapped_commands

FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


@pytest.fixture
def small_drawing(tmp_path):
    """Two small polygon layers for the complete malformed-call matrix."""
    box = [(0, 0), (0, 1000), (1000, 1000), (1000, 0)]
    body = g.boundary(1, 0, box) + g.boundary(5, 0, box)
    path = tmp_path / "interface.gds"
    path.write_bytes(g.library(g.structure("TOP", body)))
    return {"flat": str(path)}


@pytest.mark.parametrize("kind", ["polygon", "edge"])
@pytest.mark.parametrize("name", sorted(set(COMMANDS) & set(_wrapped_commands())))
def test_native_refusals_equal_preserved_bodies(request, small_drawing, name, kind):
    """All eight malformed forms match without invoking a fallback body."""
    try:
        native, other = _subjects(small_drawing, kind)
        with answered_natively():
            got = [_outcome(lambda: getattr(native, name)(*args, **kwargs))
                   for _label, args, kwargs in _malformed(other)]  # loop-ok: call forms
        assert _matches(request, got)
    finally:
        pass


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_deep_union_containment_uses_native_image_verdicts(tmp_path, name):
    """A deep generated receiver retains stored decisions or passing images."""
    from davinci import cpproute
    from test_cpproute_deep_union import _write, _union, _count_area, _KLAYOUT

    before = settings.mode, settings.flat_ratio_force_flattening
    try:
        settings.mode, settings.flat_ratio_force_flattening = "deep", 0.99
        layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
        _a, _b, source = _union(layout, 1)
        argument = layout.read_layer(2, 0)
        start = cpproute.route_counts()["cpp"].get(name, 0)
        with answered_natively(name):
            result = getattr(source, name)(argument)
        assert _count_area(result) == _KLAYOUT[name]
        assert cpproute.route_counts()["cpp"].get(name, 0) == start + 1
        assert not isinstance(result, cpproute.CppLayer)
    finally:
        settings.mode, settings.flat_ratio_force_flattening = before


def test_sloped_hole_cuts_preserve_area_windows(tmp_path):
    """Six holes along one slope retain the hull's exact area in filters."""
    def box(x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    pieces = [box(0, 0, 30000, 5000), box(0, 14000, 30000, 20000),
              box(0, 0, 10000, 20000), box(16000, 0, 30000, 20000),
              box(12000, 0, 14000, 20000), box(0, 7000, 30000, 9000),
              box(0, 11000, 30000, 12000), [(-4006, 0), (0, 0), (0, 20000)]]
    path = tmp_path / "hole_chain.gds"
    body = b"".join(g.boundary(1, 0, piece) for piece in pieces)  # loop-ok: fixture
    path.write_bytes(g.library(g.structure("TOP", body)))
    try:
        # the preserved body answered area 616,060,000 and one row: literals
        native = davinci.Layout(str(path)).read_layer(1, 0).merged()
        with answered_natively("area", "with_area", "without_area"):
            area = native.area().value
            kept, dropped = native.with_area(616.06).size, native.without_area(616.06).size
        assert area == 616060000
        assert kept == 1
        assert dropped == 0
    finally:
        pass


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("name", ["interacting", "not_interacting"])
@pytest.mark.parametrize("counts", [(), (1, 1), (2, 2)])
def test_raw_self_contacts_exclude_only_the_same_image(request, tmp_path, deep, separate, name, counts):
    """Raw self contacts use stored identity and placement ordinal together."""
    from test_port_p3_continuation import design, rings_of

    before = settings.flat_ratio_force_flattening
    try:
        settings.flat_ratio_force_flattening = 0.0
        path = design(tmp_path, deep)
        base = davinci.Layout(path).read_layer(1, 0)
        native = base.raw()
        with answered_natively():
            actual = getattr(native, name)(base.raw() if separate else native, *counts)
        # the frozen answer is the preserved body's on the flattened raw layer
        assert _matches(request, rings_of(actual))
    finally:
        settings.flat_ratio_force_flattening = before


@pytest.mark.parametrize("name,args", [
    ("without_area_ratio", (1,)), ("with_area_ratio", (1, 1)),
    ("with_holes", (.5,)), ("with_holes", (False,)),
])
def test_stored_filter_refusals_use_the_native_flat_kernel(request, tmp_path, monkeypatch, name, args):
    """An unsupported stored window keeps native execution after projection."""
    from davinci import _cpphier
    from test_cpphier_polygon_rows import _plant, _open
    from test_port_p3_continuation import rings_of

    before = settings.flat_ratio_force_flattening
    enabled, partial = _cpphier.set_enabled(True), _cpphier.set_partial_enabled(True)
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    try:
        path = _plant(tmp_path, part=True)
        settings.flat_ratio_force_flattening = 0.0
        native = _open(path)
        assert isinstance(native, _cpphier.HierCppLayer)
        with answered_natively():
            actual = getattr(native, name)(*args)
        # the frozen answer is the preserved body's on the flattened layer
        assert _matches(request, rings_of(actual))
    finally:
        _cpphier.set_enabled(enabled)
        _cpphier.set_partial_enabled(partial)
        settings.flat_ratio_force_flattening = before
