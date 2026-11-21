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
"""Stored simple rings answer invariant filters exactly as the flat route does.

Fixtures use the small GDS record writer; no external geometry program runs.
Marker comparisons retain the order and direction of both edges of each pair.
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, cpproute
from davinci.settings import settings
import _gdsgen as g

pytestmark = pytest.mark.host

L_RING = [(0, 0), (1000, 0), (1000, 500), (500, 500), (500, 1000), (0, 1000)]
T_RING = [(0, 500), (500, 500), (500, 0), (1000, 0), (1000, 500),
          (1500, 500), (1500, 1000), (0, 1000)]
U_RING = [(0, 0), (1500, 0), (1500, 1500), (1000, 1500),
          (1000, 500), (500, 500), (500, 1500), (0, 1500)]
SLOPE = [(0, 0), (1000, 0), (0, 1000)]
ACUTE = [(0, 0), (1000, 0), (1000, 577)]
OCTAGON = [(0, 300), (300, 0), (700, 0), (1000, 300),
           (1000, 700), (700, 1000), (300, 1000), (0, 700)]
OFFGRID = [(0, 0), (1000, 0), (1000, 500), (503, 500), (503, 1000), (0, 1000)]
COLLINEAR = [(0, 0), (503, 0), (1000, 0), (1000, 500), (500, 500), (500, 1000), (0, 1000)]
CIRCLE = np.rint(np.column_stack((np.cos(np.arange(32) * np.pi / 16 + np.pi / 40),
                                 np.sin(np.arange(32) * np.pi / 16 + np.pi / 40))) * 2000).astype(int) * 5
RINGS = [L_RING, T_RING, U_RING, SLOPE, ACUTE, OCTAGON, OFFGRID, COLLINEAR, CIRCLE.tolist()]


@pytest.fixture(autouse=True)
def _route(monkeypatch):
    """Use the host route and admit the tiny audited layouts.

    Yields
    ------
    None
        Restore settings and hierarchy switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = _cpphier.set_enabled(True), _cpphier.set_partial_enabled(True)
    yield
    _cpphier.set_partial_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _plant(tmp_path, rings=RINGS, part=False, offset=0, step=2000000, reverse=False, angle=None, mag=None):
    """Plant all eight orthogonal transforms, a tie and a small array."""
    drawn = b""
    for i, ring in enumerate(rings):  # loop-ok: fixture
        points = [(int(x) + i * 100000, int(y)) for x, y in ring]  # loop-ok: fixture
        drawn += g.boundary(1, 0, points[::-1] if reverse else points)
    leaf = g.structure("LEAF", drawn)
    placed = b""
    for turn in range(4):  # loop-ok: fixture
        for mirror in (False, True):  # loop-ok: fixture
            placed += g.sref("LEAF", 2000000 * (turn + 4 * mirror) + offset, 0,
                             reflect=mirror, angle=turn * 90 if angle is None else angle, mag=mag)
    placed += g.sref("LEAF", offset, 0, angle=angle, mag=mag)
    placed += g.aref("LEAF", 20000000, 0, 2, 2, step, 2000000)
    if part:
        placed += g.boundary(1, 0, [(30000000, 0), (30001000, 0), (30001000, 1000), (30000000, 1000)])
        placed += g.boundary(1, 0, [(30000500, 500), (30002000, 500), (30002000, 1500), (30000500, 1500)])
    path = tmp_path / "polygons.gds"
    path.write_bytes(g.library(leaf + g.structure("TOP", placed)))
    return str(path)


def _open(path):
    """Read through the same hierarchical entry used by the deck's subtraction."""
    layout = davinci.Layout(path)
    return layout.read_layer(1, 0) - layout.read_layer(2, 0)


def _flat(path, call):
    """Run a fresh read with hierarchical routing switched off."""
    was = _cpphier.set_enabled(False)
    try:
        return call(_open(path))
    finally:
        _cpphier.set_enabled(was)


def _pairs(layer):
    """Report marker tuples sorted without swapping the two directed edges."""
    first, second = _cpphier._pair_columns(layer)
    return sorted(map(tuple, np.concatenate((first, second), axis=1).tolist()))


def _polygons(layer):
    """Merged rings as sorted vertex sets, independent of ring start."""
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    result, at = [], 0
    for size in sizes:  # loop-ok: fixture comparison
        result.append(tuple(sorted(zip(x[at:at + size].tolist(), y[at:at + size].tolist()))))
        at += size
    return sorted(result)


@pytest.mark.parametrize("part", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name, args", [
    ("with_angle", (0, 87)), ("with_angle", (89, 91)), ("with_angle", (269, 271)),
    ("without_angle", (0, 87)), ("without_angle", (89, 271)), ("ongrid", (0.005,)),
    ("ongrid", (0.005, 0.010)),
])
def test_polygon_markers_equal_the_flat_route(tmp_path, part, reverse, name, args):
    path = _plant(tmp_path, part=part, reverse=reverse)
    layer = _open(path)
    assert isinstance(layer, _cpphier.HierCppLayer)
    assert np.any(layer._haudit.kinds[layer._hier_present()] == 2)
    before = _cpphier._ANSWERED[name]
    got = getattr(layer, name)(*args)
    assert _cpphier._ANSWERED[name] == before + 1
    assert _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is None
    assert _pairs(got) == _pairs(_flat(path, lambda v: getattr(v, name)(*args)))


@pytest.mark.parametrize("part", [False, True])
@pytest.mark.parametrize("name, bounds", [
    ("area_ratio", (1.270, 1.276)), ("without_area_ratio", (1.270, 1.276)),
    ("bbox_aspect_ratio", (0.9, 1.1)), ("without_bbox_aspect_ratio", (0.9, 1.1)),
])
def test_polygon_ratios_equal_the_flat_route(tmp_path, part, name, bounds):
    path = _plant(tmp_path, part=part)
    layer = _open(path)
    before = _cpphier._ANSWERED[name]
    got = getattr(layer, name)(*bounds)
    assert isinstance(got, _cpphier.HierCppLayer)
    assert _cpphier._ANSWERED[name] == before + 1
    assert _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is None
    assert _polygons(got) == _polygons(_flat(path, lambda v: getattr(v, name)(*bounds)))
    if name == "area_ratio":
        assert got.size == 12  # one circle per distinct placement


def _rows_with_vertices(layer, at_least=None, exactly=None):
    """The deck's vectorized vertex-count row selector, copied locally."""
    sizes = np.asarray(layer.sizes)
    keep = sizes == exactly if exactly is not None else sizes >= at_least
    return np.nonzero(keep)[0]


def _circle(polygon_check):
    """The exact circle chain used by the deck, without importing it."""
    maybe_circle = (
        polygon_check.area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1)
    )
    return maybe_circle.select(_rows_with_vertices(maybe_circle, at_least=16))


def test_exact_circle_chain_and_square_bbox_bound_refusal(tmp_path):
    path = _plant(tmp_path, part=True)
    before = _cpphier._REFUSED["bbox_aspect_ratio: a row at a bound"]
    got = _circle(_open(path))
    assert _cpphier._REFUSED["bbox_aspect_ratio: a row at a bound"] == before + 1
    assert _polygons(got) == _polygons(_flat(path, _circle))
    assert got.size == 12


def test_uniform_vertex_count_selection_keeps_the_stored_view(tmp_path):
    path = _plant(tmp_path)
    candidate = _open(path).area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(0.9, 1.1)
    assert isinstance(candidate, _cpphier.HierCppLayer)
    before = _cpphier._ANSWERED["select"]
    got = candidate.select(_rows_with_vertices(candidate, at_least=16))
    assert isinstance(got, _cpphier.HierCppLayer)
    assert _cpphier._ANSWERED["select"] == before + 1
    assert _cpphier._HANDLE_SLOT.__get__(candidate, cpproute.CppLayer) is None
    assert _polygons(got) == _polygons(_flat(path, _circle))


@pytest.mark.parametrize("offset, step", [(1, 2000000), (0, 2000001)])
def test_offgrid_placement_or_array_step_refuses(tmp_path, offset, step):
    path = _plant(tmp_path, rings=[L_RING], offset=offset, step=step)
    layer = _open(path)
    before = _cpphier._REFUSED["ongrid: a placement off the grid"]
    got = layer.ongrid(0.005)
    assert _cpphier._REFUSED["ongrid: a placement off the grid"] == before + 1
    assert _pairs(got) == _pairs(_flat(path, lambda v: v.ongrid(0.005)))


@pytest.mark.parametrize("name, args", [("with_angle", (0, 87)), ("ongrid", (0.005,)),
                                        ("area_ratio", (1.270, 1.276))])
def test_partial_switch_keeps_the_flat_answer(tmp_path, name, args):
    path = _plant(tmp_path)
    layer = _open(path)
    before = _cpphier._ANSWERED[name]
    _cpphier.set_partial_enabled(False)
    got = getattr(layer, name)(*args)
    assert _cpphier._ANSWERED[name] == before
    assert (_pairs(got) if name != "area_ratio" else _polygons(got)) == \
        (_pairs(_flat(path, lambda v: getattr(v, name)(*args))) if name != "area_ratio" else
         _polygons(_flat(path, lambda v: getattr(v, name)(*args))))


@pytest.mark.parametrize("angle, mag", [(30, None), (None, 2.0)])
def test_unproved_placements_retain_the_route(tmp_path, angle, mag):
    path = _plant(tmp_path, rings=[L_RING], angle=angle, mag=mag)
    before = sum(_cpphier._REFUSED.values())
    got = _open(path).with_angle(0, 87)
    assert sum(_cpphier._REFUSED.values()) > before
    assert _pairs(got) == _pairs(_flat(path, lambda v: v.with_angle(0, 87)))


def test_manhattan_acute_corners_need_no_projection(tmp_path, monkeypatch):
    path = _plant(tmp_path, rings=[L_RING, T_RING, U_RING])
    layer = _open(path)

    def unexpected(*args, **kwargs):
        raise AssertionError("a marker-free polygon row was projected")

    monkeypatch.setattr(_cpphier, "_projected_rings", unexpected)
    got = layer.with_angle(0, 87)
    assert got.size == 0
    assert _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is None


def test_mixed_vertex_counts_preserve_route_row_selection(tmp_path):
    path = _plant(tmp_path, rings=[L_RING, SLOPE])
    layer = _open(path)
    rows = _rows_with_vertices(layer, exactly=3)
    got = layer.select(rows)
    want = _flat(path, lambda v: v.select(_rows_with_vertices(v, exactly=3)))
    assert _polygons(got) == _polygons(want)
