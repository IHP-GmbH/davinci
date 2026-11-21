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
"""Fill placement and remainder parity without external layout tools."""

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from davinci import _kernel
import test_port_p6_density as density_tests

layout_path = density_tests.layout_path


CASES = [
    dict(),
    dict(origin=(0, 0)),
    dict(origin=(0.317, -0.411), hstep=(3, 0.5), vstep=(-0.25, 2.5)),
    dict(hstep=3, vstep=2.5),
    dict(hstep=3, vstep=2.5, margin=(0.1, 0.2), multi=True),
    dict(hstep=3, vstep=2.5, margin=-0.05),
    dict(hstep=3, vstep=2.5, margin=(-1.2, 0)),
]


def placements(layer):
    """Placement boxes as an exact sorted multiset."""
    x, y, sizes, _ = layer.row_vertices()
    rows, offset = [], 0
    for count in sizes:
        count = int(count)
        xs, ys = np.asarray(x[offset:offset+count]), np.asarray(y[offset:offset+count])
        rows.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        offset += count
    return sorted(rows)


# The preserved fill body's placements and remainders on these cases,
# frozen in data/frozen/test_port_p6_fill.json (see _frozen).
FROZEN = Frozen(__file__)


def _same_placements(request, layer):
    """Whether a fill's placements are the preserved body's frozen ones."""
    got, want = FROZEN.expect(request, placements(layer), "placements")
    return got == want


def _same_remainder(request, left):
    """Whether a remainder covers exactly the preserved body's (KLayout XOR, frozen rings)."""
    import klayout.db as kdb

    import _klgeom

    rings = [list(map(list, ring)) for ring in _klgeom.row_rings(left)]
    got, want = FROZEN.expect(request, rings, "remainder")
    if "sha256" in want:          # a long answer is stored as its digest
        return got == want

    def region(polygons):
        out = kdb.Region()
        for ring in polygons:
            out.insert(kdb.Polygon([kdb.Point(int(x), int(y)) for x, y in ring]))
        return out

    return (region(_klgeom.row_rings(left)) ^ region(want)).is_empty()


@pytest.mark.parametrize("options", CASES)
@pytest.mark.parametrize("excluded", [False, True])
def test_fill_and_remainder_match_preserved_body(request, layout_path, options, excluded):
    """Both outputs agree, the native fill counted once."""
    options = dict(options)
    layout = davinci.Layout(layout_path)
    layer = layout.read_layer(1, 0)
    if excluded:
        options["exclude"] = layout.read_layer(2, 0)
    before = _kernel.port_p6_fill_stats()[0]
    got, left = layer.fill_with_left((0.1, -0.2, 2.1, 1.3), **options)
    assert _kernel.port_p6_fill_stats()[0] == before + 1
    assert _same_placements(request, got)
    assert _same_remainder(request, left)
    assert placements(layer.fill((0.1, -0.2, 2.1, 1.3), **options)) == placements(got)


@pytest.mark.parametrize("options", [CASES[0], CASES[4]])
def test_remainder_scopes_without_box_index(request, layout_path, options):
    """The bounded index and its scan fallback retain the same sloped crossings."""
    grid_limit = _kernel._box_grid_limit()
    try:
        layer = davinci.Layout(layout_path).read_layer(1, 0)
        _kernel._box_grid_limit(0)
        before = _kernel.port_p6_fill_stats()[0]
        placed, left = layer.fill_with_left((0.1, -0.2, 2.1, 1.3), **options)
        assert _kernel.port_p6_fill_stats()[0] == before + 1
        assert _same_placements(request, placed)
        assert _same_remainder(request, left)
    finally:
        _kernel._box_grid_limit(grid_limit)


def test_exclusion_and_empty_room(layout_path):
    layout = davinci.Layout(layout_path)
    layer = layout.read_layer(1, 0)
    placed, left = layer.fill_with_left((0, 0, 1, 1), exclude=layer)
    assert placed.size == left.size == 0
    empty = layout.read_layer(19, 0)
    assert empty.fill((0, 0, 1, 1), multi=True).size == 0


@pytest.mark.parametrize("options,match,error", [
    (dict(hstep=-1), "positive x", ValueError),
    (dict(hstep=(1, 2), vstep=(2, 1)), "cross product", ValueError),
    (dict(origin=(0, 0), multi=True), "multi", TypeError),
])
def test_refusals(layout_path, options, match, error):
    layer = davinci.Layout(layout_path).read_layer(1, 0)
    with pytest.raises(error, match=match):
        layer.fill((0, 0, 1, 1), **options)


@pytest.mark.parametrize("excluded", [False, True])
def test_fillable_region_is_computed_once(layout_path, excluded):
    """Counted: one whole-layer `input - exclude` on flat rows, none on deep rows.

    Deep rows take the per-group clip for the fillable region; the
    whole-layer boolean was computed for them as well and then dropped.
    """
    layout = davinci.Layout(layout_path)
    layer = layout.read_layer(1, 0)
    options = dict(hstep=3, vstep=2.5)
    if excluded:
        options["exclude"] = layer.sized(-0.4)
    calls, booleans = _kernel.port_p6_fill_stats()[:2]
    placed, left = layer.fill_with_left((0.1, -0.2, 2.1, 1.3), **options)
    after_calls, after_booleans = _kernel.port_p6_fill_stats()[:2]
    assert after_calls == calls + 1
    assert after_booleans - booleans == (1 if excluded and layout.is_flat else 0)
    # Excluded, only a 0.4 um rim stays fillable: no footprint fits, and the
    # remainder is the fillable region itself -- computed, and not empty.
    assert left.size > 0 and (excluded or placed.size > 0)


@pytest.mark.parametrize("options", CASES)
@pytest.mark.parametrize("excluded", [False, True])
def test_fill_without_remainder_matches_body(request, layout_path, options, excluded):
    """Prove each placement-only form independently of remainder comparisons."""
    options = dict(options)
    layout = davinci.Layout(layout_path)
    layer = layout.read_layer(1, 0)
    if excluded:
        options["exclude"] = layout.read_layer(2, 0)
    before = _kernel.port_p6_fill_stats()[0]
    got = layer.fill((0.1, -0.2, 2.1, 1.3), **options)
    assert _kernel.port_p6_fill_stats()[0] == before + 1
    assert _same_placements(request, got)
