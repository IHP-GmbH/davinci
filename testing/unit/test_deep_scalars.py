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
"""The DEEP scalar reductions: the flat answer without the flatten.

THE ORACLE IS THE ENGINE'S OWN FLATTEN plus direct arithmetic over the
projected rows -- the same rows the flat route would reduce -- computed
here rather than through the command so the assertion never compares a
route with itself. Every equality is EXACT integers: these reductions
are sums and extrema, and the deep forms were built to land on the very
same numbers, not near them.

WHAT ROUTES DEEP: a polygon OWNER at or below the flatten threshold.
Above it the flat route runs exactly as before (cheaper there); a
REFERENCE below it still refuses, because the subtree boxes and cell
weights describe the whole layer, not a subset -- pinned here so the
refusal stays a decision rather than becoming an accident.
"""

import numpy as np
import pytest


def _flat_oracle(layer):
    """bbox, area and perimeter of the flat projection, MERGED.

    The projected rows become a flat generated layer on the same
    layout, and the three scalars are that layer's own -- the flat
    route over the merged polygons, which is what the deep route must
    land on exactly: every command reads a layer through its merged
    polygons, the deep one in the cells' frames, and a projection's
    raw row sum would count every overlap between images twice.
    """
    fl = layer.flatten()
    twin = type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes, dtype=np.int64))
    return (tuple(twin.bbox.coords_dbu), int(twin.area().value),
            int(twin.perimeter().value))


@pytest.mark.parametrize("name,lay", [("promo", 5), ("nest", 5),
                                      ("skiplev", 5), ("hier", 8)])
def test_deep_scalars_match_the_flat_projection(opened, name, lay):
    """bbox / area / perimeter / is_empty on a deep owner, exactly.

    ``hier`` places at magnification 2, which is the case a pure count
    weight loses 17.6% on -- the area weight squares it, the perimeter
    weight takes it linearly, and both must land on the projection's
    own integers.
    """
    layout = opened(name)
    layer = layout.read_layer(lay, 0)
    assert layer.size, "fixture holds nothing on this layer"
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    box, area, per = _flat_oracle(layer)
    got = layer.bbox
    assert got.coords_dbu == box
    assert int(layer.area().value) == area
    assert int(layer.perimeter().value) == per
    assert layer.is_empty() is False


def test_a_skewed_design_still_answers_the_exact_box(opened):
    """30 degrees: the deep box table boxes a rotated BOX, which can
    exceed the true extents, so the non-quarter-turn guard must send
    bbox down the vertex route -- asserted against the projection."""
    layout = opened("edgeskew")
    layer = layout.read_layer(5, 0)
    fl = layer.flatten()
    fx, fy = np.asarray(fl.x), np.asarray(fl.y)
    want = (int(fx.min()), int(fy.min()), int(fx.max()), int(fy.max()))
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    got = layer.bbox
    assert got.coords_dbu == want


def test_join_of_two_references_on_one_deep_owner(opened):
    """The frame-free join: two disjoint selections of one deep layer
    combine by index, whatever the hierarchy -- rows, not geometry."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    a = layer.select(np.array([0, 2, 4]))
    b = layer.select(np.array([1, 3]))
    got = a.join(b)
    assert got.size == 5
    assert got.is_ref


def test_a_deep_reference_answers_through_its_merged_owner(opened):
    """A reference's rows are a SUBSET, and the scalar is the merged
    polygons' of that subset: the reference rides through its
    attributed owner into the deep merge, so the answer exists and is
    bounded by the whole layer's."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    ref = layer.select(np.array([0, 1]))
    got = int(ref.area().value)
    assert 0 < got <= int(layer.area().value)


def test_deep_count_and_size_still_answer(opened):
    """The two that never routed: pinned so the deep wave cannot
    regress what already worked."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    assert layer.hier_count() == layer.size == 11
    assert layer.count() == 17
