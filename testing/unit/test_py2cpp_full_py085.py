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
"""The two-layer check's receiver selection against the reference body, and its scaling."""

import numpy as np
import pytest

from davinci import _cppchecks, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

KEY = 1 << 16
FEW = 16


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def octagon(cx, cy, r, c):
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def framed(box, hole):
    """A box with a hole as one keyhole ring."""
    x0, y0, x1, y1 = box
    hx0, hy0, hx1, hy1 = hole
    return [(hx0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0), (hx0, y0),
            (hx0, hy0), (hx0, hy1), (hx1, hy1), (hx1, hy0), (hx0, hy0)]


def region(rings):
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes)


def row_of_boxes(count, base=0):
    return [rect(base + 1000 * i, 0, base + 1000 * i + 100, 100) for i in range(count)]


def ref_near_partner(region, partner, reach, sloped_reach, few=FEW):
    """The reference body of ``_near_partner``."""
    mine = region.vertex_count()
    if partner.vertex_count() * few > mine:
        return region
    near = region.near_partner_edges(partner, reach, sloped_reach, mine // 4)
    return region if near is None else near


def same_region(got, want):
    assert got.count() == want.count()
    for a, b in zip(got.rings(), want.rings(), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert got.vertex_count() == want.vertex_count()
    assert got.is_empty() == want.is_empty()


NEAR_ONE = [rect(3150, 0, 3250, 100)]
SPAN_ALL = [rect(0, 0, 40000, 100)]
MANY_SMALL = [rect(100000 + 10 * i, 0, 100000 + 10 * i + 5, 5) for i in range(12)]
CASES = {
    "selects_one": (row_of_boxes(40), NEAR_ONE, 100, 100, "selected"),
    "sloped_reach": (row_of_boxes(40), [octagon(3500, 50, 40, 15)], 100, 400, "selected"),
    "default_sloped_reach": (row_of_boxes(40), [octagon(3200, 50, 40, 15)], 100, -1, "selected"),
    "with_hole": (row_of_boxes(40) + [framed((50000, 0, 52000, 2000), (50500, 500, 51500, 1500))],
                  [rect(52100, 0, 52200, 100)], 100, 100, "selected"),
    "reach_zero_touching": (row_of_boxes(40), [rect(3100, 0, 3200, 100)], 0, 0, "selected"),
    "bound_exceeded": (row_of_boxes(40), SPAN_ALL, 100, 100, "whole"),
    "many_partner_edges": (row_of_boxes(40), MANY_SMALL, 100, 100, "whole"),
    "empty_receiver": ([], NEAR_ONE, 100, 100, "whole"),
    "empty_partner": (row_of_boxes(40), [], 100, 100, None),
    "both_empty": ([], [], 100, 100, "whole"),
    "int32_edge": ([rect((1 << 31) - 120, 0, (1 << 31) - 20, 100)] + row_of_boxes(39, -(1 << 31)),
                   [rect((1 << 31) - 10, 0, (1 << 31) + 90, 100)], 100, 100, "selected"),
    "negative_side": ([rect(-(1 << 31) - 50, -50, -(1 << 31) + 50, 50)] + row_of_boxes(39, 10 ** 6),
                      [rect(-(1 << 31) + 100, 0, -(1 << 31) + 200, 100)], 100, 100, "selected"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_selection_matches_the_reference(name):
    receiver_rings, partner_rings, reach, sloped, expected = CASES[name]
    receiver, partner = region(receiver_rings) if receiver_rings else _kernel.Region.empty(KEY), \
        region(partner_rings) if partner_rings else _kernel.Region.empty(KEY)
    want = ref_near_partner(receiver, partner, reach, sloped)
    got = _cppchecks._near_partner(receiver, partner, reach, sloped)
    if expected == "whole":
        assert want is receiver and got is receiver
    elif expected == "selected":
        assert want is not receiver and got is not receiver
        assert 0 < got.count() < receiver.count()
    same_region(got, want)


def test_a_partner_overlapping_a_polygon_selects_it():
    receiver = region(row_of_boxes(40))
    partner = region([rect(0, 0, 100, 100)])
    got = _cppchecks._near_partner(receiver, partner, 100, 100)
    assert got is not receiver and got.count() == 1
    same_region(got, ref_near_partner(receiver, partner, 100, 100))


@pytest.mark.parametrize("few", [1, 2, 10, 1000])
def test_the_partner_share_follows_the_module_constant(monkeypatch, few):
    monkeypatch.setattr(_cppchecks, "_FEW_PARTNERS", few)
    receiver = region(row_of_boxes(40))
    partner = region(row_of_boxes(5, 3150))
    got = _cppchecks._near_partner(receiver, partner, 100, 100)
    want = ref_near_partner(receiver, partner, 100, 100, few)
    assert (want is receiver) == (got is receiver)
    same_region(got, want)


@pytest.mark.parametrize("few, whole", [(19, False), (20, False), (21, True)])
def test_the_share_boundary_is_exact(few, whole):
    # 160 receiver vertices: a partner of 8 vertices is whole only past 20 per vertex
    receiver = region(row_of_boxes(40))
    partner = region([rect(3150, 0, 3250, 100), rect(5150, 0, 5250, 100)])
    want = ref_near_partner(receiver, partner, 100, 100, few)
    got = _kernel.distance_near_partner(receiver, partner, 100, 100, few)
    assert (want is receiver) == whole and (got is receiver) == whole
    same_region(got, want)


def test_a_negative_reach_is_refused_only_once_the_partner_is_small():
    receiver = region(row_of_boxes(40))
    small, big = region(NEAR_ONE), region(MANY_SMALL)
    with pytest.raises(ValueError) as want:
        ref_near_partner(receiver, small, -1, -1)
    with pytest.raises(ValueError) as got:
        _cppchecks._near_partner(receiver, small, -1, -1)
    assert str(got.value) == str(want.value)
    # two faults: the partner is too big to select, and the reach is negative: no refusal
    assert ref_near_partner(receiver, big, -1, -1) is receiver
    assert _cppchecks._near_partner(receiver, big, -1, -1) is receiver
    # an empty receiver reads whole before the reach is looked at
    empty = _kernel.Region.empty(KEY)
    assert _cppchecks._near_partner(empty, small, -1, -1) is empty


def test_the_binding_refuses_a_missing_region():
    receiver = region(row_of_boxes(4))
    with pytest.raises(TypeError):
        _kernel.distance_near_partner(None, receiver, 100, 100, FEW)
    with pytest.raises(TypeError):
        _kernel.distance_near_partner(receiver, None, 100, 100, FEW)
