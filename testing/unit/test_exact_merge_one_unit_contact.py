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
"""Two shapes sharing a vertical edge ONE dbu long merge into one polygon.

The union joins two output edges that run together from an input vertex,
but it skipped that join where either edge ended within two units of the
vertex ("trivial"). A 1-dbu tab on a plate's right side, a 1-dbu bridge
between two plates, a 1-dbu square at a right corner: each shares a 1-dbu
vertical edge with the plate and came back as two polygons -- the same
area, but the false internal edge between them is an edge a width or space
check measures. A contact of two dbu, or on the left, top or bottom side,
was joined. On dense scenes of 1 to 12 dbu boxes, 134 of 600 merges left
such a pair. KLayout 0.30.9 merges each into one polygon. Clipper2 patch
0008: at an input vertex the join is exact (patch 0006), so it is made for
a contact of any length.

Held here against KLayout 0.30.9 -- the same polygons (count, and an empty
XOR) -- through ``Region.from_rings`` with ``merge`` and
``Region.from_spans``.
"""

import klayout.db as kdb
import numpy as np
import pytest

from davinci import _kernel

KEY = 8 << 16

pytestmark = pytest.mark.host


def _box(x0, y0, x1, y1):
    """A box as a ring of four vertices, clockwise (the product's outers)."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


SCENES = {
    "tab_right": [_box(0, 0, 10, 10), _box(10, 4, 11, 5)],
    "tab_right_tab_first": [_box(10, 4, 11, 5), _box(0, 0, 10, 10)],
    "tab_right_two_wide": [_box(0, 0, 10, 10), _box(10, 4, 12, 5)],
    "bridge": [_box(0, 0, 10, 10), _box(11, 0, 21, 10), _box(10, 4, 11, 5)],
    "corner_right_bottom": [_box(0, 0, 10, 10), _box(10, 0, 11, 1)],
    "corner_right_top": [_box(0, 0, 10, 10), _box(10, 9, 11, 10)],
    "tab_left": [_box(0, 0, 10, 10), _box(-1, 4, 0, 5)],
    "tab_top": [_box(0, 0, 10, 10), _box(4, 10, 5, 11)],
    "tab_right_two_tall": [_box(0, 0, 10, 10), _box(10, 4, 11, 6)],
}


def _stream(rings, dtype):
    """The rings as coordinate columns of `dtype` and int64 sizes."""
    xs = np.array([p[0] for r in rings for p in r], dtype=dtype)
    ys = np.array([p[1] for r in rings for p in r], dtype=dtype)
    return xs, ys, np.array([len(r) for r in rings], dtype=np.int64)


def _merges(rings):
    """The scene merged by the bridge's two ring merges."""
    return {
        "from_rings": _kernel.Region.from_rings(KEY, *_stream(rings, np.int64), merge=True),
        "from_spans": _kernel.Region.from_spans(KEY, *_stream(rings, np.int32), clockwise=True),
    }


def _klayout_merged(rings):
    """KLayout 0.30.9's merge of the rings."""
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.Polygon([kdb.Point(x, y) for x, y in r]))
    return raw.merged()


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (keyholes)."""
    x, y, sizes = region.rings()
    out = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.SimplePolygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


@pytest.mark.parametrize("scene", sorted(SCENES))
def test_a_one_unit_contact_merges_into_one_polygon(scene):
    rings = SCENES[scene]
    reference = _klayout_merged(rings)
    assert reference.count() == 1
    for name, merged in _merges(rings).items():  # loop-ok: two merges
        assert merged.count() == 1, name
        assert (_kl_of(merged) ^ reference).is_empty(), name


def test_dense_small_boxes_merge_as_klayout_merges():
    rnd = np.random.default_rng(11)
    for _ in range(60):  # loop-ok: sixty random scenes
        rings = []
        for _ in range(int(rnd.integers(20, 120))):  # loop-ok: fixture
            x, y = (int(v) for v in rnd.integers(0, 60, 2))
            w, h = (int(v) for v in rnd.integers(1, 13, 2))
            rings.append(_box(x, y, x + w, y + h))
        reference = _klayout_merged(rings)
        for name, merged in _merges(rings).items():  # loop-ok: two merges
            assert merged.count() == reference.count(), name
            assert (_kl_of(merged) ^ reference).is_empty(), name
