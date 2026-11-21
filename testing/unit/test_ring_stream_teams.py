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
"""A region's ring stream takes a thread team only where the work pays for it, and writes the same bytes either way.

``Region.rings()`` writes every region a command hands back (``bridge::ring_stream``). It opened a thread team for
every batch of 8,192 polygons of a region holding a hole somewhere, though most polygons are a hull or a ring with
one small hole: on GF180 caravel_18100002 the comp region of each PL.5a_LV / PL.5b_LV ``separation`` (~300k
polygons) took 72 teams a call, each slower than the batch is serially, and the spinning threads cost ~6 CPU-s a
call where release 1.2.0 streamed on one thread (3.4 CPU-s the rule against 9.4). Now only polygons with holes
build a contour, on a team past the measured join work, and hulls are copied as they stand. The counter
(``_ring_stream_teams``) holds a region of light polygons to no team at all, and the bytes are those of one thread.
"""

import hashlib

import numpy as np
import pytest

from davinci import _kernel

pytestmark = pytest.mark.host

KEY = 8 << 16


def _squares(corners, side):
    """A merged region of side x side squares at the (x0, y0) corners."""
    n = len(corners)
    x = np.repeat(corners[:, 0], 4) + np.tile(np.array([0, side, side, 0], dtype=np.int64), n)
    y = np.repeat(corners[:, 1], 4) + np.tile(np.array([0, 0, side, side], dtype=np.int64), n)
    return _kernel.Region.from_rings(KEY, x, y, np.full(n, 4, dtype=np.int64), merge=True)


def _region(boxes=0, rings=0, plates=0, holes=0):
    """60x60 boxes, 60x60 squares with one 20x20 hole, and plates of `holes` 10x10 holes, all apart -- every hole
    cut by an exact boolean, so each is a real hole of its polygon."""
    k = np.arange(boxes + rings, dtype=np.int64)
    corners = np.stack(((k % 500) * 100, (k // 500) * 100), axis=1)
    solid = _squares(corners, 60)
    cut = _squares(corners[boxes:] + 20, 20) if rings else None
    if plates:
        per_row = int(holes ** 0.5) + 1
        side = 30 * per_row + 10
        base = np.stack((np.zeros(plates, dtype=np.int64), -(np.arange(plates, dtype=np.int64) + 1) * (side + 100)), 1)
        h = np.arange(holes, dtype=np.int64)
        offsets = np.stack((10 + 30 * (h % per_row), 10 + 30 * (h // per_row)), 1)
        solid = solid.boolean(_squares(base, side), "or")
        pits = _squares((base[:, None, :] + offsets[None, :, :]).reshape(-1, 2), 10)
        cut = pits if cut is None else cut.boolean(pits, "or")
    return solid if cut is None else solid.boolean(cut, "not")


def _stream(region, threads):
    """The region's ring stream at `threads` threads (the setting restored after), as an md5 and the ring count."""
    before = _kernel.max_threads()
    _kernel.set_threads(threads)
    try:
        x, y, sizes = (np.asarray(c) for c in region.rings())
    finally:
        _kernel.set_threads(before)
    return hashlib.md5(x.tobytes() + y.tobytes() + sizes.tobytes()).hexdigest(), len(sizes)


def test_a_region_of_light_polygons_opens_no_team():
    """60,000 one-hole rings and 60,000 boxes (eight and four vertices a polygon, 15 batches) stream on one thread."""
    region = _region(boxes=60_000, rings=60_000)
    before = _kernel._ring_stream_teams()
    _digest, count = _stream(region, 8)
    assert _kernel._ring_stream_teams() - before == 0
    assert count == 120_000
    assert region.vertex_count() == 60_000 * 4 + 60_000 * 8      # every ring holds its hole


def test_a_hull_only_region_opens_no_team():
    """A region of boxes alone (the hull-only path) copies on one thread."""
    region = _region(boxes=120_000)
    before = _kernel._ring_stream_teams()
    _stream(region, 8)
    assert _kernel._ring_stream_teams() - before == 0


def test_plates_of_many_holes_still_take_a_team():
    """16 plates of 400 holes (about 1e7 join work in one batch, where a team was measured 3x faster) take one."""
    region = _region(plates=16, holes=400)
    before = _kernel._ring_stream_teams()
    _stream(region, 8)
    assert _kernel._ring_stream_teams() - before == 1


@pytest.mark.parametrize("scene", [
    {"boxes": 8}, {"rings": 8}, {"boxes": 20_000, "rings": 20_000}, {"rings": 9_000},
    {"plates": 3, "holes": 400}, {"plates": 40, "holes": 40}, {"boxes": 9_000, "rings": 9_000, "plates": 4, "holes": 900},
])
def test_the_stream_is_the_same_at_one_and_many_threads(scene):
    """Every mix of hulls, one-hole rings and many-hole plates, on both sides of the team lines, writes one thread's
    bytes at eight threads, one ring a polygon."""
    region = _region(**scene)
    alone = _stream(region, 1)
    assert _stream(region, 8) == alone
    assert alone[1] == scene.get("boxes", 0) + scene.get("rings", 0) + scene.get("plates", 0)
