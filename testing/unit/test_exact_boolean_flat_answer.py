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
"""A big exact ``and`` / ``not`` read as Clipper2's flat answer gives the tree's rows, byte for byte.

One task of the exact boolean -- a few A polygons against more than 512
paths of B -- used to read Clipper2's answer TREE, whose owner resolution
grows with every cut of the subject: on IHP's OpenTestChip ``gatpoly -
activ`` spent 208 s in one task of two poly combs against 694 activ strips
(2.7 M pieces), and 9 s reading the same answer as flat paths. A hole-free
answer is now read flat; one with a hole is computed again as a tree.

What is pinned, on one build through the test switch: every scene answers
the SAME rows -- vertex for vertex, in the same order, with the same
polygon count and the same merged view -- with the flat reading on and
off; the hole-free scenes did take the flat reading and the holed ones
were computed again as a tree (counted).
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 1 << 16


def _box(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _comb(fingers, pitch, width, height, slant=0):
    """One polygon: a spine along y = 0..100 and ``fingers`` teeth rising from it.

    Each tooth is ``width`` wide and leans ``slant`` dbu in x over its
    ``height`` (0: upright, else sloped edges whose crossings round).
    """
    # counter-clockwise: along the spine's bottom, then leftwards over its
    # top, up and down each tooth; the last tooth ends at (0, 100)
    ring = [(0, 0), (fingers * pitch, 0), (fingers * pitch, 100)]
    for k in reversed(range(fingers)):                    # loop-ok: fixture
        x = k * pitch
        ring += [(x + width, 100), (x + width + slant, 100 + height),
                 (x + slant, 100 + height), (x, 100)]
    return [ring]


def _strips(count, pitch, height, x1):
    """``count`` horizontal strips of ``height`` crossing the comb's teeth."""
    return [_box(-50, 200 + k * pitch, x1 + 50, 200 + k * pitch + height)
            for k in range(count)]                        # loop-ok: fixture


def _islands(count, pitch, size, y0):
    """``count`` small squares in a row starting at (10, y0): holes in what covers them."""
    return [_box(10 + k * pitch, y0, 10 + k * pitch + size, y0 + size)
            for k in range(count)]                        # loop-ok: fixture


def _region(rings):
    """Our exact merge of ``rings``."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)       # loop-ok: fixture
    return _kernel.Region.from_rings(KEY, x, y, sizes, merge=True)


COMB = _comb(40, 300, 100, 60_000)
SLANTED = _comb(40, 300, 100, 60_000, slant=170)
STRIPS = _strips(600, 100, 40, 40 * 300)
PLATE = [_box(0, 0, 600 * 30 + 20, 40)]
# (A, B, whether `-` has a hole), each with more than 512 paths in its task
SCENES = {
    "comb_strips": (COMB, STRIPS, False),
    "slanted_comb_strips": (SLANTED, STRIPS, False),
    "plate_islands": (PLATE, _islands(600, 30, 10, 10), True),
    "comb_spine_islands": (COMB, _islands(560, 21, 8, 40) + STRIPS[:10], True),
}


def _answer(a, b, op, flat):
    """``a op b`` as rows, with the flat reading on or off.

    Returns
    -------
    tuple
        The pieces' polygon count and ring stream ``(x, y, sizes)``, then
        the merged view's (or None).
    """
    old = _kernel._set_flat_boolean_answers(flat)
    try:
        pieces, view = a.boolean_split(b, op)
    finally:
        _kernel._set_flat_boolean_answers(old)

    def rows(region):
        """A region's polygon count and rings."""
        x, y, sizes = region.rings()
        return region.count(), np.asarray(x), np.asarray(y), np.asarray(sizes)

    return rows(pieces), (None if view is None else rows(view))


def _same(got, want):
    """Two :func:`_answer` results, value for value."""
    for mine, theirs in zip(got, want):
        if theirs is None:
            assert mine is None
            continue
        assert mine[0] == theirs[0]
        for m, t in zip(mine[1:], theirs[1:]):
            np.testing.assert_array_equal(m, t)


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("scene", sorted(SCENES))
def test_the_flat_reading_answers_the_trees_rows(scene, op):
    rings_a, rings_b, holed = SCENES[scene]
    a, b = _region(rings_a), _region(rings_b)
    taken, again = _kernel._flat_boolean_answer_counts()
    flat = _answer(a, b, op, True)
    now = _kernel._flat_boolean_answer_counts()
    tree = _answer(a, b, op, False)
    _same(flat, tree)
    assert flat[0][0] > 0
    if op == "not" and holed:
        # the answer has holes: computed again as a tree
        assert now[1] > again
    else:
        assert now[0] > taken
        # hole-free: one ring per polygon (a holed one reads as one
        # stitched ring, so this alone would not tell)
        assert int(flat[0][3].size) == flat[0][0]
    # the switch's off position never reads flat
    assert _kernel._flat_boolean_answer_counts() == now
