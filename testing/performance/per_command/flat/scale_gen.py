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
"""The at-scale subjects for the nine distance checks, one generator per command.

WHAT THIS MAKES. A flat GDS -- one cell, no instances -- of the size the
distance checks' cost structure shows itself at: about 5,000,000
polygons on one layer for the single-layer checks (``width``, ``space``,
``isolated``, ``ongrid``) and about 1,000,000 against 1,000,000 for the
two-layer ones (``separation``, ``sep``, ``enclosed``, ``enclosing``,
``overlap``). The subject is a grid of TILES eight microns apart, each
holding one MOTIF drawn from the command's own catalogue, so no tile
ever sees another at the rule distance and every marker is decided
inside its tile.

WITH DISTANCE VARIATION, which is the whole point: every motif draws
its critical distance from a spread around the rule -- comfortably
inside (a violation), one database unit inside, exactly the rule, one
unit outside, comfortably outside -- so the predicate branches on every
tile rather than answering the same way five million times. Where the
geometry is a 3-4-5 slope the exact distances come in fives, and the
one-unit cases become five-unit cases; where it is 45 degrees the
distance is irrational and the reference's ROUNDED compare decides,
which is exactly the path a corpus of rectangles
never reaches.

WITH VARIED SHAPES: wires, L's, notched U's, right triangles with acute
corners (the angle criterion), octagons, 45-degree and 3-4-5 bars (the
sloped-edge paths), keyholes (a hole facing its hull), partially
projecting pairs (the projection window), corner-to-corner pairs (the
euclidean-versus-projection metrics), shielded triples, kissing and
abutting pairs (the zero-distance modes), and off-grid vertices.

DETERMINISTIC: NumPy's PCG64 seeded from the command line, every draw
in a fixed order, so the same seed writes the same bytes -- a timing is
comparable to another only when the geometry is identical.

STREAMED: one row of tiles at a time is built, encoded with a
vectorised GDS writer, and written; the whole subject is never in
memory. A provenance file beside the layout records the counts, the
seed, the byte size and this file's digest, so a recorded timing can
be traced to the exact geometry that produced it.

THE LAYOUTS ARE NOT COMMITTED: they go to the output folder named on
the command line; only this generator is.

    python scale_gen.py --command width --seed 20260904 --out <dir>
    python scale_gen.py --command separation --scale 0.01 --out <dir>
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen                                                # noqa: E402

DBU = 1000
RULE = 500
GRID = 5
A_LAYER, B_LAYER = (1, 0), (2, 0)
TOP = "SCALE"
PITCH = 8000
JITTER = 400

# THE SPREAD AROUND THE RULE, in dbu: comfortably inside, a hundred
# inside, one inside, exact, one outside, a hundred outside, comfortably
# outside. The weights put a third of every subject within one unit of
# the rule, where the predicate is decided by exactness.
DELTAS = np.array([-200, -100, -1, 0, 1, 100, 300], dtype=np.int64)
DELTAS5 = np.array([-200, -100, -5, 0, 5, 100, 300], dtype=np.int64)
DELTA_P = np.array([0.15, 0.15, 0.12, 0.12, 0.12, 0.17, 0.17])
ROOT2 = 1.4142135623730951

COMMANDS = ("width", "space", "isolated", "ongrid", "separation", "sep",
            "enclosed", "enclosing", "overlap")
SINGLE = ("width", "space", "isolated", "ongrid")
TARGET_SINGLE = 5_000_000
TARGET_PAIR = 1_000_000


# --------------------------------------------------------------- drawing

def _delta(rng, n, fives=False):
    """Draw ``n`` offsets around the rule.

    Parameters
    ----------
    rng : numpy.random.Generator
        The stream.
    n : int
        How many.
    fives : bool, optional
        Multiples of five, for 3-4-5 geometry.

    Returns
    -------
    numpy.ndarray
        int64 offsets in dbu.
    """
    table = DELTAS5 if fives else DELTAS
    return table[rng.choice(len(table), size=n, p=DELTA_P)]


def _ints(rng, n, low, high):
    """Draw ``n`` integers in ``[low, high)``.

    Parameters
    ----------
    rng : numpy.random.Generator
        The stream.
    n : int
        How many.
    low, high : int
        The range.

    Returns
    -------
    numpy.ndarray
        int64.
    """
    return rng.integers(low, high, size=n, dtype=np.int64)


def _ring(*corners):
    """Stack per-vertex coordinate arrays into ``(n, k, 2)``.

    Parameters
    ----------
    *corners : tuple of numpy.ndarray
        ``(x, y)`` arrays, one per vertex, each of length ``n``.

    Returns
    -------
    numpy.ndarray
        int64 rings.
    """
    return np.stack([np.stack([x, y], axis=-1) for x, y in corners], axis=1)


def _rect(x0, y0, w, h):
    """Axis-parallel boxes.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Lower-left corners.
    w, h : numpy.ndarray
        Sizes.

    Returns
    -------
    numpy.ndarray
        ``(n, 4, 2)``.
    """
    return _ring((x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h))


def _bar45(x0, y0, c, length):
    """45-degree bars between the lines ``y = x`` and ``y = x + c``.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    c : numpy.ndarray
        The vertical offset between the two lines; the perpendicular
        width is ``c / sqrt(2)``, irrational, so the reference's rounded
        distance decides.
    length : numpy.ndarray
        Extent along x.

    Returns
    -------
    numpy.ndarray
        ``(n, 4, 2)``.
    """
    return _ring((x0, y0), (x0 + length, y0 + length),
                 (x0 + length, y0 + length + c), (x0, y0 + c))


def _bar345(x0, y0, w, k):
    """Bars along the direction ``(4, 3)`` with an EXACT perpendicular width.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    w : numpy.ndarray
        The width, a multiple of five.
    k : numpy.ndarray
        Length in steps of ``(4, 3)``.

    Returns
    -------
    numpy.ndarray
        ``(n, 4, 2)``; the normal offset is ``(3, -4) * w / 5``.
    """
    m = w // 5
    return _ring((x0, y0), (x0 + 4 * k, y0 + 3 * k),
                 (x0 + 4 * k + 3 * m, y0 + 3 * k - 4 * m), (x0 + 3 * m, y0 - 4 * m))


def _lshape(x0, y0, w1, w2, l1, l2):
    """L-shaped polygons: a horizontal arm of width ``w1`` and a vertical one of ``w2``.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    w1, w2 : numpy.ndarray
        Arm widths.
    l1, l2 : numpy.ndarray
        Arm lengths.

    Returns
    -------
    numpy.ndarray
        ``(n, 6, 2)``.
    """
    return _ring((x0, y0), (x0 + l1, y0), (x0 + l1, y0 + w1), (x0 + w2, y0 + w1),
                 (x0 + w2, y0 + l2), (x0, y0 + l2))


def _ushape(x0, y0, arm, slot, height, base):
    """Notched U's: two arms ``arm`` wide around a slot ``slot`` wide.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    arm, slot : numpy.ndarray
        The arm width and the slot width -- the slot is an INTRA-polygon
        space that ``space`` finds and ``isolated`` does not.
    height, base : numpy.ndarray
        Total height and the base thickness.

    Returns
    -------
    numpy.ndarray
        ``(n, 8, 2)``.
    """
    w = 2 * arm + slot
    return _ring((x0, y0), (x0 + w, y0), (x0 + w, y0 + height),
                 (x0 + arm + slot, y0 + height), (x0 + arm + slot, y0 + base),
                 (x0 + arm, y0 + base), (x0 + arm, y0 + height), (x0, y0 + height))


def _triangle(x0, y0, b, h):
    """Right triangles, whose two other corners are acute.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        The right-angle corner.
    b, h : numpy.ndarray
        Base and height.

    Returns
    -------
    numpy.ndarray
        ``(n, 3, 2)``.
    """
    return _ring((x0, y0), (x0 + b, y0), (x0, y0 + h))


def _octagon(x0, y0, s, ch):
    """Octagons of across-flats size ``s`` with 45-degree chamfers ``ch``.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Lower-left of the bounding box.
    s : numpy.ndarray
        The bounding box side, the width across the flats.
    ch : numpy.ndarray
        The chamfer, so the width across the sloped faces is
        ``s - ch * (2 - sqrt 2)`` -- irrational, rounded by the check.

    Returns
    -------
    numpy.ndarray
        ``(n, 8, 2)``.
    """
    return _ring((x0 + ch, y0), (x0 + s - ch, y0), (x0 + s, y0 + ch),
                 (x0 + s, y0 + s - ch), (x0 + s - ch, y0 + s), (x0 + ch, y0 + s),
                 (x0, y0 + s - ch), (x0, y0 + ch))


def _keyhole(x0, y0, size, ring):
    """Donuts written as keyholes: a box with a hole, cut at the bottom.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    size : numpy.ndarray
        Outer side.
    ring : numpy.ndarray
        The ring width on every side -- the hole faces its hull at
        exactly this distance.

    Returns
    -------
    numpy.ndarray
        ``(n, 11, 2)``: the hull, the cut line in, the hole, and back.
    """
    a, b = x0 + ring, y0 + ring
    c, d = x0 + size - ring, y0 + size - ring
    return _ring((x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size),
                 (x0, b), (a, b), (a, d), (c, d), (c, b), (a, b), (x0, b))


def _stairs(x0, y0, steps, rise, run, width):
    """Staircase polygons with ``2 * steps + 2`` vertices.

    Parameters
    ----------
    x0, y0 : numpy.ndarray
        Origins.
    steps : int
        How many steps; one polygon class per value.
    rise, run : numpy.ndarray
        Step sizes.
    width : numpy.ndarray
        The vertical drop below the stairs.

    Returns
    -------
    numpy.ndarray
        ``(n, 2 * steps + 2, 2)``.
    """
    pts = [(x0, y0), (x0 + (steps + 1) * run, y0)]
    for i in range(steps, -1, -1):                       # loop-ok: args
        pts.append((x0 + (i + 1) * run, y0 + width + (steps - i) * rise))
        pts.append((x0 + i * run, y0 + width + (steps - i) * rise))
    return _ring(*pts)


# ---------------------------------------------------------------- motifs
#
# A motif takes the stream and the tile origins and returns a list of
# ``(layer, rings)`` groups, every ring of one group with the same
# vertex count. ``POLYS`` is how many polygons a tile of it holds, used
# to size the grid for a target count.

def m_wire(rng, x, y):
    """A wire whose width is the rule plus a delta, either orientation."""
    n = len(x)
    w = RULE + _delta(rng, n)
    length = _ints(rng, n, 1500, 5000)
    flip = rng.random(n) < 0.5
    return [(A_LAYER, _rect(x, y, np.where(flip, w, length), np.where(flip, length, w)))]


def m_lshape(rng, x, y):
    """An L with two independently varied arm widths."""
    n = len(x)
    return [(A_LAYER, _lshape(x, y, RULE + _delta(rng, n), RULE + _delta(rng, n),
                              _ints(rng, n, 2000, 5000), _ints(rng, n, 2000, 5000)))]


def m_notch(rng, x, y):
    """A U whose slot is the rule plus a delta: an intra-polygon space."""
    n = len(x)
    return [(A_LAYER, _ushape(x, y, RULE + _delta(rng, n), RULE + _delta(rng, n),
                              _ints(rng, n, 2000, 4500), _ints(rng, n, 400, 1200)))]


def m_bar45(rng, x, y):
    """A 45-degree bar whose perpendicular width rounds to the rule or one off it."""
    n = len(x)
    c = np.rint(RULE * ROOT2).astype(np.int64) + _delta(rng, n)
    return [(A_LAYER, _bar45(x, y, c, _ints(rng, n, 1500, 4000)))]


def m_bar345(rng, x, y):
    """A 3-4-5 bar of an EXACT perpendicular width around the rule."""
    n = len(x)
    return [(A_LAYER, _bar345(x, y + 2500, RULE + _delta(rng, n, fives=True),
                              _ints(rng, n, 300, 900)))]


def m_triangle(rng, x, y):
    """A right triangle: two acute corners the angle criterion reports."""
    n = len(x)
    return [(A_LAYER, _triangle(x, y, _ints(rng, n, 1000, 5000), _ints(rng, n, 300, 5000)))]


def m_octagon(rng, x, y):
    """An octagon whose width across the flats is the rule plus a delta."""
    n = len(x)
    s = RULE + _delta(rng, n) + _ints(rng, n, 0, 2) * 1500
    return [(A_LAYER, _octagon(x, y, s, s // _ints(rng, n, 3, 8)))]


def m_keyhole(rng, x, y):
    """A donut written as a keyhole, its ring width around the rule."""
    n = len(x)
    return [(A_LAYER, _keyhole(x, y, _ints(rng, n, 3000, 5500), RULE + _delta(rng, n)))]


def m_pair(rng, x, y):
    """Two wires at a gap around the rule, projecting on each other by a varied amount.

    The offset runs from a full overlap through partial to NONE, where
    only the corner-to-corner euclidean distance can decide.
    """
    n = len(x)
    l1, l2 = _ints(rng, n, 1500, 4000), _ints(rng, n, 1500, 4000)
    h1, h2 = _ints(rng, n, 300, 900), _ints(rng, n, 300, 900)
    g = RULE + _delta(rng, n)
    ox = _ints(rng, n, -1200, 3500)
    return [(A_LAYER, _rect(x, y, l1, h1)),
            (A_LAYER, _rect(x + ox, y + h1 + g, l2, h2))]


def m_corner(rng, x, y):
    """Two boxes corner to corner at a 3-4-5 euclidean distance around the rule."""
    n = len(x)
    m = (RULE + _delta(rng, n, fives=True)) // 5
    a = _ints(rng, n, 800, 2500)
    return [(A_LAYER, _rect(x, y, a, a)),
            (A_LAYER, _rect(x + a + 3 * m, y + a + 4 * m, a, a))]


def m_pair45(rng, x, y):
    """Two parallel 45-degree bars, their gap rounding to the rule or one off."""
    n = len(x)
    length = _ints(rng, n, 1500, 3500)
    c = _ints(rng, n, 300, 900)
    gap = np.rint(RULE * ROOT2).astype(np.int64) + _delta(rng, n)
    return [(A_LAYER, _bar45(x, y, c, length)),
            (A_LAYER, _bar45(x, y + c + gap, _ints(rng, n, 300, 900), length))]


def m_shield(rng, x, y):
    """Three wires: the outer pair at a gap around twice the rule, a LONGER one between.

    The middle wire crosses both ends of the outer pair, so the outer
    pair is shielded; the two near gaps are each around the rule.
    """
    n = len(x)
    h = _ints(rng, n, 200, 500)
    g1, g2 = RULE + _delta(rng, n), RULE + _delta(rng, n)
    length = _ints(rng, n, 2000, 4500)
    ext = _ints(rng, n, 100, 500)
    return [(A_LAYER, _rect(x + ext, y, length, h)),
            (A_LAYER, _rect(x, y + h + g1, length + 2 * ext, h)),
            (A_LAYER, _rect(x + ext, y + 2 * h + g1 + g2, length, h))]


def m_lfacing(rng, x, y):
    """An L and a wire facing its inner corner across a gap around the rule."""
    n = len(x)
    w1, w2 = _ints(rng, n, 300, 800), _ints(rng, n, 300, 800)
    g = RULE + _delta(rng, n)
    return [(A_LAYER, _lshape(x, y, w1, w2, _ints(rng, n, 3000, 5000), _ints(rng, n, 3000, 5000))),
            (A_LAYER, _rect(x + w2 + g, y + w1 + g, _ints(rng, n, 500, 2000),
                            _ints(rng, n, 500, 2000)))]


def _on_grid(v):
    """Snap coordinates to the grid."""
    return (v // GRID) * GRID


def m_grid_rect(rng, x, y):
    """A box on the grid, a third of them with one vertex nudged off it."""
    n = len(x)
    pts = _rect(_on_grid(x), _on_grid(y), _on_grid(_ints(rng, n, 500, 4000)),
                _on_grid(_ints(rng, n, 500, 4000)))
    return [(A_LAYER, _nudge(rng, pts))]


def m_grid_stairs(rng, x, y):
    """A staircase of a varied vertex count on the grid, some vertices nudged off."""
    n = len(x)
    out = []
    steps = rng.integers(1, 5, size=n)
    for k in range(1, 5):                                # loop-ok: args
        sel = np.nonzero(steps == k)[0]
        if sel.size:
            pts = _stairs(_on_grid(x[sel]), _on_grid(y[sel]), k,
                          _on_grid(_ints(rng, sel.size, 200, 800)),
                          _on_grid(_ints(rng, sel.size, 200, 1000)),
                          _on_grid(_ints(rng, sel.size, 300, 1200)))
            out.append((A_LAYER, _nudge(rng, pts)))
    return out


def m_grid_octagon(rng, x, y):
    """An octagon on the grid, its chamfer sometimes off it."""
    n = len(x)
    s = _on_grid(_ints(rng, n, 1000, 4000))
    pts = _octagon(_on_grid(x), _on_grid(y), s, _on_grid(s // 4))
    return [(A_LAYER, _nudge(rng, pts))]


def _nudge(rng, pts):
    """Move one vertex of a third of the rings off the grid by one to four units.

    Parameters
    ----------
    rng : numpy.random.Generator
        The stream.
    pts : numpy.ndarray
        ``(n, k, 2)`` rings on the grid.

    Returns
    -------
    numpy.ndarray
        The rings, a third of them with one off-grid vertex.
    """
    n, k = pts.shape[0], pts.shape[1]
    hit = np.nonzero(rng.random(n) < 0.34)[0]
    if hit.size:
        v = rng.integers(0, k, size=hit.size)
        axis = rng.integers(0, 2, size=hit.size)
        pts[hit, v, axis] += rng.integers(1, GRID, size=hit.size)
    return pts


def m_sep_pair(rng, x, y):
    """An A wire and a B wire at a gap around the rule, projection varied."""
    n = len(x)
    l1, l2 = _ints(rng, n, 1500, 4000), _ints(rng, n, 1500, 4000)
    h1, h2 = _ints(rng, n, 300, 900), _ints(rng, n, 300, 900)
    g = RULE + _delta(rng, n)
    return [(A_LAYER, _rect(x, y, l1, h1)),
            (B_LAYER, _rect(x + _ints(rng, n, -1200, 3500), y + h1 + g, l2, h2))]


def m_sep_corner(rng, x, y):
    """An A box and a B box corner to corner at a 3-4-5 distance around the rule."""
    n = len(x)
    m = (RULE + _delta(rng, n, fives=True)) // 5
    a, b = _ints(rng, n, 800, 2500), _ints(rng, n, 800, 2500)
    return [(A_LAYER, _rect(x, y, a, a)),
            (B_LAYER, _rect(x + a + 3 * m, y + a + 4 * m, b, b))]


def m_sep_touch(rng, x, y):
    """A and B kissing at a corner or abutting along an edge: the zero-distance modes."""
    n = len(x)
    a, b = _ints(rng, n, 800, 2500), _ints(rng, n, 800, 2500)
    kiss = rng.random(n) < 0.5
    return [(A_LAYER, _rect(x, y, a, a)),
            (B_LAYER, _rect(x + a, np.where(kiss, y + a, y + _ints(rng, n, 0, 400)), b, b))]


def m_sep45(rng, x, y):
    """A 45-degree A bar and a parallel B bar at a rounded gap around the rule."""
    n = len(x)
    length = _ints(rng, n, 1500, 3500)
    c = _ints(rng, n, 300, 900)
    gap = np.rint(RULE * ROOT2).astype(np.int64) + _delta(rng, n)
    return [(A_LAYER, _bar45(x, y, c, length)),
            (B_LAYER, _bar45(x, y + c + gap, _ints(rng, n, 300, 900), length))]


def m_enc_box(rng, x, y):
    """A B via inside an A box, each side's enclosure its own delta around the rule."""
    n = len(x)
    lft, bot = RULE + _delta(rng, n), RULE + _delta(rng, n)
    rgt, top = RULE + _delta(rng, n), RULE + _delta(rng, n)
    w, h = _ints(rng, n, 300, 2500), _ints(rng, n, 300, 2500)
    return [(A_LAYER, _rect(x, y, lft + w + rgt, bot + h + top)),
            (B_LAYER, _rect(x + lft, y + bot, w, h))]


def m_enc_out(rng, x, y):
    """A B shape hanging out of its A box on one side."""
    n = len(x)
    e = RULE + _delta(rng, n)
    w, h = _ints(rng, n, 300, 2000), _ints(rng, n, 300, 2000)
    over = _ints(rng, n, 50, 600)
    return [(A_LAYER, _rect(x, y, e + w + e, e + h + e)),
            (B_LAYER, _rect(x + e + w + e - over, y + e, w, h))]


def m_enc_oct(rng, x, y):
    """A B box inside an A octagon: the enclosure across the sloped faces is rounded."""
    n = len(x)
    e = RULE + _delta(rng, n)
    w = _ints(rng, n, 500, 2000)
    s = w + 2 * e + 2 * e
    return [(A_LAYER, _octagon(x, y, s, e)),
            (B_LAYER, _rect(x + 2 * e, y + 2 * e, w, w))]


def m_ovl_side(rng, x, y):
    """B overlapping A from one side by the rule plus a delta."""
    n = len(x)
    o = RULE + _delta(rng, n)
    w, h = _ints(rng, n, 1000, 3000), _ints(rng, n, 1000, 3000)
    return [(A_LAYER, _rect(x, y, w, h)),
            (B_LAYER, _rect(x + w - o, y + _ints(rng, n, 0, 300), _ints(rng, n, 1000, 3000),
                            _ints(rng, n, 500, 1500)))]


def m_ovl_corner(rng, x, y):
    """B overlapping a corner of A, both overlaps around the rule."""
    n = len(x)
    ox, oy = RULE + _delta(rng, n), RULE + _delta(rng, n)
    w, h = _ints(rng, n, 1000, 3000), _ints(rng, n, 1000, 3000)
    return [(A_LAYER, _rect(x, y, w, h)),
            (B_LAYER, _rect(x + w - ox, y + h - oy, _ints(rng, n, 1000, 2500),
                            _ints(rng, n, 1000, 2500)))]


def m_ovl45(rng, x, y):
    """A 45-degree B bar overlapping a 45-degree A bar by a rounded amount."""
    n = len(x)
    length = _ints(rng, n, 1500, 3500)
    c = _ints(rng, n, 800, 1400)
    o = np.rint(RULE * ROOT2).astype(np.int64) + _delta(rng, n)
    return [(A_LAYER, _bar45(x, y, c, length)),
            (B_LAYER, _bar45(x, y + c - o, _ints(rng, n, 600, 1200), length))]


# Per command: (motif, weight, polygons per tile).
CATALOGUE = {
    "width": [(m_wire, 30, 1), (m_lshape, 15, 1), (m_notch, 10, 1), (m_bar45, 12, 1),
              (m_bar345, 8, 1), (m_triangle, 8, 1), (m_octagon, 10, 1), (m_keyhole, 7, 1)],
    "space": [(m_pair, 30, 2), (m_corner, 15, 2), (m_notch, 10, 1), (m_pair45, 12, 2),
              (m_shield, 10, 3), (m_lfacing, 13, 2), (m_bar345, 5, 1), (m_octagon, 5, 1)],
    "ongrid": [(m_grid_rect, 40, 1), (m_grid_stairs, 40, 1), (m_grid_octagon, 20, 1)],
    "separation": [(m_sep_pair, 40, 2), (m_sep_corner, 20, 2), (m_sep_touch, 15, 2),
                   (m_sep45, 25, 2)],
    "enclosed": [(m_enc_box, 60, 2), (m_enc_out, 15, 2), (m_enc_oct, 25, 2)],
    "overlap": [(m_ovl_side, 45, 2), (m_ovl_corner, 30, 2), (m_ovl45, 25, 2)],
}
CATALOGUE["isolated"] = CATALOGUE["space"]
CATALOGUE["sep"] = CATALOGUE["separation"]
CATALOGUE["enclosing"] = CATALOGUE["enclosed"]


# --------------------------------------------------------------- writing

def _encode(layer, pts):
    """Encode rings of one vertex count as GDS BOUNDARY records, vectorised.

    Parameters
    ----------
    layer : tuple of int
        ``(layer, datatype)``.
    pts : numpy.ndarray
        ``(n, k, 2)`` integer rings, first vertex not repeated.

    Returns
    -------
    bytes
        ``n`` elements, each closed by repeating its first vertex.

    Notes
    -----
    Every element of one vertex count is the same size, so the block is
    one structured array: a fixed 20-byte head (BOUNDARY, LAYER,
    DATATYPE and the XY header with its length), the big-endian
    coordinates, and the 4-byte ENDEL. No Python loop touches a ring.
    """
    n, k = pts.shape[0], pts.shape[1] + 1
    head = (struct.pack(">HH", 4, _gdsgen.BOUNDARY)
            + struct.pack(">HHh", 6, _gdsgen.LAYER, layer[0])
            + struct.pack(">HHh", 6, _gdsgen.DATATYPE, layer[1])
            + struct.pack(">HH", 4 + 8 * k, _gdsgen.XY))
    block = np.empty(n, dtype=np.dtype([("head", "S20"), ("xy", ">i4", (k, 2)),
                                        ("tail", "S4")]))
    block["head"] = head
    block["xy"][:, :-1] = pts
    block["xy"][:, -1] = pts[:, 0]
    block["tail"] = struct.pack(">HH", 4, _gdsgen.ENDEL)
    return block.tobytes()


class Subject:
    """One command's subject: its catalogue, its grid and its counts.

    Parameters
    ----------
    command : str
        One of :data:`COMMANDS`.
    seed : int
        The PCG64 seed.
    scale : float, optional
        A fraction of the full target, for smoke runs.
    """

    def __init__(self, command, seed, scale=1.0):
        if command not in COMMANDS:
            raise ValueError(f"unknown command {command!r}")
        self.command, self.seed, self.scale = command, int(seed), float(scale)
        self.motifs = CATALOGUE[command]
        self.weights = np.array([w for _, w, _ in self.motifs], dtype=float)
        self.weights /= self.weights.sum()
        per_tile = sum(w * p for _, w, p in self.motifs) / sum(w for _, w, _ in self.motifs)
        target = TARGET_SINGLE if command in SINGLE else 2 * TARGET_PAIR
        tiles = int(round(target * self.scale / per_tile))
        self.cols = max(1, int(round(tiles ** 0.5)))
        self.rows = max(1, int(round(tiles / self.cols)))

    def row(self, rng, r):
        """Build one row of tiles.

        Parameters
        ----------
        rng : numpy.random.Generator
            The stream.
        r : int
            Row index.

        Returns
        -------
        list of tuple
            ``(layer, rings)`` groups.
        """
        n = self.cols
        kinds = rng.choice(len(self.motifs), size=n, p=self.weights)
        x = np.arange(n, dtype=np.int64) * PITCH + _ints(rng, n, 0, JITTER)
        y = np.full(n, r * PITCH, dtype=np.int64) + _ints(rng, n, 0, JITTER)
        out = []
        for k, (motif, _w, _p) in enumerate(self.motifs):   # loop-ok: args
            sel = np.nonzero(kinds == k)[0]
            if sel.size:
                out.extend(motif(rng, x[sel], y[sel]))
        return out

    def write(self, path):
        """Write the subject and its provenance file.

        Parameters
        ----------
        path : str
            Destination GDS; ``<path>.provenance.json`` goes beside it.

        Returns
        -------
        dict
            The provenance record.
        """
        rng = np.random.default_rng(self.seed)
        head = (_gdsgen.library(b"", end_library=False, user_per_db=1.0 / DBU,
                                metres_per_db=1e-6 / DBU, name=b"SCALE")
                + _gdsgen.structure(TOP, b"")[:-4])
        tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
        counts = {"polygons": {"A": 0, "B": 0}, "vertices": {"A": 0, "B": 0}}
        started = time.perf_counter()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(head)
            for r in range(self.rows):                        # loop-ok: slab
                chunks = []
                for layer, pts in self.row(rng, r):           # loop-ok: slab
                    side = "A" if layer == A_LAYER else "B"
                    counts["polygons"][side] += int(pts.shape[0])
                    counts["vertices"][side] += int(pts.shape[0] * pts.shape[1])
                    chunks.append(_encode(layer, pts))
                handle.write(b"".join(chunks))
            handle.write(tail)
        return self._provenance(path, counts, time.perf_counter() - started)

    def _provenance(self, path, counts, seconds):
        """Assemble and write the provenance record."""
        with open(__file__, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        record = {
            "command": self.command, "seed": self.seed, "scale": self.scale,
            "rule_dbu": RULE, "dbu_per_um": DBU, "top": TOP, "flat": True,
            "layers": {"A": list(A_LAYER), "B": list(B_LAYER)},
            "grid": {"cols": self.cols, "rows": self.rows, "pitch_dbu": PITCH},
            "bbox_dbu": [0, 0, self.cols * PITCH + JITTER + 6000,
                         self.rows * PITCH + JITTER + 6000],
            "motifs": [(m.__name__, w, p) for m, w, p in self.motifs],
            "polygons": counts["polygons"], "vertices": counts["vertices"],
            "rings": counts["polygons"],
            "bytes": os.path.getsize(path), "seconds": round(seconds, 2),
            "generator": os.path.basename(__file__), "generator_sha256": digest,
            "file": os.path.abspath(path),
        }
        with open(path + ".provenance.json", "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, sort_keys=True)
        return record


def main(argv=None):
    """Command line: write one subject.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; the process's when omitted.

    Returns
    -------
    int
        Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--command", required=True, choices=COMMANDS)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="fraction of the full target polygon count")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    subject = Subject(args.command, args.seed, args.scale)
    name = f"{args.command}_seed{args.seed}_scale{args.scale:g}.gds"
    record = subject.write(os.path.join(args.out, name))
    print(json.dumps({k: record[k] for k in ("file", "polygons", "vertices", "bytes",
                                             "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
