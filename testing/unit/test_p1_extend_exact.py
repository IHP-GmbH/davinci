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
"""``extended``'s corners: each offset rounded once, exactly, whichever way the kernel takes it.

The extrusion rounds every corner's combined offset ``numerator / sqrt(dx^2 + dy^2)`` half away from zero,
exactly. An edge whose length is an integer (every axis-parallel edge, a 3-4-5 slope) takes that rounding as one
integer division; any other edge searches the exact value (W324: both counted). Pinned against an integer-only
oracle of the same rounding: axis-parallel, Pythagorean and random sloped edges, every corner of every
quadrilateral, and the count of edges on each path.
"""

import math

import numpy as np
import pytest

from davinci import _kernel


def _rounded_offset(numerator, length2):
    """numerator / sqrt(length2), rounded half away from zero, in integers only."""
    a = abs(numerator)
    lo = math.isqrt(a * a // length2)
    if 4 * a * a >= (2 * lo + 1) ** 2 * length2:
        lo += 1
    return -lo if numerator < 0 else lo


def _corners(x1, y1, x2, y2, before, after, outside, inside):
    """The four corners of one edge's quadrilateral, as the kernel defines them."""
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    along = (-before, after, after, -before)
    normal = (outside, outside, -inside, -inside)
    out = []
    for j in range(4):  # loop-ok: four corners
        bx, by = (x2, y2) if j in (1, 2) else (x1, y1)
        out.append((bx + _rounded_offset(along[j] * dx - normal[j] * dy, length2),
                    by + _rounded_offset(along[j] * dy + normal[j] * dx, length2)))
    return sorted(out)


def _edges(seed):
    """Axis-parallel, Pythagorean (3-4-5, 5-12-13 multiples) and random sloped edges."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(60):  # loop-ok: fixture
        x, y, d = (int(v) for v in rng.integers(-5000, 5000, 3))
        d = d or 7
        rows += [(x, y, x + d, y), (x, y, x, y + d)]
        k = int(rng.integers(1, 40))
        rows += [(x, y, x + 3 * k, y + 4 * k), (x, y, x - 12 * k, y + 5 * k)]
        dx, dy = (int(v) for v in rng.integers(-3000, 3000, 2))
        if dx or dy:
            rows.append((x, y, x + dx, y + dy))
    return rows


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("values", [(0, 0, 0, 20), (5, 9, 13, 20), (31, 2, 0, 7)])
def test_every_corner_is_the_exact_rounding(seed, values):
    rows = _edges(seed)
    cols = [np.arange(len(rows), dtype=np.int64)] + [np.array([r[k] for r in rows], dtype=np.int64)
                                                     for k in range(4)]  # loop-ok: four columns
    _kernel.port_p1_extend_counts(reset=True)
    x, y, sizes = _kernel.port_p1_edges(cols, 2, list(values))
    counts = _kernel.port_p1_extend_counts(reset=True)
    exact = sum(math.isqrt((r[2] - r[0]) ** 2 + (r[3] - r[1]) ** 2) ** 2 == (r[2] - r[0]) ** 2 + (r[3] - r[1]) ** 2
                for r in rows)
    assert counts == {"exact": exact, "searched": len(rows) - exact}
    assert 0 < counts["searched"] < len(rows)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    got = [sorted(zip(x[starts[i]:starts[i + 1]].tolist(), y[starts[i]:starts[i + 1]].tolist()))
           for i in range(len(sizes))]  # loop-ok: rings
    want = [_corners(*r, *values) for r in rows]  # loop-ok: oracle
    assert len(got) == len(rows)  # one quadrilateral an edge, none collapsed
    assert sorted(tuple(c) for c in got) == sorted(tuple(c) for c in want)


def test_generated_layers_hold_their_engine_columns(tmp_path, monkeypatch):
    """A generated answer's columns are engine storage already: the new layer holds them as they are (1.2.0's
    layers held the arrays they were given) -- no copy at birth (W324) -- and answers what it did."""
    import _gdsgen as g

    import davinci
    from davinci import _port_p1_cmds as P1

    boxes = [[(0, 0), (0, 1000), (2000, 1000), (2000, 0)], [(3000, 0), (3000, 400), (3300, 400), (3300, 0)]]
    path = tmp_path / "held.gds"
    path.write_bytes(g.library(g.structure("TOP", b"".join(g.boundary(1, 0, b) for b in boxes))))
    layer = davinci.Layout(str(path)).read_layer(1)
    edges = layer.to_edges()
    before = dict(P1.STORED)
    grown = edges.extended_in(0.1)
    narrow = layer.width(0.5)
    sides = narrow.first_edges()
    assert P1.STORED["copied"] == before["copied"]
    assert P1.STORED["held"] > before["held"]
    assert grown.size == edges.size == 8
    assert sides.size == narrow.size > 0
