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
"""The boundary-preserving clip's subject endpoint cuts, found in sorted whole-layer passes.

A subject edge is divided wherever another subject edge's endpoint lies
strictly inside it: on a horizontal, a vertical, a 45-degree and any other
slope. The endpoints are found before the clip, one sorted key column at a
time, over the DISTINCT endpoints; the counters say how many were keyed and
how many cuts were found, so the work is counted rather than timed.
"""

import numpy as np

from davinci import _kernel

KEY = 1 << 16

#: Subject edges (x1, y1, x2, y2): E1 horizontal, E3 at 45 degrees, E5 of slope 2:3, each with
#: another edge ending strictly inside it (E2 and E7 both at (500, 0) on E1, E4 on E3, E6 on E5).
EDGES = [
    (0, 0, 1000, 0),          # E1
    (500, 0, 500, 300),       # E2: its start lies inside E1
    (0, 100, 400, 500),       # E3
    (200, 300, 200, 600),     # E4: its start lies inside E3
    (0, 1000, 300, 1200),     # E5: lattice step (3, 2), g = 100
    (150, 1100, 150, 1400),   # E6: its start is E5's 50th lattice point
    (500, 0, 500, -200),      # E7: the same point as E2's start
    (2000, 0, 2000, 900),     # E8 vertical, with E9 ending inside it
    (2000, 450, 2300, 450),   # E9
]


def _segments(rows):
    """Undirected segments as sorted endpoint pairs."""
    return sorted(tuple(sorted(((int(r[0]), int(r[1])), (int(r[2]), int(r[3]))))) for r in rows)


def _clip(rows=EDGES, half=5000):
    edges = _kernel.Edges.from_rows(KEY, np.asarray(rows, dtype=np.int64))
    box = (np.array([-half, -half, half, half]), np.array([-half, half, half, -half]), np.array([4]))
    raw = _kernel.Region.from_rings(KEY, *box, merge=False)
    merged = _kernel.Region.from_rings(KEY, *box, merge=True)
    return _kernel.port_p2_clip(edges, raw, "inside_part", merged)


def test_endpoints_inside_an_edge_divide_it_on_every_slope():
    """Each T-junction splits its edge at the endpoint; a repeated endpoint splits once."""
    got = _segments(_clip().rows())
    want = _segments([
        (0, 0, 500, 0), (500, 0, 1000, 0),
        (500, 0, 500, 300),
        (0, 100, 200, 300), (200, 300, 400, 500),
        (200, 300, 200, 600),
        (0, 1000, 150, 1100), (150, 1100, 300, 1200),
        (150, 1100, 150, 1400),
        (500, 0, 500, -200),
        (2000, 0, 2000, 450), (2000, 450, 2000, 900),
        (2000, 450, 2300, 450),
    ])
    assert got == want


def test_the_cuts_are_counted_over_distinct_endpoints():
    """18 endpoints, 17 distinct (two edges start at (500, 0)); 4 cuts: E1, E3, E5 and E8."""
    _kernel.port_p2_clip_stats(reset=True)
    _clip()
    assert _kernel.port_p2_clip_stats()[:2] == [17, 4]


def _lone_sloped_edge_work(length):
    """The lookup work of one 1:2 edge of ``length`` steps with no other endpoint near it."""
    _kernel.port_p2_clip_stats(reset=True)
    pieces = _clip([(0, 0, 2 * length, length)], half=4 * length)
    assert pieces.count() == 1
    return _kernel.port_p2_clip_stats()[2]


def test_a_long_sloped_edge_costs_its_strip_not_its_lattice():
    """A 1:2 edge has length - 1 lattice points; with no endpoint in its strip it walks the strip.

    The work (binary searches plus keys walked) is the same at 10x the length:
    bounded by the endpoints that lie there, as the strip walk was.
    """
    short, long_ = _lone_sloped_edge_work(100_000), _lone_sloped_edge_work(1_000_000)
    assert short == long_ <= 8


def test_a_crowded_strip_takes_the_lattice_lookup():
    """A 1:2 edge of two steps (one lattice point inside) whose y strip holds 40 more endpoints.

    The single lookup finds the T-junction at (2, 1); the crowding endpoints,
    off the edge's line, cut nothing. The work is exact: the 20 horizontal
    crowd edges 1 each, the sloped edge 2 searches + 1 lookup, the vertical
    edge 1 -- 24, where walking the strip (43 keys) would have been 66.
    """
    crowd = [(100 + 5 * k, 1, 102 + 5 * k, 1) for k in range(20)]
    rows = [(0, 0, 4, 2), (2, 1, 2, -40)] + crowd
    got = _segments(_clip(rows).rows())
    assert ((0, 0), (2, 1)) in got and ((2, 1), (4, 2)) in got
    _kernel.port_p2_clip_stats(reset=True)
    _clip(rows)
    assert _kernel.port_p2_clip_stats()[:3] == [44, 1, 24]
