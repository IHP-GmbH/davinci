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
"""The rectangle error filter's independent truth table, shared by its tests.

Sixteen enclosure patterns -- each side of a via short or long inside its
metal -- written flat or as a leaf placed plain and mirrored, and the
whole-edge pairs that must survive each filter mode, from a truth table
over the four sides that reads no engine answer.
``test_cmd_rect_filter.py`` and ``test_deep_rect_filter.py`` hold the
product to it through :func:`_check_pattern_truth`.
"""

import itertools


def _ring_edges(points):
    """A closed ring's edges as (x1, y1, x2, y2) rows."""
    n = len(points)
    return [(*points[k], *points[(k + 1) % n]) for k in range(n)]  # loop-ok: fixture


def _pattern_truth(path, deep):
    """Exact whole-edge geometry for sixteen enclosure patterns, without a live oracle."""
    import _gdsgen as g

    body, wanted = b"", {}
    for k, pattern in enumerate(itertools.product([False, True], repeat=4)):  # loop-ok: fixture
        x = k * 1000
        l, d, r, t = [30 if short else 100 for short in pattern]
        via = [(x, 0), (x, 190), (x + 190, 190), (x + 190, 0)]
        metal = [(x - l, -d), (x - l, 190 + t), (x + 190 + r, 190 + t), (x + 190 + r, -d)]
        body += g.boundary(1, 0, via) + g.boundary(2, 0, metal)
        wanted[k] = (pattern, list(zip(_ring_edges(via), _ring_edges(metal))))
    if deep:
        top = g.sref("LEAF", 0, 0) + g.sref("LEAF", 0, 30000, reflect=True)
        data = g.library(g.structure("TOP", top) + g.structure("LEAF", body))
    else:
        data = g.library(g.structure("TOP", body))
    path.write_bytes(data)
    return str(path), wanted


def _pattern_survivors(pattern, mode):
    """Independent six-mode truth table, based on left/bottom/right/top booleans."""
    count = sum(pattern)
    opposite = (pattern[0] and pattern[2]) or (pattern[1] and pattern[3])
    waived = {"one_side_allowed": count == 1, "two_sides_allowed": count == 2,
              "two_connected_sides_allowed": count == 2 and not opposite,
              "two_opposite_sides_allowed": count == 2 and opposite,
              "three_sides_allowed": count == 3, "four_sides_allowed": count == 4}[mode]
    # Fixture ring order is left/top/right/bottom, not the pattern's L/B/R/T.
    return [] if waived else [s for s, p in enumerate((0, 3, 2, 1)) if pattern[p]]


def _check_pattern_truth(tmp_path, deep, mode):
    """Compare every surviving pair, including mirrored hierarchical placements."""
    import davinci

    path, patterns = _pattern_truth(tmp_path / "patterns.gds", deep)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(1, 0).merged(), layout.read_layer(2, 0).merged()
    if deep:
        from davinci import flatness

        assert flatness.prefers_deep(a)
    got = a.enclosed(b, 0.05, davinci.projection, davinci.whole_edges, rect_filter=mode)
    arr = got.edge_pair_array
    actual = sorted(tuple(int(c[i]) for c in (arr.a_x1, arr.a_y1, arr.a_x2, arr.a_y2,
                                              arr.b_x1, arr.b_y1, arr.b_x2, arr.b_y2))
                    for i in range(got.size))  # loop-ok: result geometry
    expected = []
    for pattern, pairs in patterns.values():  # loop-ok: fixture
        for s in _pattern_survivors(pattern, mode):  # loop-ok: four sides
            f, b = pairs[s]
            expected.append(f + b)
            if deep:
                # A mirror reverses ring orientation; reverse each directed edge.
                expected.append((f[2], 30000 - f[3], f[0], 30000 - f[1],
                                 b[2], 30000 - b[3], b[0], 30000 - b[1]))
    assert actual == sorted(expected)
