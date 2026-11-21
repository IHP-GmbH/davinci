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
"""Zero-distance scenes for the distance commands, with KLayout's answer.

A distance check meets ZERO-distance edge pairs only where two edges
touch, and the five ``zero_distance`` words decide which of those it
keeps. Each scene below is one way two edges touch; every one is written
to a GDS once, read by davinci, and read by ``klayout.db`` from the same
file, whose ``space_check`` / ``width_check`` / ``separation_check`` with
the matching ``ZeroDistanceMode`` is the oracle.

The distance commands work under MERGED semantics (a raw receiver is
refused), so a scene's touching edges have to survive the merge:

- ``kiss`` -- two boxes corner to corner. Merged they are ONE polygon
  touching itself at a point, where two collinear edges meet end to end
  (the KISSING pair), both outside (``space``) and inside (``width``).
- ``notch`` -- a notch whose two sides close to a point: inside, the
  point is a DEGENERATE edge paired with itself.
- ``abut`` -- two boxes sharing a whole side. On one layer they merge
  into one box, so the ABUTTING pair (two coincident, anti-parallel
  edges) is two layers asked of ``separation``.

- ``tri_kiss`` -- a box and a triangle touching at a point with a SLOPED
  edge leaving it: a touching pair that is not collinear, the one place
  ``touching`` and ``collinear_touching`` answer differently.

and a few neighbours (a T-touch, stacked or overlapping boxes, a bow tie,
a slit, wedges and a sloped notch) that must agree as well.
"""

import os

import klayout.db as kdb

import davinci


# The package's word for each mode, and KLayout's.
MODES = {
    "never": kdb.ZeroDistanceMode.NeverIncludeZeroDistance,
    "touching": kdb.ZeroDistanceMode.IncludeZeroDistanceWhenTouching,
    "collinear_touching": kdb.ZeroDistanceMode.IncludeZeroDistanceWhenCollinearAndTouching,
    "overlapping": kdb.ZeroDistanceMode.IncludeZeroDistanceWhenOverlapping,
    "always": kdb.ZeroDistanceMode.AlwaysIncludeZeroDistance,
}

# The rule every scene is asked at, in dbu (dbu 0.001).
RULE = 500


def _poly(*xy):
    return kdb.Polygon([kdb.Point(xy[i], xy[i + 1])
                        for i in range(0, len(xy), 2)])  # loop-ok: fixture


def _box(x1, y1, x2, y2):
    return kdb.Polygon(kdb.Box(x1, y1, x2, y2))


# One-layer scenes: the polygons on 1/0.
ONE_LAYER = {
    "kiss": [_box(0, 0, 1000, 1000), _box(1000, 1000, 2000, 2000)],
    "notch": [_poly(0, 0, 0, 1000, 1000, 1000, 1000, 500, 1500, 1000,
                    2000, 1000, 2000, 0)],
    "abut": [_box(0, 0, 1000, 1000), _box(1000, 0, 2000, 1000)],
    "abut_part": [_box(0, 0, 1000, 1000), _box(1000, 500, 2000, 1500)],
    "tee": [_box(0, 0, 1000, 1000), _box(1000, 500, 2000, 1500),
            _box(0, 1500, 1000, 2500)],
    "stack": [_box(0, 0, 1000, 1000), _box(0, 1000, 1000, 2000)],
    "overlap": [_box(0, 0, 1000, 1000), _box(600, 200, 1600, 800)],
    "bowtie": [_poly(0, 0, 0, 1000, 1000, 1000, 1000, 2000, 2000, 2000,
                     2000, 1000, 1000, 1000, 1000, 0)],
    "slit": [_poly(0, 0, 0, 2000, 2000, 2000, 2000, 0, 1000, 0, 1000, 1000,
                   1000, 1000, 1000, 0)],
    # a box and a triangle touching at a point, a sloped edge leaving it:
    # the pairs there are touching but NOT collinear
    "tri_kiss": [_box(0, 0, 1000, 1000), _poly(1000, 1000, 1000, 2000, 1800, 2000)],
    "tri_kiss2": [_box(0, 0, 1000, 1000),
                  _poly(1000, 1000, 1300, 2000, 2000, 2000, 2000, 1000)],
    "wedge": [_poly(0, 0, 1000, 1000, 0, 2000), _poly(2000, 0, 1000, 1000, 2000, 2000)],
    "notch45": [_poly(0, 0, 0, 1000, 1000, 1000, 1200, 400, 1400, 1000,
                      2000, 1000, 2000, 0)],
}

# Two-layer scenes: (the polygons on 1/0, the polygons on 2/0).
TWO_LAYER = {
    "abut": ([_box(0, 0, 1000, 1000)], [_box(1000, 0, 2000, 1000)]),
    "abut_part": ([_box(0, 0, 1000, 1000)], [_box(1000, 500, 2000, 1500)]),
    "kiss": ([_box(0, 0, 1000, 1000)], [_box(1000, 1000, 2000, 2000)]),
    "tee": ([_box(0, 0, 1000, 1000)],
            [_box(1000, 500, 2000, 1500), _box(0, 1000, 500, 2000)]),
    "overlap": ([_box(0, 0, 1000, 1000)], [_box(600, 200, 1600, 800)]),
    "inside": ([_box(0, 0, 1000, 1000)], [_box(200, 200, 800, 800)]),
    "inner_abut": ([_box(0, 0, 1000, 1000)], [_box(0, 200, 500, 800)]),
    "tri": ([_box(0, 0, 1000, 1000)], [_poly(1000, 1000, 1000, 2000, 1800, 2000)]),
    "tri2": ([_box(0, 0, 1000, 1000)],
             [_poly(1000, 1000, 1300, 2000, 2000, 2000, 2000, 1000)]),
    "tee45": ([_box(0, 0, 1000, 1000)], [_poly(1000, 500, 1600, 1100, 1600, -100)]),
}


def _write(path, first, second):
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for layer, polygons in ((layout.layer(1, 0), first),     # loop-ok: fixture
                            (layout.layer(2, 0), second)):
        for polygon in polygons:                             # loop-ok: fixture
            top.shapes(layer).insert(polygon)
    layout.write(path)


class Scene:
    """One scene's file, read by both engines."""

    def __init__(self, path):
        self.path = path
        self._klayout = kdb.Layout()
        self._klayout.read(path)
        top = self._klayout.top_cell()
        self._regions = [kdb.Region(top.begin_shapes_rec(self._klayout.layer(n, 0)))
                         for n in (1, 2)]                     # loop-ok: fixture

    def _layers(self):
        layout = davinci.Layout(self.path)
        return layout.read_layer(1, 0), layout.read_layer(2, 0)

    def ask(self, command, word):
        """davinci's answer: ``command`` at the rule under ``word``.

        Parameters
        ----------
        command : {"space", "width", "separation"}
            The distance command.
        word : str
            One of :data:`MODES`.

        Returns
        -------
        list of tuple
            :func:`rows` of the result.
        """
        first, second = self._layers()
        rule = RULE / 1000
        if command == "separation":
            return rows(first.separation(second, rule, zero_distance=word))
        return rows(getattr(first, command)(rule, zero_distance=word))

    def reference(self, command, word):
        """KLayout's answer to the same question, as :func:`rows`."""
        first, second = self._regions
        mode = MODES[word]
        if command == "separation":
            got = first.separation_check(second, RULE, zero_distance_mode=mode)
        else:
            got = getattr(first, command + "_check")(RULE, zero_distance_mode=mode)
        return sorted(tuple(sorted((_kl_edge(pair.first), _kl_edge(pair.second))))
                      for pair in got.each())                 # loop-ok: fixture


def _kl_edge(edge):
    return (edge.p1.x, edge.p1.y, edge.p2.x, edge.p2.y)


def rows(layer):
    """An edge-pair layer as sorted pairs of edges, each pair's edges sorted.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An edge-pair layer.

    Returns
    -------
    list of tuple
        ``((x1, y1, x2, y2), (x1, y1, x2, y2))`` per pair.
    """
    array = layer.edge_pair_array
    out = []
    for i in range(layer.size):                               # loop-ok: rows
        first = (int(array.a_x1[i]), int(array.a_y1[i]),
                 int(array.a_x2[i]), int(array.a_y2[i]))
        second = (int(array.b_x1[i]), int(array.b_y1[i]),
                  int(array.b_x2[i]), int(array.b_y2[i]))
        out.append(tuple(sorted((first, second))))
    return sorted(out)


def scenes(root):
    """Write every scene under ``root`` and open it.

    Parameters
    ----------
    root : pathlib.Path
        A directory of the run's own.

    Returns
    -------
    dict
        ``{"one": {name: Scene}, "two": {name: Scene}}``.
    """
    out = {"one": {}, "two": {}}
    for name, polygons in ONE_LAYER.items():                  # loop-ok: fixture
        path = os.path.join(str(root), f"one_{name}.gds")
        _write(path, polygons, ())
        out["one"][name] = Scene(path)
    for name, (first, second) in TWO_LAYER.items():           # loop-ok: fixture
        path = os.path.join(str(root), f"two_{name}.gds")
        _write(path, first, second)
        out["two"][name] = Scene(path)
    return out
