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
"""The replay machinery of the tiled density scan's committed oracle.

ONE CORPUS, SIXTEEN VARIANTS. A 20x20 um chip boundary and a fill
pattern in three bands -- 25 %, 56.25 % and nothing -- so every density
the scan can report is a ROUND FRACTION of its window and every bound is
a TIE to land on rather than a number to approximate.

THE ANSWER IS A POLYGON MULTISET, one box per PASSING WINDOW. Windows
overlap whenever the step is smaller than the size, so the multiset and
not the set is the answer, and each ring is compared rotated to start at
its own smallest vertex with the WINDING kept.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring list through the suite's own encoders, and both
containers are replayed.
"""

import json
import os

import _cmdedges as _edges

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9.json"


def load():
    """The committed `with_density` fixture.

    Returns
    -------
    dict
        The projection of the manifest, with its 16 answers.
    """
    with open(os.path.join(DATA, "density", FILENAME),
              encoding="utf-8") as fh:
        return json.load(fh)


def opened(fixture, root, container="gds"):
    """The case, written in one container and opened.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    return _edges.opened(fixture, root, container)


def receivers(fixture, layout):
    """The material and the chip boundary, MERGED, by their deck names.

    Returns
    -------
    dict
        ``{"a": the material, "b": the chip boundary}``.

    Notes
    -----
    THE INPUT IS MERGED, OUT LOUD. The reference merges a region before
    measuring its area; davinci's caller merges (user ruling
    2026-09-03), and the fenced deck sites already say
    ``merged_layer.with_density(...)``. An unmerged receiver counts
    overlapping rows twice and answers a density above 1.
    """
    return {"a": layout.read_layer(*fixture["a_layer"]).merged(),
            "b": layout.read_layer(*fixture["b_layer"]).merged()}


def answers(fixture):
    """Every stored answer, in variant order.

    Returns
    -------
    list of dict
        One record per variant.
    """
    return list(fixture["answers"])


def call(record, layers):
    """Run one stored variant.

    Returns
    -------
    Layer
        The passing windows.
    """
    return eval(record["davinci"], {"__builtins__": {}},
                {"a": layers["a"], "b": layers["b"]})


def rings_of(layer):
    """One answer as the sorted, rotation-normalised ring list.

    Returns
    -------
    list
        Sorted rings, each a list of ``[x, y]`` in dbu starting at its
        own smallest vertex.
    """
    out = []
    for i in range(layer.size):                        # loop-ok: args
        pts = [[int(p[0]), int(p[1])] for p in layer.vertices_of(i)]
        k = min(range(len(pts)), key=lambda j: pts[j])
        out.append(pts[k:] + pts[:k])
    return sorted(out, key=json.dumps)
