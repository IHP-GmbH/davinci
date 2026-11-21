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
"""GDS paths read point for point against KLayout 0.30.9, round ends first.

THE DEFECT THIS PINS. The reader stroked a round-ended path (PATHTYPE 1)
as a rectangle per segment plus a disc at every vertex, so every interior
bend came out ROUNDED; KLayout 0.30.9 rounds only the two ENDS and mitres
each bend exactly as it does a square-ended path (15 rules failed on one
3-point path). A round path is now the same single ring as a square one,
with round ends -- so the square end styles share every bend and are
checked here too, over the same centre lines: flush (0), half-width (2)
and explicit extensions (4).

THE CENTRE LINES, one datatype each: the photonics repro, acute turns
either way, a near-hairpin, a sloped zigzag, an odd width, a segment
shorter than the half-width, a lone sloped segment, a collinear interior
point, a doubled-back U, a 45-degree turn, a wide waveguide bend, a
zigzag of near-hairpins, acute turns on segments too short for the
inner sides to meet, a bend by 8e-6 rad, and two segments so nearly
parallel (consecutive Fibonacci vectors, cross product 1) that a double
cannot tell their directions apart.

THE ORACLE (``data/round_paths/klayout_0_30_9.json``) is the polygon
KLayout 0.30.9 reads for each path, unmerged, as a ring started at its
least vertex, keyed ``"<layer>/<datatype>"``. A path is ONE polygon there,
and here.
"""

import hashlib
import json
import os

import davinci
import pytest

import _gdsgen as g
import _layoutgen

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "round_paths", "klayout_0_30_9.json")

#: datatype -> (centre line, width).
PATHS = {
    0: ([(0, 0), (10000, 0), (10000, 10000)], 2000),
    1: ([(0, 0), (5000, 0), (1000, 2000)], 200),
    2: ([(0, 0), (5000, 0), (1000, -2000)], 200),
    3: ([(0, 0), (5000, 0), (0, 60)], 200),
    4: ([(0, 0), (3000, 1000), (6000, 0), (6000, 4000), (2000, 4500)], 500),
    5: ([(0, 0), (1000, 0), (1000, 1000)], 201),
    6: ([(0, 0), (2000, 0), (2000, 300), (4000, 300)], 1000),
    7: ([(0, 0), (3000, 4000)], 600),
    8: ([(0, 0), (1000, 0), (3000, 0), (3000, 2000)], 400),
    9: ([(0, 0), (2000, 0), (2000, 500), (0, 500)], 600),
    10: ([(0, 0), (5000, 0), (10000, 5000)], 1000),
    11: ([(0, 0), (20000, 0), (20000, -30000), (50000, -30000)], 20000),
    12: ([(0, 0), (3000, 0), (500, 800), (3500, 1600), (200, 2400)], 300),
    13: ([(0, 0), (1000, 0), (200, 300), (1200, 600)], 800),
    14: ([(0, 0), (500000, 0), (1000000, 4)], 200),
    15: ([(-267914296, -165580141), (0, 0), (433494437, 267914296)], 1000),
}

#: layer -> the PATHTYPE record and the explicit extensions it carries.
STYLES = {
    1: {"path_type": 1},
    2: {"path_type": 0},
    3: {"path_type": 2},
    4: {"path_type": 4, "bgn": 70, "end": 130},
}


def layouts():
    """Every layout of the oracle, by name.

    Returns
    -------
    dict
        ``name -> GDS bytes``.
    """
    body = b"".join(g.path(layer, dt, pts, w, **STYLES[layer])
                    for layer in sorted(STYLES)          # loop-ok: args
                    for dt, (pts, w) in sorted(PATHS.items()))
    return {"paths": g.library(g.structure("TOP", body))}


#: Every case the oracle answers, as ``"<layer>/<datatype>"``.
CASES = [f"{layer}/{dt}" for layer in sorted(STYLES) for dt in sorted(PATHS)]


def rings_of(layer):
    """The layer's rows as sorted rings, each from its least vertex."""
    out = []
    for i in range(layer.size):                          # loop-ok: args
        pts = [[int(p[0]), int(p[1])] for p in layer.vertices_of(i)]
        k = min(range(len(pts)), key=lambda j: pts[j])
        out.append(pts[k:] + pts[:k])
    return sorted(out, key=json.dumps)


def _load():
    """The committed oracle."""
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load()


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The layout written and opened once."""
    root = tmp_path_factory.mktemp("round_paths")
    path = _layoutgen.write(os.path.join(str(root), "paths.gds"),
                            layouts()["paths"])
    return davinci.Layout(path)


def test_the_layout_is_the_one_the_oracle_was_made_from():
    blob = layouts()["paths"]
    assert hashlib.sha256(blob).hexdigest() == ORACLE["digest"]["paths"]
    assert ORACLE["klayout"] == "0.30.9"
    assert sorted(ORACLE["answers"]) == sorted(CASES)


@pytest.mark.parametrize("case", CASES)
def test_matches_klayout(opened, case):
    layer, dt = (int(v) for v in case.split("/"))
    got = rings_of(opened.read_layer(layer, dt))
    assert got == ORACLE["answers"][case]


def test_a_right_angle_bend_keeps_its_square_corner():
    """The repro: the outer corner of the bend is the mitre point
    (11000, -1000), and the end caps run 98 dbu past each end -- the
    32-gon's edge, tangent to the circle -- before they turn."""
    ring = ORACLE["answers"]["1/0"][0]
    assert [11000, -1000] in ring and [9000, 1000] in ring
    assert [9000, 10098] in ring and [11000, 10098] in ring


def test_a_round_path_is_its_square_twin_with_round_ends():
    """Every point a round path does not spend on its two ends -- 16
    each -- is a bend point, and its flush twin has the same bend points
    plus two corners per end."""
    for dt in sorted(PATHS):                             # loop-ok: args
        round_ring = ORACLE["answers"][f"1/{dt}"][0]
        flush_ring = ORACLE["answers"][f"2/{dt}"][0]
        assert len(round_ring) - 32 == len(flush_ring) - 4, dt
