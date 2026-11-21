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
"""The merged view of ``a ^ b`` is KLayout's merged xor: an island stays material, a shared edge leaves no slit.

1. AN ISLAND TOUCHING ITS SURROUNDINGS AT ITS FOUR CORNERS.
BOX = (100,100;400,600); FRAME = the box (0,0;500,700) with a slot cut in
from its left side, y 300..400, to x 450 -- one ring, a C shape. Then
``BOX ^ FRAME`` is the C-shaped ``FRAME - BOX`` plus the ISLAND ``BOX & slot``
= (100,300;400,400), which touches the C at its four corners only. KLayout
0.30.9 merges the two into one polygon: the C's outline, open only at the
slot's mouth left of the island, and three holes -- BOX below the island, BOX
above it, and the slot's end right of it.

A boolean's merged view joins pieces that touch at a point (the stitch), and
the stitch splits a path that touches itself into an outer and holes. It took
the loop of edges between the path's repeated vertices for a hole and
reversed it when it ran counter-clockwise -- but here that loop is the island
itself, material. So the island was cut out of the C: the view was FRAME's
outline with all of BOX as one "hole" crossing the slot, ``(a ^ b).area()``
fell short by twice the island (155,000 dbu^2 instead of 215,000), and width
and space read the false hole's edges. On random scenes (~900 merged bars and their
grown copy minus boxes, one cell placed in each of the eight orientations)
the area of ``a ^ b`` was 0.2 % short, and 2-3 width and 16-38 space pairs of
~1,500 differed from KLayout's, in every orientation, on both routes.

2. TWO HALVES SHARING AN EDGE. BAR = (100,0;110,480); ELL = the box
(0,0;100,490) with a foot (100,0;110,10) under BAR. ``BAR - ELL`` and
``ELL - BAR`` share the edge x = 100, y 10..480, and KLayout merges them into
one 8-vertex polygon. The view is one xor of the operands, which kept that
shared edge as two edges running opposite ways on one line -- a zero-width
slit, read by width and space as a facing pair. Such a stretch traced twice
is now mended in the xor's own answer, as the merge mends its unions.

The oracles are KLayout 0.30.9's answers, stored: ``(BOX ^ FRAME).merged()``
(hull and holes) and ``(BAR ^ ELL).merged()``, and per orientation the area
and the pairs of ``width_check`` and ``space_check`` on ``A ^ B`` of the
layouts below (cell C holding the first shape on 1/0 and the second on 2/0,
placed once in TOP), read flat and merged. The last test holds a property
any merged polygon has -- no two of its edges run opposite ways along one
line -- on random lattice scenes. Nothing below is derived from this
engine's own output.
"""

import numpy as np
import pytest

import _gdsgen as g

import davinci
from davinci import _cpphier, _kernel
from davinci.settings import settings

# THE ROUTE IS THE HOST: the boolean, its merged view and the checks read here are the C++ route's.
pytestmark = pytest.mark.host

KEY = 1 << 16

BOX = [(100, 100), (400, 100), (400, 600), (100, 600)]
FRAME = [(0, 0), (500, 0), (500, 700), (0, 700), (0, 400), (450, 400), (450, 300), (0, 300)]
# FRAME - BOX, one ring (a C), and BOX & FRAME's slot: the two pieces of BOX ^ FRAME,
# counter-clockwise (material on the left of every edge)
C_SHAPE = [(0, 0), (500, 0), (500, 700), (0, 700), (0, 400), (100, 400), (100, 600), (400, 600),
           (400, 400), (450, 400), (450, 300), (400, 300), (400, 100), (100, 100), (100, 300), (0, 300)]
ISLAND = [(100, 300), (400, 300), (400, 400), (100, 400)]

# KLayout 0.30.9: (BOX ^ FRAME).merged() -- one polygon, its hull (clockwise) and holes
MERGED_HULL = [(0, 0), (0, 300), (100, 300), (100, 400), (0, 400), (0, 700), (500, 700), (500, 0)]
MERGED_HOLES = [[(100, 100), (400, 100), (400, 300), (100, 300)],
                [(400, 300), (450, 300), (450, 400), (400, 400)],
                [(100, 400), (400, 400), (400, 600), (100, 600)]]
MERGED_AREA = 215000

ORIENTATIONS = [(0, False), (90, False), (180, False), (270, False),
                (0, True), (90, True), (180, True), (270, True)]
ORIGIN = (100000, 50000)

# KLayout 0.30.9 on the placed layout, A ^ B read flat and merged: its area, and the
# pairs of width_check(120) and space_check(120), euclidean; each pair as its two
# edges (x1, y1, x2, y2), the two in sorted order
KLAYOUT = {
    (0, False): {
        "width": [((100000, 50034, 100000, 50300), (100100, 50300, 100100, 50100)), ((100000, 50300, 100100, 50300), (100220, 50300, 100100, 50300)), ((100000, 50400, 100000, 50666), (100100, 50600, 100100, 50400)), ((100034, 50700, 100466, 50700), (100400, 50600, 100100, 50600)), ((100100, 50100, 100400, 50100), (100466, 50000, 100034, 50000)), ((100100, 50300, 100100, 50180), (100100, 50300, 100100, 50400)), ((100100, 50300, 100100, 50400), (100100, 50520, 100100, 50400)), ((100100, 50400, 100000, 50400), (100100, 50400, 100220, 50400)), ((100100, 50400, 100400, 50400), (100400, 50300, 100100, 50300)), ((100280, 50400, 100400, 50400), (100450, 50400, 100400, 50400)), ((100400, 50100, 100400, 50300), (100500, 50366, 100500, 50034)), ((100400, 50180, 100400, 50300), (100400, 50400, 100400, 50300)), ((100400, 50300, 100280, 50300), (100400, 50300, 100450, 50300)), ((100400, 50400, 100400, 50300), (100400, 50400, 100400, 50520)), ((100400, 50400, 100400, 50600), (100500, 50666, 100500, 50334)), ((100450, 50300, 100450, 50400), (100500, 50509, 100500, 50191))],
        "space": [((100000, 50300, 100100, 50300), (100100, 50400, 100000, 50400)), ((100000, 50300, 100100, 50300), (100220, 50300, 100100, 50300)), ((100100, 50300, 100100, 50180), (100100, 50300, 100100, 50400)), ((100100, 50300, 100100, 50400), (100100, 50520, 100100, 50400)), ((100100, 50400, 100000, 50400), (100100, 50400, 100220, 50400)), ((100280, 50400, 100400, 50400), (100450, 50400, 100400, 50400)), ((100400, 50180, 100400, 50300), (100400, 50400, 100400, 50300)), ((100400, 50300, 100280, 50300), (100400, 50300, 100450, 50300)), ((100400, 50300, 100450, 50300), (100450, 50400, 100400, 50400)), ((100400, 50400, 100400, 50300), (100400, 50400, 100400, 50520)), ((100400, 50400, 100400, 50300), (100450, 50300, 100450, 50400))],
    },
    (90, False): {
        "width": [((99300, 50034, 99300, 50466), (99400, 50400, 99400, 50100)), ((99334, 50500, 99666, 50500), (99600, 50400, 99400, 50400)), ((99400, 50100, 99600, 50100), (99600, 50000, 99334, 50000)), ((99480, 50100, 99600, 50100), (99700, 50100, 99600, 50100)), ((99491, 50500, 99809, 50500), (99700, 50450, 99600, 50450)), ((99600, 50100, 99600, 50000), (99600, 50100, 99600, 50220)), ((99600, 50100, 99600, 50400), (99700, 50400, 99700, 50100)), ((99600, 50280, 99600, 50400), (99600, 50450, 99600, 50400)), ((99600, 50400, 99480, 50400), (99600, 50400, 99700, 50400)), ((99600, 50400, 99700, 50400), (99820, 50400, 99700, 50400)), ((99634, 50500, 99966, 50500), (99900, 50400, 99700, 50400)), ((99700, 50000, 99700, 50100), (99700, 50220, 99700, 50100)), ((99700, 50100, 99600, 50100), (99700, 50100, 99820, 50100)), ((99700, 50100, 99900, 50100), (99966, 50000, 99700, 50000)), ((99700, 50400, 99700, 50280), (99700, 50400, 99700, 50450)), ((99900, 50100, 99900, 50400), (100000, 50466, 100000, 50034))],
        "space": [((99480, 50100, 99600, 50100), (99700, 50100, 99600, 50100)), ((99600, 50100, 99600, 50000), (99600, 50100, 99600, 50220)), ((99600, 50100, 99600, 50000), (99700, 50000, 99700, 50100)), ((99600, 50280, 99600, 50400), (99600, 50450, 99600, 50400)), ((99600, 50400, 99480, 50400), (99600, 50400, 99700, 50400)), ((99600, 50400, 99700, 50400), (99700, 50450, 99600, 50450)), ((99600, 50400, 99700, 50400), (99820, 50400, 99700, 50400)), ((99600, 50450, 99600, 50400), (99700, 50400, 99700, 50450)), ((99700, 50000, 99700, 50100), (99700, 50220, 99700, 50100)), ((99700, 50100, 99600, 50100), (99700, 50100, 99820, 50100)), ((99700, 50400, 99700, 50280), (99700, 50400, 99700, 50450))],
    },
    (180, False): {
        "width": [((99500, 49334, 99500, 49666), (99600, 49600, 99600, 49400)), ((99500, 49491, 99500, 49809), (99550, 49700, 99550, 49600)), ((99500, 49634, 99500, 49966), (99600, 49900, 99600, 49700)), ((99534, 50000, 99966, 50000), (99900, 49900, 99600, 49900)), ((99550, 49600, 99600, 49600), (99720, 49600, 99600, 49600)), ((99600, 49400, 99900, 49400), (99966, 49300, 99534, 49300)), ((99600, 49600, 99600, 49480), (99600, 49600, 99600, 49700)), ((99600, 49600, 99600, 49700), (99600, 49820, 99600, 49700)), ((99600, 49700, 99550, 49700), (99600, 49700, 99720, 49700)), ((99600, 49700, 99900, 49700), (99900, 49600, 99600, 49600)), ((99780, 49700, 99900, 49700), (100000, 49700, 99900, 49700)), ((99900, 49400, 99900, 49600), (100000, 49600, 100000, 49334)), ((99900, 49480, 99900, 49600), (99900, 49700, 99900, 49600)), ((99900, 49600, 99780, 49600), (99900, 49600, 100000, 49600)), ((99900, 49700, 99900, 49600), (99900, 49700, 99900, 49820)), ((99900, 49700, 99900, 49900), (100000, 49966, 100000, 49700))],
        "space": [((99550, 49600, 99600, 49600), (99600, 49700, 99550, 49700)), ((99550, 49600, 99600, 49600), (99720, 49600, 99600, 49600)), ((99550, 49700, 99550, 49600), (99600, 49600, 99600, 49700)), ((99600, 49600, 99600, 49480), (99600, 49600, 99600, 49700)), ((99600, 49600, 99600, 49700), (99600, 49820, 99600, 49700)), ((99600, 49700, 99550, 49700), (99600, 49700, 99720, 49700)), ((99780, 49700, 99900, 49700), (100000, 49700, 99900, 49700)), ((99900, 49480, 99900, 49600), (99900, 49700, 99900, 49600)), ((99900, 49600, 99780, 49600), (99900, 49600, 100000, 49600)), ((99900, 49600, 100000, 49600), (100000, 49700, 99900, 49700)), ((99900, 49700, 99900, 49600), (99900, 49700, 99900, 49820))],
    },
    (270, False): {
        "width": [((100000, 49534, 100000, 49966), (100100, 49900, 100100, 49600)), ((100034, 50000, 100300, 50000), (100300, 49900, 100100, 49900)), ((100100, 49600, 100300, 49600), (100366, 49500, 100034, 49500)), ((100180, 49600, 100300, 49600), (100400, 49600, 100300, 49600)), ((100300, 49550, 100400, 49550), (100509, 49500, 100191, 49500)), ((100300, 49600, 100300, 49550), (100300, 49600, 100300, 49720)), ((100300, 49600, 100300, 49900), (100400, 49900, 100400, 49600)), ((100300, 49780, 100300, 49900), (100300, 50000, 100300, 49900)), ((100300, 49900, 100180, 49900), (100300, 49900, 100400, 49900)), ((100300, 49900, 100400, 49900), (100520, 49900, 100400, 49900)), ((100400, 49550, 100400, 49600), (100400, 49720, 100400, 49600)), ((100400, 49600, 100300, 49600), (100400, 49600, 100520, 49600)), ((100400, 49600, 100600, 49600), (100666, 49500, 100334, 49500)), ((100400, 49900, 100400, 49780), (100400, 49900, 100400, 50000)), ((100400, 50000, 100666, 50000), (100600, 49900, 100400, 49900)), ((100600, 49600, 100600, 49900), (100700, 49966, 100700, 49534))],
        "space": [((100180, 49600, 100300, 49600), (100400, 49600, 100300, 49600)), ((100300, 49550, 100400, 49550), (100400, 49600, 100300, 49600)), ((100300, 49600, 100300, 49550), (100300, 49600, 100300, 49720)), ((100300, 49600, 100300, 49550), (100400, 49550, 100400, 49600)), ((100300, 49780, 100300, 49900), (100300, 50000, 100300, 49900)), ((100300, 49900, 100180, 49900), (100300, 49900, 100400, 49900)), ((100300, 49900, 100400, 49900), (100520, 49900, 100400, 49900)), ((100300, 50000, 100300, 49900), (100400, 49900, 100400, 50000)), ((100400, 49550, 100400, 49600), (100400, 49720, 100400, 49600)), ((100400, 49600, 100300, 49600), (100400, 49600, 100520, 49600)), ((100400, 49900, 100400, 49780), (100400, 49900, 100400, 50000))],
    },
    (0, True): {
        "width": [((100000, 49334, 100000, 49600), (100100, 49600, 100100, 49400)), ((100000, 49600, 100100, 49600), (100220, 49600, 100100, 49600)), ((100000, 49700, 100000, 49966), (100100, 49900, 100100, 49700)), ((100034, 50000, 100466, 50000), (100400, 49900, 100100, 49900)), ((100100, 49400, 100400, 49400), (100466, 49300, 100034, 49300)), ((100100, 49600, 100100, 49480), (100100, 49600, 100100, 49700)), ((100100, 49600, 100100, 49700), (100100, 49820, 100100, 49700)), ((100100, 49700, 100000, 49700), (100100, 49700, 100220, 49700)), ((100100, 49700, 100400, 49700), (100400, 49600, 100100, 49600)), ((100280, 49700, 100400, 49700), (100450, 49700, 100400, 49700)), ((100400, 49400, 100400, 49600), (100500, 49666, 100500, 49334)), ((100400, 49480, 100400, 49600), (100400, 49700, 100400, 49600)), ((100400, 49600, 100280, 49600), (100400, 49600, 100450, 49600)), ((100400, 49700, 100400, 49600), (100400, 49700, 100400, 49820)), ((100400, 49700, 100400, 49900), (100500, 49966, 100500, 49634)), ((100450, 49600, 100450, 49700), (100500, 49809, 100500, 49491))],
        "space": [((100000, 49600, 100100, 49600), (100100, 49700, 100000, 49700)), ((100000, 49600, 100100, 49600), (100220, 49600, 100100, 49600)), ((100100, 49600, 100100, 49480), (100100, 49600, 100100, 49700)), ((100100, 49600, 100100, 49700), (100100, 49820, 100100, 49700)), ((100100, 49700, 100000, 49700), (100100, 49700, 100220, 49700)), ((100280, 49700, 100400, 49700), (100450, 49700, 100400, 49700)), ((100400, 49480, 100400, 49600), (100400, 49700, 100400, 49600)), ((100400, 49600, 100280, 49600), (100400, 49600, 100450, 49600)), ((100400, 49600, 100450, 49600), (100450, 49700, 100400, 49700)), ((100400, 49700, 100400, 49600), (100400, 49700, 100400, 49820)), ((100400, 49700, 100400, 49600), (100450, 49600, 100450, 49700))],
    },
    (90, True): {
        "width": [((100000, 50034, 100000, 50466), (100100, 50400, 100100, 50100)), ((100034, 50500, 100366, 50500), (100300, 50400, 100100, 50400)), ((100100, 50100, 100300, 50100), (100300, 50000, 100034, 50000)), ((100180, 50100, 100300, 50100), (100400, 50100, 100300, 50100)), ((100191, 50500, 100509, 50500), (100400, 50450, 100300, 50450)), ((100300, 50100, 100300, 50000), (100300, 50100, 100300, 50220)), ((100300, 50100, 100300, 50400), (100400, 50400, 100400, 50100)), ((100300, 50280, 100300, 50400), (100300, 50450, 100300, 50400)), ((100300, 50400, 100180, 50400), (100300, 50400, 100400, 50400)), ((100300, 50400, 100400, 50400), (100520, 50400, 100400, 50400)), ((100334, 50500, 100666, 50500), (100600, 50400, 100400, 50400)), ((100400, 50000, 100400, 50100), (100400, 50220, 100400, 50100)), ((100400, 50100, 100300, 50100), (100400, 50100, 100520, 50100)), ((100400, 50100, 100600, 50100), (100666, 50000, 100400, 50000)), ((100400, 50400, 100400, 50280), (100400, 50400, 100400, 50450)), ((100600, 50100, 100600, 50400), (100700, 50466, 100700, 50034))],
        "space": [((100180, 50100, 100300, 50100), (100400, 50100, 100300, 50100)), ((100300, 50100, 100300, 50000), (100300, 50100, 100300, 50220)), ((100300, 50100, 100300, 50000), (100400, 50000, 100400, 50100)), ((100300, 50280, 100300, 50400), (100300, 50450, 100300, 50400)), ((100300, 50400, 100180, 50400), (100300, 50400, 100400, 50400)), ((100300, 50400, 100400, 50400), (100400, 50450, 100300, 50450)), ((100300, 50400, 100400, 50400), (100520, 50400, 100400, 50400)), ((100300, 50450, 100300, 50400), (100400, 50400, 100400, 50450)), ((100400, 50000, 100400, 50100), (100400, 50220, 100400, 50100)), ((100400, 50100, 100300, 50100), (100400, 50100, 100520, 50100)), ((100400, 50400, 100400, 50280), (100400, 50400, 100400, 50450))],
    },
    (180, True): {
        "width": [((99500, 50034, 99500, 50366), (99600, 50300, 99600, 50100)), ((99500, 50191, 99500, 50509), (99550, 50400, 99550, 50300)), ((99500, 50334, 99500, 50666), (99600, 50600, 99600, 50400)), ((99534, 50700, 99966, 50700), (99900, 50600, 99600, 50600)), ((99550, 50300, 99600, 50300), (99720, 50300, 99600, 50300)), ((99600, 50100, 99900, 50100), (99966, 50000, 99534, 50000)), ((99600, 50300, 99600, 50180), (99600, 50300, 99600, 50400)), ((99600, 50300, 99600, 50400), (99600, 50520, 99600, 50400)), ((99600, 50400, 99550, 50400), (99600, 50400, 99720, 50400)), ((99600, 50400, 99900, 50400), (99900, 50300, 99600, 50300)), ((99780, 50400, 99900, 50400), (100000, 50400, 99900, 50400)), ((99900, 50100, 99900, 50300), (100000, 50300, 100000, 50034)), ((99900, 50180, 99900, 50300), (99900, 50400, 99900, 50300)), ((99900, 50300, 99780, 50300), (99900, 50300, 100000, 50300)), ((99900, 50400, 99900, 50300), (99900, 50400, 99900, 50520)), ((99900, 50400, 99900, 50600), (100000, 50666, 100000, 50400))],
        "space": [((99550, 50300, 99600, 50300), (99600, 50400, 99550, 50400)), ((99550, 50300, 99600, 50300), (99720, 50300, 99600, 50300)), ((99550, 50400, 99550, 50300), (99600, 50300, 99600, 50400)), ((99600, 50300, 99600, 50180), (99600, 50300, 99600, 50400)), ((99600, 50300, 99600, 50400), (99600, 50520, 99600, 50400)), ((99600, 50400, 99550, 50400), (99600, 50400, 99720, 50400)), ((99780, 50400, 99900, 50400), (100000, 50400, 99900, 50400)), ((99900, 50180, 99900, 50300), (99900, 50400, 99900, 50300)), ((99900, 50300, 99780, 50300), (99900, 50300, 100000, 50300)), ((99900, 50300, 100000, 50300), (100000, 50400, 99900, 50400)), ((99900, 50400, 99900, 50300), (99900, 50400, 99900, 50520))],
    },
    (270, True): {
        "width": [((99300, 49534, 99300, 49966), (99400, 49900, 99400, 49600)), ((99334, 50000, 99600, 50000), (99600, 49900, 99400, 49900)), ((99400, 49600, 99600, 49600), (99666, 49500, 99334, 49500)), ((99480, 49600, 99600, 49600), (99700, 49600, 99600, 49600)), ((99600, 49550, 99700, 49550), (99809, 49500, 99491, 49500)), ((99600, 49600, 99600, 49550), (99600, 49600, 99600, 49720)), ((99600, 49600, 99600, 49900), (99700, 49900, 99700, 49600)), ((99600, 49780, 99600, 49900), (99600, 50000, 99600, 49900)), ((99600, 49900, 99480, 49900), (99600, 49900, 99700, 49900)), ((99600, 49900, 99700, 49900), (99820, 49900, 99700, 49900)), ((99700, 49550, 99700, 49600), (99700, 49720, 99700, 49600)), ((99700, 49600, 99600, 49600), (99700, 49600, 99820, 49600)), ((99700, 49600, 99900, 49600), (99966, 49500, 99634, 49500)), ((99700, 49900, 99700, 49780), (99700, 49900, 99700, 50000)), ((99700, 50000, 99966, 50000), (99900, 49900, 99700, 49900)), ((99900, 49600, 99900, 49900), (100000, 49966, 100000, 49534))],
        "space": [((99480, 49600, 99600, 49600), (99700, 49600, 99600, 49600)), ((99600, 49550, 99700, 49550), (99700, 49600, 99600, 49600)), ((99600, 49600, 99600, 49550), (99600, 49600, 99600, 49720)), ((99600, 49600, 99600, 49550), (99700, 49550, 99700, 49600)), ((99600, 49780, 99600, 49900), (99600, 50000, 99600, 49900)), ((99600, 49900, 99480, 49900), (99600, 49900, 99700, 49900)), ((99600, 49900, 99700, 49900), (99820, 49900, 99700, 49900)), ((99600, 50000, 99600, 49900), (99700, 49900, 99700, 50000)), ((99700, 49550, 99700, 49600), (99700, 49720, 99700, 49600)), ((99700, 49600, 99600, 49600), (99700, 49600, 99820, 49600)), ((99700, 49900, 99700, 49780), (99700, 49900, 99700, 50000))],
    },
}


def _cyclic(ring):
    """``ring`` as a tuple started at its least vertex, so rings equal up to their start compare equal."""
    k = min(range(len(ring)), key=lambda i: ring[i])  # loop-ok: a few vertices
    return tuple(ring[k:] + ring[:k])


def _stream(rings):
    """Rings as the ``(x, y, sizes)`` int64 columns the bindings read."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: a few vertices
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: a few vertices
    return x, y, np.array([len(r) for r in rings], dtype=np.int64)  # loop-ok: a few rings


def _rings(x, y, sizes):
    """``(x, y, sizes)`` columns back as point lists."""
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: a few rings
        out.append(list(zip(x[at:at + n].tolist(), y[at:at + n].tolist())))
        at += n
    return out


def _klayouts_polygon_counter_clockwise():
    """KLayout's merged polygon in the stitch's own sense: outer counter-clockwise, holes clockwise."""
    return {_cyclic(MERGED_HULL[::-1])} | {_cyclic(h[::-1]) for h in MERGED_HOLES}  # loop-ok: three holes


def _spliced(parent, child, point):
    """One ring: ``parent`` up to ``point``, then all of ``child`` from ``point`` round to it, then the rest."""
    i, j = parent.index(point), child.index(point)
    return parent[:i + 1] + child[j + 1:] + child[:j + 1] + parent[i + 1:]


@pytest.mark.parametrize("first", ["c_shape", "island"])
def test_the_stitch_of_the_two_pieces_is_klayouts_polygon(first):
    """The C and the island, stitched where they touch: KLayout's hull and three holes.

    The stitch answered FRAME's outline (the slot cut right through) and all
    of BOX as one clockwise "hole": 155,000 dbu^2 of material instead of
    215,000, the 30,000 dbu^2 island reversed into a hole.
    """
    rings = [C_SHAPE, ISLAND] if first == "c_shape" else [ISLAND, C_SHAPE]
    got = _rings(*_kernel._join_at_points(*_stream(rings), stitch=True))
    assert {_cyclic(r) for r in got} == _klayouts_polygon_counter_clockwise()  # loop-ok: four rings


@pytest.mark.parametrize("touch", [(100, 300), (400, 300), (400, 400), (100, 400)])
def test_one_ring_through_a_touch_is_split_into_klayouts_polygon(touch):
    """The C and the island as ONE ring through one of their four touches, stitched: the same polygon.

    This is the path the stitch itself makes of the two pieces; the split of
    such a path took the island's loop -- the edges between the repeated
    vertices -- for a hole.
    """
    ring = _spliced(C_SHAPE, ISLAND, touch)
    got = _rings(*_kernel._join_at_points(*_stream([ring]), stitch=True))
    assert {_cyclic(r) for r in got} == _klayouts_polygon_counter_clockwise()  # loop-ok: four rings


def test_the_merged_view_of_the_xor_is_klayouts_polygon():
    """``Region.boolean_split(.., "xor")``: the merged view is KLayout's polygon, its area KLayout's.

    The pieces stay the boolean's own (FRAME - BOX, then BOX - FRAME); the view
    is what every command with merged semantics reads.
    """
    box = _kernel.Region.from_rings(KEY, *_stream([BOX]), merge=True)
    frame = _kernel.Region.from_rings(KEY, *_stream([FRAME]), merge=True)
    pieces, view = box.boolean_split(frame, "xor")
    assert view is not None, "the two pieces touch, so the view differs from them"
    got = _rings(*view.hull_and_hole_rings())
    assert _cyclic(got[0]) == _cyclic(MERGED_HULL)
    assert sorted(_cyclic(h) for h in got[1:]) == sorted(_cyclic(h) for h in MERGED_HOLES)  # loop-ok: three
    assert view.exact_area() == MERGED_AREA
    assert pieces.exact_area() == MERGED_AREA


@pytest.fixture(name="cpp")
def fixture_cpp(monkeypatch):
    """The C++ route on the host, the hierarchical pass free to take one placement."""
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = (_cpphier.set_enabled(True), _cpphier.set_distance_enabled(True))
    yield
    _cpphier.set_distance_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _placed(tmp_path, orientation, first=None, second=None):
    """Cell C holding ``first`` (1/0, BOX by default) and ``second`` (2/0, FRAME), placed once in TOP."""
    first, second = first or BOX, second or FRAME
    angle, reflect = orientation
    cell = g.structure("C", g.boundary(1, 0, first) + g.boundary(2, 0, second))
    top = g.structure("TOP", g.sref("C", ORIGIN[0], ORIGIN[1], reflect=reflect,
                                    angle=float(angle) if angle else None))
    path = tmp_path / f"xor_{angle}_{int(reflect)}.gds"
    path.write_bytes(g.library(cell + top))
    return str(path)


def _xor_checked(path, route, distance):
    """``a ^ b`` of the placed layout on ``route``: its area, and its width and space pairs below ``distance`` um."""
    was = _cpphier.set_enabled(route == "hierarchical")
    try:
        layout = davinci.Layout(path)
        nothing = layout.read_layer(39, 0)
        xor = (layout.read_layer(1, 0) - nothing) ^ (layout.read_layer(2, 0) - nothing)
        return (xor.area(), _pairs(xor.width(distance, metric=davinci.euclidean)),
                _pairs(xor.space(distance, metric=davinci.euclidean)))
    finally:
        _cpphier.set_enabled(was)


def _pairs(answer):
    """An edge-pair answer as the sorted list of its pairs, each its two edges in sorted order."""
    a = answer.edge_pair_array
    cols = [np.asarray(c).tolist()
            for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)]  # loop-ok: eight
    return sorted(tuple(sorted((tuple(r[:4]), tuple(r[4:])))) for r in zip(*cols))  # loop-ok: a few pairs


@pytest.mark.parametrize("route", ["hierarchical", "flat"])
@pytest.mark.parametrize("orientation", ORIENTATIONS, ids=lambda o: f"{o[0]}{'m' if o[1] else ''}")
def test_area_width_and_space_of_the_xor_are_klayouts(tmp_path, cpp, orientation, route):
    """Every orientation, both routes: ``(a ^ b).area()`` and its width and space pairs are KLayout's."""
    area, width, space = _xor_checked(_placed(tmp_path, orientation), route, 0.12)
    assert area.value == MERGED_AREA, "155,000 dbu^2 when the island is reversed into a hole"
    want = KLAYOUT[orientation]
    assert width == want["width"]
    assert space == want["space"]


# 2. two halves sharing an edge
BAR = [(100, 0), (110, 0), (110, 480), (100, 480)]
ELL = [(0, 0), (110, 0), (110, 10), (100, 10), (100, 490), (0, 490)]
# KLayout 0.30.9: (BAR ^ ELL).merged() -- one polygon, no hole; and in every orientation of
# the placed layout, width_check(15) and space_check(15) of A ^ B answer no pair
SLIT_MERGED_HULL = [(0, 0), (0, 490), (100, 490), (100, 480), (110, 480), (110, 10), (100, 10), (100, 0)]
SLIT_MERGED_AREA = 53700


def test_the_merged_view_of_two_halves_sharing_an_edge_has_no_slit():
    """``Region.boolean_split(.., "xor")`` of BAR and ELL: the view is KLayout's one 8-vertex polygon.

    The xor answered one 9-vertex ring running down x = 100 and back up it:
    the halves' shared edge, kept as a slit.
    """
    bar = _kernel.Region.from_rings(KEY, *_stream([BAR]), merge=True)
    ell = _kernel.Region.from_rings(KEY, *_stream([ELL]), merge=True)
    pieces, view = bar.boolean_split(ell, "xor")
    got = _rings(*view.hull_and_hole_rings())
    assert [_cyclic(r) for r in got] == [_cyclic(SLIT_MERGED_HULL)]  # loop-ok: one ring
    assert view.exact_area() == pieces.exact_area() == SLIT_MERGED_AREA


@pytest.mark.parametrize("route", ["hierarchical", "flat"])
@pytest.mark.parametrize("orientation", ORIENTATIONS, ids=lambda o: f"{o[0]}{'m' if o[1] else ''}")
def test_width_and_space_of_two_halves_sharing_an_edge_are_klayouts(tmp_path, cpp, orientation, route):
    """Every orientation, both routes: no width or space pair below 15 dbu, as KLayout; the area KLayout's.

    Unturned, the slit gave one width and one space pair on both routes.
    """
    area, width, space = _xor_checked(_placed(tmp_path, orientation, BAR, ELL), route, 0.015)
    assert area.value == SLIT_MERGED_AREA
    assert width == []
    assert space == []


PLATE = [(0, 0), (1000, 0), (1000, 800), (0, 800)]
# two boxes inside PLATE, touching at their corners (500, 400)
INSETS = [[(200, 200), (500, 200), (500, 400), (200, 400)], [(500, 400), (700, 400), (700, 600), (500, 600)]]
# KLayout 0.30.9: (PLATE ^ INSETS).merged() -- one polygon, PLATE's hull and two holes
INSET_MERGED_HULL = [(0, 0), (0, 800), (1000, 800), (1000, 0)]
INSET_MERGED_HOLES = [[(200, 200), (500, 200), (500, 400), (200, 400)],
                      [(500, 400), (700, 400), (700, 600), (500, 600)]]
INSET_MERGED_AREA = 700000


@pytest.mark.parametrize("plate_first", [True, False], ids=["plate_first", "insets_first"])
def test_an_xor_with_one_empty_half_is_klayouts_polygon(plate_first):
    """INSETS lie inside PLATE, so one half of the xor is empty: the other half alone, KLayout's polygon.

    The two holes touch at a point and stay two holes, as KLayout keeps them.
    """
    plate = _kernel.Region.from_rings(KEY, *_stream([PLATE]), merge=True)
    insets = _kernel.Region.from_rings(KEY, *_stream(INSETS), merge=True)
    pieces, view = plate.boolean_split(insets, "xor") if plate_first else insets.boolean_split(plate, "xor")
    shown = view if view is not None else pieces
    got = _rings(*shown.hull_and_hole_rings())
    assert _cyclic(got[0]) == _cyclic(INSET_MERGED_HULL)
    assert sorted(_cyclic(h) for h in got[1:]) == sorted(_cyclic(h) for h in INSET_MERGED_HOLES)  # loop-ok: two
    assert shown.exact_area() == pieces.exact_area() == INSET_MERGED_AREA


def _opposite_runs_on_one_line(rings):
    """How many pairs of axis-parallel edges of one polygon's rings overlap on one line running opposite ways."""
    runs = {}
    for ring in rings:  # loop-ok: a few rings
        for k, p in enumerate(ring):  # loop-ok: a few vertices
            q = ring[(k + 1) % len(ring)]
            if p[0] == q[0] and p[1] != q[1]:
                runs.setdefault(("x", p[0]), []).append((min(p[1], q[1]), max(p[1], q[1]), q[1] > p[1]))
            elif p[1] == q[1] and p[0] != q[0]:
                runs.setdefault(("y", p[1]), []).append((min(p[0], q[0]), max(p[0], q[0]), q[0] > p[0]))
    count = 0
    for line in runs.values():  # loop-ok: a few lines
        for k, (lo, hi, up) in enumerate(line):  # loop-ok: a few runs
            count += sum(up != u and min(hi, h) > max(lo, w) for w, h, u in line[k + 1:])  # loop-ok: a few runs
    return count


@pytest.mark.parametrize("transposed", [False, True], ids=["drawn", "transposed"])
def test_no_xor_view_of_random_lattice_boxes_holds_a_slit(transposed):
    """40 scenes of 30 boxes per operand on a 10-dbu lattice (corners and edges meet often), x and y swapped too.

    Before, about one scene in ten had a polygon in the xor's merged view
    with two edges running opposite ways along one line. The view's area is
    also the pieces' (the two halves share no area).
    """
    rng = np.random.default_rng(73)
    for _ in range(40):  # loop-ok: forty small scenes
        operands = []
        for _side in range(2):  # loop-ok: two operands
            corner = rng.integers(0, 12, size=(30, 2)) * 10
            extent = rng.integers(1, 4, size=(30, 2)) * 10
            boxes = [[(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
                     for (x0, y0), (w, h) in zip(corner.tolist(), extent.tolist())]  # loop-ok: 30 boxes
            if transposed:
                boxes = [[(y, x) for x, y in box] for box in boxes]  # loop-ok: 30 boxes
            operands.append(_kernel.Region.from_rings(KEY, *_stream(boxes), merge=True))
        pieces, view = operands[0].boolean_split(operands[1], "xor")
        if view is None:
            continue
        assert view.exact_area() == pieces.exact_area()
        polygons = []
        for ring in _rings(*view.hull_and_hole_rings()):  # loop-ok: the view's rings
            twice = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1]))  # loop-ok: vertices
            if twice < 0:  # a hull (clockwise) starts a polygon; its holes follow it
                polygons.append([ring])
            else:
                polygons[-1].append(ring)
        assert sum(_opposite_runs_on_one_line(p) for p in polygons) == 0  # loop-ok: the view's polygons
