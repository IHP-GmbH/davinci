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
"""Where Davinci and KLayout 0.30.9 answer differently: small scenes per known class, for review.

Every scene is a handful of polygons in dbu (1 nm) -- hand-made, or cut out
of the loop's layouts and shrunk while KLayout kept its answer -- written as
a GDS and run through the DRC expression exactly as the deck writes it. The
test asserts DAVINCI'S answer exactly, so any engine change shows here; the
KLayout 0.30.9 answer on the same scene, flat and deep, is stored beside it
as data (``data/klayout_differences/<scene>.json``: the scene, both
expressions, both engines' answers, the KLayout version, the date) and
printed in every assertion message. Nothing here says which engine is
right: each row waits for the owner's review. The scenes were cut on KLayout 0.30.14 (07 Dec 2026); the records were
re-run on KLayout 0.30.9 on 15 Dec 2026 (the project matches 0.30.9): the same answers on 31 of the 36 scenes, and on
four NW.b1 / M2.2b scenes 0.30.9 answers as Davinci does (``_K09_AGREES``; the table gives both), on the fifth
(f_m22b_minimal) only in the deck's shielded form.

Each scene also carries what KLayout's OWN documentation of the keyword
expects: the quoted sentences, the expectation and a verdict (AGREE,
DAVINCI_VS_DOC, KLAYOUT_VS_DOC, BOTH_VS_DOC, DOC_SILENT); see CASES. A
CONTROL scene is one where the engines agree, kept to pin the cause.
DOC_ADVERSE: KLayout matches its documentation, which itself calls the
outcome an adverse effect and names ``transparent``, under which KLayout
answers as Davinci does.

=========  =======================  ===================  ===================  ==============  =======
class      scene                    Davinci (2d920353)   KLayout 0.30.9       doc verdict     status
=========  =======================  ===================  ===================  ==============  =======
A2         a2_m1e_flat: two wide    2 pairs: the 0.19    flat 0, deep 0       DOC_ADVERSE     REVIEW
           metal1 bars 0.19 um      um gap, both ways    (transparent 2)
           apart (M1.e)
A2         a2_m2e..m5e_flat,        2 pairs each         flat 0, deep 0       DOC_ADVERSE     REVIEW
           a2_m2f..m5f_flat,
           a2_tm2br_flat (the
           other deck forms),
           a2_m1e_gap_50nm,
           a2_m1e_overlap_5um
A2         a2_m1e_identical_twins:  2 pairs              flat 0, deep 0 (as   DOC_ADVERSE     REVIEW
           no stubs, the wide                            its doc says of
           shapes ARE the metal's                        identical features)
A2         a2_m1e_halves_in_cells:  2 pairs              flat 0, deep 0 (the  DOC_ADVERSE     REVIEW
           the upper bar's halves                        hierarchy alone
           in two placed cells                           changes nothing)
A2         a2_m1e_hier: FMD_QNC_07a 2 pairs (the gap,    flat 0, deep 1       KLAYOUT_VS_DOC  REVIEW
           gap, metal1, shrunk;     both ways)           (the plate's tilted  (KLayout
           box and plate, 2 cells                        edge vs the box)     deep)
A2         a2_m1e_deep_split: the   2 pairs              flat 0, deep 1       KLAYOUT_VS_DOC  REVIEW
           same 5 shapes, ONE cell
NBL.d      b_nbld: pwell_block on   1 pair: region vs    flat 0, deep 0       DOC_ADVERSE     REVIEW
           nBuLay (+ a cap), nwell  finger, 1.65 um      (transparent 1)
           inside, a finger below;
           b_nbld_identical (no
           cap), b_nbld_plain (no
           without_touching_edges)
NW.b1      c_nwb1: OpenTestChip     0 pairs; 1 merged    flat 0, deep 0       AGREE           AGREE
           R1's corner: rectangle   subject              (0.30.14 deep 1:     (0.30.14:       (0.30.9)
           holding the nwell, L, 4                       the L's top edge, 9  KLAYOUT_VS_DOC)
           strips                                        subject pieces)
NW.b1      c_nwb1_no_strips: R + L  0 pairs              flat 0, deep 0       AGREE           AGREE
           only (bbox 3.7x area)                         (0.30.14 deep 1,                     (0.30.9)
                                                         max_area_ratio)
NW.b1      c_nwb1_short: legs cut   0 pairs              flat 0, deep 0       AGREE           CONTROL
           (bbox 2.3x area)
Angle45    d_angle45: FMD_QNC_10's  (0,0)-(10,420): cut  (0,0)-(10,420): cut  DOC_SILENT      AGREE
           near-vertical edge, a    at the box corner    at the box corner                    (decision
           box corner 0.45 dbu      (decision 309: the   0.45 dbu off it                      309)
           inside the polygon       merge snaps like
                                    KLayout)
Angle45    d_angle45_corner_outside (0,0)-(10,420)       (0,0)-(10,420)       DOC_SILENT      CONTROL
Angle45    d_angle45_corner_on_edge (0,0)-(9,396)        (0,0)-(9,396)        AGREE           CONTROL
M2.2b      f_m22b_corner: GF180     0 pairs (with or     0 pairs, flat and    BOTH_VS_DOC     AGREE
           caravel_18100003's slot  without              deep (0.30.14: 1     (the owner's    (0.30.9)
           against wide inside one  without_touching_    pair, corner to      principle
           merged metal2 shape;     edges)               corner, 0.135 um)    sides with
           f_m22b_gap_290nm                                                   Davinci)
M2.2b      f_m22b_minimal: the      0 pairs (shielded    shielded 0 (0.30.14  DAVINCI_VS_DOC  REVIEW
           partner box also drawn   and transparent)     1); transparent 1    (separated by
           on the receiver, joined                                            material, not
           by a bar (3 + 1 boxes)                                             space)
CO.6a      g_co6a_width: GF180      5 width pairs, each  the same 5 pairs,    BOTH_VS_DOC     AGREE
           contact_golden's Z of    split as KLayout's   the same split       (first_edges    (decision
           two metal1 bars          scanner (349)                             should give     349)
                                                                              both edges)
CO.6a      g_co6a_mirrored: the Z   5 pairs, the same    5 pairs              BOTH_VS_DOC     AGREE
           mirrored in x            split
CO.6a      j_width_partial: a 0.3   the neck's partial   the same pair, the   BOTH_VS_DOC     AGREE
           um neck between pads     edges, top first     top edge first
sep, one   i_sep_same_shape(_cap):  0 pairs, shielded    0 shielded; 2        KLAYOUT_VS_DOC  REVIEW
shape      a U on 3/0, its copy on  and transparent      TRANSPARENT (the     (the owner's
           4/0 (+ a cap): the                            U's slot sides: one  reading)
           owner's example                               shape with itself)
DENSITY    e1_density_unread_layer  M1.j box -5..5 um,   M1.j box -5..7 x     DAVINCI_VS_DOC  REVIEW
           (a shape on 300/0)       4.0 %                -5..5 um, 3.333 %
DENSITY    e2_density_origin        M1.j box 0..20 um,   M1.j box 10..20 um,  DAVINCI_VS_DOC  REVIEW
           (shapes at 10..20 um)    1.0 %                4.0 %
DENSITY    e3_density_text: a text  M1.j box -5..5 um,   M1.j box -5..20 x    DAVINCI_VS_DOC  REVIEW
           on 300/0, 20 um away     4.0 %                -5..5 um, 1.6 %
=========  =======================  ===================  ===================  ==============  =======

What the scenes taught (for the review):

- A2 / NBL.d: KLayout hides a pair across a gap when the partner layer carries a twin of the subject's own edge
  (the wide part of the same metal; pwell_block drawn on nBuLay) -- also when the two polygons are identical
  (a2_m1e_identical_twins), exactly as its documentation of shielding says ("B features which are identical
  to A features will shield those entirely", an effect it calls adverse, naming ``transparent``): DOC_ADVERSE.
  Davinci reports the pair, KLayout's transparent answer (amendment A2, 91b7bf82; the owner's principle: a
  separation is between two different shapes). Where KLayout DEEP reports it, deep contradicts its
  documentation (KLAYOUT_VS_DOC): the split below.
- KLayout DEEP answers differently from flat on FMD_QNC_07a and OpenTestChip because deep mode SPLITS large
  merged polygons (its documented defaults: max_vertex_count 16, max_area_ratio 3): on a2_m1e_deep_split the
  split cuts the twin edge, and on c_nwb1 / c_nwb1_no_strips it makes the L's top band a polygon of its own;
  c_nwb1_short, under both limits, is not split and KLayout deep answers as flat does. The cell hierarchy is
  not needed: a2_m1e_deep_split is one cell and gives the deep answer. Davinci merges and answers as KLayout
  flat does on NW.b1, and with A2 reports the gap on M1.e in both cases.
- Angle45: KLayout's merge cuts an edge where another polygon's corner lies within half a dbu INSIDE it; Davinci
  keeps the edge whole. A sub-dbu difference of the marker, not of the verdict. With the corner outside the
  polygon or exactly on the edge both engines cut it alike (the controls).
- M2.2b, "a partner polygon INSIDE the receiver's merged shape": a euclidean corner-to-corner pair (0.135 um,
  zero projection) whose partner (``wide``) is a piece of the SAME merged metal2 shape; KLayout measures through
  the receiver's own material and reports it, Davinci does not (f_m22b_minimal: four boxes).
- Separation within ONE shape (the owner's example): with ``transparent`` KLayout pairs a U's two slot sides
  against the U's own copy on the other layer; Davinci never does (2d920353). Shielded, both give nothing.
- CO.6a: the width pairs agree as edge sets, but which edge comes FIRST differs on two pairs; the deck's
  ``first_edges`` / ``second_edges`` step sees it. KLayout's documentation says both edges of a symmetric (width)
  pair are delivered by ``first_edges``; neither engine does.
- DENSITY (IHP Mn.j / TMn.c, and GF180 Mn.4 whose deck takes the extent the same way): Davinci's extent is the
  box of the layers the run READ, always holding (0, 0); KLayout's ``extent`` bounds every shape in the file.
  The marker's box and the ratio differ, so near a limit the verdict can differ too.

The table's figures are the ones measured when the scenes were written; the
assertions and the stored data are the authority.

NOT a class here: D36, the GF180 deck-version rows (the reference runs a
newer GF180 deck than the one the Davinci GF180 deck follows). Those are
deck differences, not engine ones, and are being ported deck-side.

The RESOLVED differences are pinned elsewhere and not repeated:
``test_separation_twin_edge.py`` (the M1.e gap on FMD_QNC_07a reported, a
shape never paired with its own boundary on the other layer, NBL.c).
"""

import json
import os

import klayout.db as kdb
import numpy as np
import pytest

import davinci

DATA = os.path.join(os.path.dirname(__file__), "data", "klayout_differences")


def _box(x1, y1, x2, y2):
    return [[x1, y1], [x1, y2], [x2, y2], [x2, y1]]


# FMD_QNC_07a's M1.e gap (TO_Apr2025), metal1 only, moved by (-500.000, -580.000) um and shrunk shape by shape
# while KLayout kept its answer: the line's top box (cell via_stack$2) and the four GND polygons left around the
# plate, whose 5-dbu tilted bottom edge (32380,13315)-(17690,13320) faces the box's top 0.185-0.19 um away.
SCENE_FMD07A_BOX = [[-7345, -865], [-7345, 865], [7345, 865], [7345, -865]]
SCENE_FMD07A_PLATE = [
    [[44095, -26800], [44095, -7990], [48320, -7990], [48320, 5810], [44095, 5810], [44095, 53200],
     [65000, 53200], [65000, 13865], [60405, 13865], [60405, 11785], [65000, 11785], [65000, 4760], [54140, 4760],
     [54140, -7040], [65000, -7040], [65000, -26800]],
    [[-15000, 10680], [-15000, 40680], [65000, 40680], [65000, 13865], [60405, 13865], [60405, 11785],
     [65000, 11785], [65000, 10680], [44095, 10680], [44095, 10695], [43915, 10695], [43915, 10680],
     [42915, 10680], [42915, 10815], [36205, 10815], [34880, 12140], [34880, 13315], [32380, 13315],
     [17690, 13320], [15185, 13320], [15185, 11715], [14285, 10815], [7150, 10815], [7150, 10680]],
    [[-15000, -26800], [-15000, 1380], [1115, 1380], [1115, -10420], [12515, -10420], [12515, 1380],
     [-15000, 1380], [-15000, 53200], [13735, 53200], [13735, 10815], [7150, 10815], [7150, 8730], [13735, 8730],
     [13735, -4165], [12805, -4165], [12805, -5295], [13735, -5295], [13735, -26800]],
    [[-15000, -26800], [-15000, -19680], [65000, -19680], [65000, -26800]],
]

# The scenes: {scene: {"top": cell, "cells": {cell: {"shapes": {"layer/datatype": [ring, ...]},
# "insts": [[child, dx, dy(, rot, mirror)], ...], optional "texts": {"layer/datatype": [[string, x, y], ...]}}}}},
# in dbu (1 nm). The generator of the stored records imports
# this module (SCENES, CASES, DAVINCI_OF); each record carries the scene it was run on.
SCENES = {
    # A2: metal1 against its own wide part (M1.e), the two bars' wide twins share the gap's edges.
    "a2_m1e_flat": {"top": "TOP", "cells": {"TOP": {"shapes": {"8/0": [
        [[0, 0], [0, 3000], [20000, 3000], [20000, 0], [10100, 0], [10100, -1000], [9900, -1000], [9900, 0]],
        [[0, 3190], [0, 6190], [9900, 6190], [9900, 7190], [10100, 7190], [10100, 6190], [20000, 6190], [20000, 3190]],
    ]}, "insts": []}}},
    # A2 as KLayout deep finds it: FMD_QNC_07a's gap, the box and the plate in two placed cells.
    "a2_m1e_hier": {"top": "TOP", "cells": {
        "TOP": {"shapes": {}, "insts": [["BOX", 25030, 12265], ["PLATE", 0, 0]]},
        "BOX": {"shapes": {"8/0": [SCENE_FMD07A_BOX]}, "insts": []},
        "PLATE": {"shapes": {"8/0": SCENE_FMD07A_PLATE}, "insts": []},
    }},
    # The same shapes in ONE cell: KLayout deep still reports the gap, flat does not -- deep mode splits the large
    # merged plate (its twin edge on the wide layer is cut), the cell hierarchy is not needed.
    "a2_m1e_deep_split": {"top": "TOP", "cells": {"TOP": {"shapes": {"8/0": [
        [[17685, 11400], [17685, 13130], [32375, 13130], [32375, 11400]]] + SCENE_FMD07A_PLATE}, "insts": []}}},
    # A2 in M2.f's form: 12 um bars, 0.5 um apart, 30 um long, a 1 um stub each.
    "a2_m2f_flat": {"top": "TOP", "cells": {"TOP": {"shapes": {"10/0": [
        [[0, 0], [0, 12000], [30000, 12000], [30000, 0], [15500, 0], [15500, -2000], [14500, -2000], [14500, 0]],
        [[0, 12500], [0, 24500], [14500, 24500], [14500, 26500], [15500, 26500], [15500, 24500], [30000, 24500],
         [30000, 12500]],
    ]}, "insts": []}}},
    # A2 in TM2.bR's form: 6 um bars, 4 um apart, 60 um long, a 2 um stub each.
    "a2_tm2br_flat": {"top": "TOP", "cells": {"TOP": {"shapes": {"134/0": [
        [[0, 0], [0, 6000], [60000, 6000], [60000, 0], [31000, 0], [31000, -3000], [29000, -3000], [29000, 0]],
        [[0, 10000], [0, 16000], [29000, 16000], [29000, 19000], [31000, 19000], [31000, 16000], [60000, 16000],
         [60000, 10000]],
    ]}, "insts": []}}},
    # NBL.d's second term: pwell_block (46/21) drawn on nBuLay (32/0) with a cap the nBuLay copy adds (so the
    # two polygons differ), an nwell (31/0) inside, and a separate nBuLay finger 1.65 um below.
    "b_nbld": {"top": "TOP", "cells": {"TOP": {"shapes": {
        "46/21": [_box(0, 0, 10000, 6000)],
        "32/0": [_box(0, 0, 10000, 6000), _box(4000, 6000, 6000, 8000), _box(0, -4650, 10000, -1650)],
        "31/0": [_box(2000, 2000, 8000, 4000)],
    }, "insts": []}}},
    # NW.b1's second term at OpenTestChip R1's corner, the real shapes moved by (-5000.000, +4150.000) um: a
    # pwell_block rectangle holding the nwell, an L of pwell_block overlapping it by 0.65 x 2 um, and the four
    # pwell_block strips under the rectangle (they make the merged polygon large enough that KLayout's deep mode
    # splits it, which is what frees the L's top edge; without them both KLayout modes answer 0).
    "c_nwb1": {"top": "TOP", "cells": {"TOP": {"shapes": {
        "31/0": [_box(-81020, -3200, 6980, 10245)],
        "46/21": [_box(-81020, -5700, 6980, 10245),
                  [[8560, -47570], [8560, -5570], [6330, -5570], [6330, -3570], [10560, -3570], [10560, -45570],
                   [14510, -45570], [14510, -47570]],
                  _box(-28520, -205700, -26520, -5700), _box(-22520, -205700, -20520, -5700),
                  _box(-16520, -205700, -14520, -5700), _box(-10520, -205700, -8520, -5700)],
    }, "insts": []}}},
    # topmetal2_drw_Angle45 at FMD_QNC_10 (504.880, 1229.240) moved to the origin: the arc's near-vertical
    # edge (0,0)-(10,440) ends on the box's left side, whose corner (10,420) lies 0.45 dbu off that edge.
    "d_angle45": {"top": "TOP", "cells": {"TOP": {"shapes": {"134/0": [
        [[-35, -440], [0, 0], [10, 440], [15010, 440], [15010, -440]],
        _box(10, 420, 15010, 5420),
    ]}, "insts": []}}},
    # GF180 M2.2b (caravel_18100003, cell OTA_2stage_macro, moved by (-400.000, -543.000) um), shrunk to the four
    # metal2 boxes that keep KLayout's pair: a slot's bottom (y = 0.49 um, x < 0.22 um) and the bottom of `wide`
    # (y = 0.625 um, x >= 0.22 um) meet corner to corner, 0.135 um apart, inside ONE merged metal2 shape.
    "f_m22b_corner": {"top": "TOP", "cells": {"TOP": {"shapes": {"36/0": [
        _box(-63780, -1510, 4220, 490), _box(220, 285, 2220, 61220), _box(2220, 285, 4220, 62490),
        _box(4220, 625, 34015, 15625),
    ]}, "insts": []}}},
    # GF180 CO.6a's width step on the testcase contact_golden at (515.687, 800.994), moved by (-515.000, -800.000)
    # um: a Z of two overlapping metal1 bars, merged into one polygon (shrunk while KLayout kept its partial pair).
    "g_co6a_width": {"top": "TOP", "cells": {"TOP": {"shapes": {"34/0": [
        [[667, 919], [667, 1029], [157, 1029], [157, 1249], [817, 1249], [817, 1219], [1367, 1219], [1367, 919]],
    ]}, "insts": []}}},
    # Density, a shape on a layer the deck never reads (300/0): KLayout's extent bounds it, Davinci's does not.
    "e1_density_unread_layer": {"top": "TOP", "cells": {"TOP": {"shapes": {
        "1/0": [_box(-5000, -5000, 5000, 5000)],
        "8/0": [_box(-1000, -1000, 1000, 1000)],
        "300/0": [_box(5000, -5000, 7000, 5000)],
    }, "insts": []}}},
    # Density, a layout away from the origin: Davinci's extent always holds (0, 0).
    "e2_density_origin": {"top": "TOP", "cells": {"TOP": {"shapes": {
        "1/0": [_box(10000, 10000, 20000, 20000)],
        "8/0": [_box(14000, 14000, 16000, 16000)],
    }, "insts": []}}},
}


def _two_bars(layer, height, gap, length, stub, offset=0, stubs=True):
    """Two bars ``gap`` apart, the upper one moved by ``offset``; each with a narrow stub on its far side (so its
    wide part is not the identical polygon) unless ``stubs`` is false."""
    sw, sh = stub
    mid = length // 2
    low = [[0, 0], [0, height], [length, height], [length, 0]]
    top = height + gap
    high = [[offset, top], [offset, top + height], [offset + length, top + height], [offset + length, top]]
    if stubs:
        low = low[:3] + [[length, 0], [mid + sw // 2, 0], [mid + sw // 2, -sh], [mid - sw // 2, -sh],
                         [mid - sw // 2, 0]]
        high = high[:2] + [[offset + mid - sw // 2, top + height], [offset + mid - sw // 2, top + height + sh],
                           [offset + mid + sw // 2, top + height + sh], [offset + mid + sw // 2, top + height]] + high[2:]
    return {"top": "TOP", "cells": {"TOP": {"shapes": {f"{layer[0]}/{layer[1]}": [low, high]}, "insts": []}}}


# The A2 variants: the other metals' forms, gap and overlap variants, and a control with identical twins.
# {scene: (rule, layer, width, value, length, bars keywords)}
A2_VARIANTS = {
    "a2_m2e_flat": ("M2.e", (10, 0), 0.39, 0.24, 1.0, dict(height=1000, gap=200, length=20000, stub=(200, 1000))),
    "a2_m3e_flat": ("M3.e", (30, 0), 0.39, 0.24, 1.0, dict(height=1000, gap=200, length=20000, stub=(200, 1000))),
    "a2_m4e_flat": ("M4.e", (50, 0), 0.39, 0.24, 1.0, dict(height=1000, gap=200, length=20000, stub=(200, 1000))),
    "a2_m5e_flat": ("M5.e", (67, 0), 0.39, 0.24, 1.0, dict(height=1000, gap=200, length=20000, stub=(200, 1000))),
    "a2_m3f_flat": ("M3.f", (30, 0), 10.0, 0.6, 10.0, dict(height=12000, gap=500, length=30000, stub=(1000, 2000))),
    "a2_m4f_flat": ("M4.f", (50, 0), 10.0, 0.6, 10.0, dict(height=12000, gap=500, length=30000, stub=(1000, 2000))),
    "a2_m5f_flat": ("M5.f", (67, 0), 10.0, 0.6, 10.0, dict(height=12000, gap=500, length=30000, stub=(1000, 2000))),
    "a2_m1e_gap_50nm": ("M1.e", (8, 0), 0.3, 0.22, 1.0, dict(height=3000, gap=50, length=20000, stub=(200, 1000))),
    "a2_m1e_overlap_5um": ("M1.e", (8, 0), 0.3, 0.22, 1.0,
                           dict(height=3000, gap=190, length=20000, stub=(200, 1000), offset=15000)),
    "a2_m1e_identical_twins": ("M1.e", (8, 0), 0.3, 0.22, 1.0,
                               dict(height=3000, gap=190, length=20000, stub=(200, 1000), stubs=False)),
}
for _name, (_rule, _layer, _w, _v, _l, _bars) in A2_VARIANTS.items():  # loop-ok: fixture
    SCENES[_name] = _two_bars(_layer, **_bars)
# NBL.d with pwell_block drawn IDENTICALLY on nBuLay (no cap), and the deck's term without without_touching_edges.
SCENES["b_nbld_identical"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "46/21": [_box(0, 0, 10000, 6000)],
    "32/0": [_box(0, 0, 10000, 6000), _box(0, -4650, 10000, -1650)],
    "31/0": [_box(2000, 2000, 8000, 4000)],
}, "insts": []}}}
SCENES["b_nbld_plain"] = SCENES["b_nbld"]
# NW.b1 without the four strips: the merged pwell_block still has a bounding box over 3x its area (the long L
# leg and the wide rectangle), so KLayout deep splits it all the same (max_area_ratio).
SCENES["c_nwb1_no_strips"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "31/0": SCENES["c_nwb1"]["cells"]["TOP"]["shapes"]["31/0"],
    "46/21": SCENES["c_nwb1"]["cells"]["TOP"]["shapes"]["46/21"][:2],
}, "insts": []}}}
# The CONTROL: the same corner with the L's leg and the rectangle cut short -- 12 points, a bounding box about
# 2.3x the area -- KLayout deep does not split it and answers as flat does: the split is the cause.
SCENES["c_nwb1_short"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "31/0": [_box(-5000, -3200, 6980, 10245)],
    "46/21": [_box(-5000, -5700, 6980, 10245),
              [[8560, -17570], [8560, -5570], [6330, -5570], [6330, -3570], [10560, -3570], [10560, -15570],
               [14510, -15570], [14510, -17570]]],
}, "insts": []}}}
# A2 with the upper bar's two halves in two different cells (each with its stub): the hierarchy alone does not
# change KLayout's answer -- deep is 0 as flat.
SCENES["a2_m1e_halves_in_cells"] = {"top": "TOP", "cells": {
    "TOP": {"shapes": {"8/0": [SCENES["a2_m1e_flat"]["cells"]["TOP"]["shapes"]["8/0"][0]]},
            "insts": [["LEFT", 0, 3190], ["RIGHT", 10000, 3190]]},
    "LEFT": {"shapes": {"8/0": [_box(0, 0, 10000, 3000), _box(5000, 3000, 5200, 4000)]}, "insts": []},
    "RIGHT": {"shapes": {"8/0": [_box(0, 0, 10000, 3000), _box(5000, 3000, 5200, 4000)]}, "insts": []},
}}
# Angle45 with the box corner OUTSIDE the polygon (0.545 dbu left of the edge at y = 420), and exactly ON the edge
# at (9, 396) (the edge (0,0)-(10,440) passes through every (k, 44k)).
SCENES["d_angle45_corner_outside"] = {"top": "TOP", "cells": {"TOP": {"shapes": {"134/0": [
    [[-35, -440], [0, 0], [10, 440], [15010, 440], [15010, -440]], _box(9, 420, 15010, 5420)]}, "insts": []}}}
SCENES["d_angle45_corner_on_edge"] = {"top": "TOP", "cells": {"TOP": {"shapes": {"134/0": [
    [[-35, -440], [0, 0], [10, 440], [15010, 440], [15010, -440]], _box(9, 396, 15010, 5396)]}, "insts": []}}}
# M2.2b's class at its smallest (the supervisor's probe, 07 Dec 2026): the partner box is ALSO drawn on the
# receiver's layer and joined to it by a bar, so it lies inside the receiver's merged shape.
SCENES["f_m22b_minimal"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "3/0": [_box(0, 0, 1000, 200), _box(1000, 335, 2000, 1335), _box(1000, 0, 1200, 400)],
    "4/0": [_box(1000, 335, 2000, 1335)],
}, "insts": []}}}
# The owner's example (07 Dec 2026): "separation is always between 2 polygons, not a single polygon". A U with a
# 0.19 um slot on layer 3/0, its identical copy on 4/0 (NBL.c's form) -- and the copy with a cap merged on top (the
# polygons then differ, as on OpenTestChip).
SCENE_U = [[0, 0], [0, 10000], [10000, 10000], [10000, 0], [4190, 0], [4190, 6000], [4000, 6000], [4000, 0]]
SCENES["i_sep_same_shape"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "3/0": [SCENE_U], "4/0": [SCENE_U]}, "insts": []}}}
SCENES["i_sep_same_shape_cap"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "3/0": [SCENE_U], "4/0": [SCENE_U, _box(2000, 9000, 8000, 12000)]}, "insts": []}}}
# A width check whose violation covers only PART of the edges: a 0.3 um neck between two 2 um pads.
SCENES["j_width_partial"] = {"top": "TOP", "cells": {"TOP": {"shapes": {"34/0": [
    [[0, 0], [0, 2000], [2000, 2000], [2000, 1150], [4000, 1150], [4000, 2000], [6000, 2000], [6000, 0], [4000, 0],
     [4000, 850], [2000, 850], [2000, 0]]]}, "insts": []}}}
# Density with a TEXT on a layer the deck never reads, 20 um away.
SCENES["e3_density_text"] = {"top": "TOP", "cells": {"TOP": {"shapes": {
    "1/0": [_box(-5000, -5000, 5000, 5000)], "8/0": [_box(-1000, -1000, 1000, 1000)]},
    "texts": {"300/0": [["FAR", 20000, 0]]}, "insts": []}}}
# M2.2b with the slot's bottom lowered to a 0.29 um corner distance (just under the 0.3 um rule).
SCENES["f_m22b_gap_290nm"] = {"top": "TOP", "cells": {"TOP": {"shapes": {"36/0": [
    _box(-63780, -1510, 4220, 335)] + SCENES["f_m22b_corner"]["cells"]["TOP"]["shapes"]["36/0"][1:]}, "insts": []}}}
# CO.6a's Z mirrored in x: which edge an engine names first follows the orientation.
SCENES["g_co6a_mirrored"] = {"top": "TOP", "cells": {"TOP": {"shapes": {"34/0": [
    [[-x, y] for x, y in reversed(SCENES["g_co6a_width"]["cells"]["TOP"]["shapes"]["34/0"][0])]]}, "insts": []}}}

# ----------------------------------------------------------------------------------------------------------------
# Scene and answer plumbing
# ----------------------------------------------------------------------------------------------------------------


def write_scene(path, scene):
    """The scene as a GDS (dbu 1 nm), cells and placements as given."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    cells = {name: ly.create_cell(name) for name in scene["cells"]}
    for name, content in scene["cells"].items():  # loop-ok: fixture
        for spec, rings in content["shapes"].items():  # loop-ok: fixture
            layer, datatype = (int(v) for v in spec.split("/"))
            index = ly.layer(layer, datatype)
            for ring in rings:  # loop-ok: fixture
                cells[name].shapes(index).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
        for spec, texts in content.get("texts", {}).items():  # loop-ok: fixture
            layer, datatype = (int(v) for v in spec.split("/"))
            for string, x, y in texts:  # loop-ok: fixture
                cells[name].shapes(ly.layer(layer, datatype)).insert(kdb.Text(string, kdb.Trans(x, y)))
        for child, dx, dy, *turn in content["insts"]:  # loop-ok: fixture
            rot, mirror = turn if turn else (0, False)
            cells[name].insert(kdb.CellInstArray(cells[child].cell_index(), kdb.Trans(rot, bool(mirror), dx, dy)))
    ly.write(path)
    return path


def edge_pairs(got):
    """An edge-pair result as sorted 8-lists in dbu, (first edge, second edge)."""
    arr = got.edge_pair_array
    cols = np.column_stack([np.asarray(getattr(arr, c), dtype=np.int64)
                            for c in ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")])
    return sorted(cols.reshape(-1, 8).tolist())


def edges(got):
    """An edge result as sorted 4-lists in dbu."""
    arr = got.edge_array
    cols = np.column_stack([np.asarray(getattr(arr, c), dtype=np.int64) for c in ("x1", "y1", "x2", "y2")])
    return sorted(cols.reshape(-1, 4).tolist())


def polygons(got):
    """A polygon result as sorted point lists in dbu."""
    return sorted(got.vertices_of(i).astype(np.int64).tolist() for i in range(got.size))  # loop-ok: rows


def record_of(name):
    """The stored record of a scene; it must carry this module's scene, expressions and documentation verdict."""
    with open(os.path.join(DATA, name + ".json"), encoding="utf-8") as handle:
        record = json.load(handle)
    stale = [key for key in ("class", "rule", "deck", "command", "expression_klayout", "expression_davinci",
                             "source", "doc") if record[key] != CASES[name][key]]  # loop-ok: fixed
    if record["scene"] != SCENES[name]:
        stale.append("scene")
    assert not stale, f"{name}: the stored record is stale in {stale}; re-run the generator"
    return record


def shown(name, davinci_answer):
    """The assertion message: Davinci, KLayout flat and deep, and the documentation, side by side."""
    record = record_of(name)
    modes = record["klayout"]["modes"]
    return "\n".join([
        f"scene {name} ({record['class']}, {record['rule']}): Davinci and {record['klayout']['version']} differ here; "
        f"the expected Davinci answer is the one measured on {record['davinci']['commit']}, not a ruling",
        f"  KLayout: {record['expression_klayout']}",
        f"  Davinci now: {json.dumps(davinci_answer)}",
        f"  KLayout flat: {json.dumps(modes['flat'])}",
        f"  KLayout deep: {json.dumps(modes['deep'])}",
        f"  doc ({record['doc']['verdict']}): {record['doc']['expectation']}"])


@pytest.fixture
def scene(tmp_path):
    """Opens a scene as a Davinci layout."""
    def opened(name):
        return davinci.Layout(write_scene(str(tmp_path / f"{name}.gds"), SCENES[name]))
    return opened


# ----------------------------------------------------------------------------------------------------------------
# The deck's expressions, in Davinci (the KLayout forms are in the stored records)
# ----------------------------------------------------------------------------------------------------------------

def wide_line_separation(layout, layer, width, value, length):
    """M1.e / Mn.e / Mn.f: ``layer.sep(layer.sized(-w/2).sized(w/2), d, projection_limits(length + 0.001, nil))``."""
    metal = layout.read_layer(*layer)
    wide = metal.sized(-0.5 * width).sized(0.5 * width)
    limits = davinci.projection_limits(length + 0.001, None)
    return {"deck": edge_pairs(metal.separation(wide, value, limits)),
            "transparent": edge_pairs(metal.separation(wide, value, limits, davinci.transparent))}


def tm2_br(layout):
    """TM2.bR: ``topmetal2.sep(l2, 5.0, projection_limits(50.001, nil))``.

    ``l2 = topmetal2.not(ind).sized(-2.5).sized(2.5)``, the wide part.
    """
    tm2 = layout.read_layer(134, 0)
    wide = (tm2 - layout.read_layer(27, 0)).sized(-2.5).sized(2.5)
    limits = davinci.projection_limits(50.0 + 0.001, None)
    return {"deck": edge_pairs(tm2.separation(wide, 5.0, limits)),
            "transparent": edge_pairs(tm2.separation(wide, 5.0, limits, davinci.transparent))}


def nbl_d_second_term(layout):
    """NBL.d: ``pwell_block.interacting(nwell).sep(nbulay, 2.2, euclidian, without_touching_edges)``."""
    nwell, pwell_block, nbulay = layout.read_layer(31, 0), layout.read_layer(46, 21), layout.read_layer(32, 0)
    region = pwell_block.interacting(nwell)
    return {"deck": edge_pairs(region.separation(nbulay, 2.2, davinci.without_touching_edges,
                                                 metric=davinci.euclidean)),
            "transparent": edge_pairs(region.separation(nbulay, 2.2, davinci.without_touching_edges,
                                                        davinci.transparent, metric=davinci.euclidean))}


def nbl_d_plain(layout):
    """NBL.d's term without without_touching_edges: ``pwell_block.interacting(nwell).sep(nbulay, 2.2, euclidian)``."""
    nwell, pwell_block, nbulay = layout.read_layer(31, 0), layout.read_layer(46, 21), layout.read_layer(32, 0)
    region = pwell_block.interacting(nwell)
    return {"deck": edge_pairs(region.separation(nbulay, 2.2, metric=davinci.euclidean)),
            "transparent": edge_pairs(region.separation(nbulay, 2.2, davinci.transparent, metric=davinci.euclidean))}


def nw_b1_second_term(layout):
    """NW.b1: ``pwell_block.interacting(nwell).sep(nwell, 1.8, without_touching_edges)``."""
    nwell, pwell_block = layout.read_layer(31, 0), layout.read_layer(46, 21)
    region = pwell_block.interacting(nwell)
    return {"deck": edge_pairs(region.separation(nwell, 1.8, davinci.without_touching_edges)),
            "subjects": polygons(region)}


def angle45(layout):
    """topmetal2_drw_Angle45: ``layer.not(circles).edges.without_angle(0/45/90, absolute)``."""
    tm2 = layout.read_layer(134, 0)
    # get_circle: the chain before the >= 16-vertex selection is already empty on the scene (asserted)
    circles = tm2.area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1)
    assert circles.size == 0
    invalid = (tm2 - circles).to_edges().without_angle(0, True).without_angle(45, True).without_angle(90, True)
    return {"deck": edges(invalid)}


def global_metal1_density(layout):
    """M1.j / M1.k without prBoundary: ``CHIP = extent.sized(0.0)``; metal1 area / CHIP area; the chip box marks."""
    layout.read_layer(1, 0)  # the deck reads every layer it defines before it takes the extent; activ stands for them
    metal1 = (layout.read_layer(8, 0) | layout.read_layer(8, 22)) - layout.read_layer(8, 24)
    chip = layout.extent.to_polygon_set().sized(0.0)
    ratio = float(metal1.area().microns) / float(chip.area().microns)
    box = [int(v) for v in chip.bbox.coords_dbu]
    return {"M1.j": [box] if ratio < 0.35 else [], "M1.k": [box] if ratio > 0.6 else [],
            "ratio_percent": round(100.0 * ratio, 3)}


def gf180_m22b(layout):
    """GF180 M2.2b (wafer-space form): ``metal2.separation(wide, 0.3, euclidian, without_touching_edges)``.

    ``wide = metal2.sized(-5, 0).sized(0, -5).sized(5, 0).sized(0, 5) & metal2``, metal2 = 36/0 joined with 36/4.
    """
    metal2 = layout.read_layer(36, 0).join(layout.read_layer(36, 4))
    wide = metal2.sized(-5, 0).sized(0, -5).sized(5, 0).sized(0, 5) & metal2
    return {"deck": edge_pairs(metal2.separation(wide, 0.3, metric=davinci.euclidean, without_touching_edges=True)),
            "plain": edge_pairs(metal2.separation(wide, 0.3, metric=davinci.euclidean))}


def partner_inside_receiver(layout):
    """M2.2b's class at its smallest: ``a.separation(b, 0.3, euclidian)`` and the transparent form."""
    a, b = layout.read_layer(3, 0), layout.read_layer(4, 0)
    return {"deck": edge_pairs(a.separation(b, 0.3, metric=davinci.euclidean)),
            "transparent": edge_pairs(a.separation(b, 0.3, davinci.transparent, metric=davinci.euclidean))}


def two_layer_separation(layout):
    """``a.separation(b, 0.22)`` (the default euclidean metric, shielded) and the transparent form."""
    a, b = layout.read_layer(3, 0), layout.read_layer(4, 0)
    return {"deck": edge_pairs(a.separation(b, 0.22)), "transparent": edge_pairs(a.separation(b, 0.22, davinci.transparent))}


def gf180_co6a_width(layout):
    """GF180 CO.6a's width step: ``cond = metal1.width(0.34.um + 1.dbu)``, its first and second edges."""
    metal1 = layout.read_layer(34, 0).join(layout.read_layer(34, 4))
    cond = metal1.width(0.34 + 0.001)
    return {"deck": edge_pairs(cond), "first": edges(cond.first_edges()), "second": edges(cond.second_edges())}


DAVINCI_OF = {
    "a2_m1e_flat": lambda ly: wide_line_separation(ly, (8, 0), 0.3, 0.22, 1.0),
    "a2_m1e_hier": lambda ly: wide_line_separation(ly, (8, 0), 0.3, 0.22, 1.0),
    "a2_m1e_deep_split": lambda ly: wide_line_separation(ly, (8, 0), 0.3, 0.22, 1.0),
    "a2_m2f_flat": lambda ly: wide_line_separation(ly, (10, 0), 10.0, 0.6, 10.0),
    "a2_tm2br_flat": tm2_br,
    "b_nbld": nbl_d_second_term,
    "c_nwb1": nw_b1_second_term,
    "d_angle45": angle45,
    "e1_density_unread_layer": global_metal1_density,
    "e2_density_origin": global_metal1_density,
    "f_m22b_corner": gf180_m22b,
    "g_co6a_width": gf180_co6a_width,
    "b_nbld_identical": nbl_d_second_term,
    "b_nbld_plain": nbl_d_plain,
    "c_nwb1_no_strips": nw_b1_second_term,
    "c_nwb1_short": nw_b1_second_term,
    "a2_m1e_halves_in_cells": lambda ly: wide_line_separation(ly, (8, 0), 0.3, 0.22, 1.0),
    "d_angle45_corner_outside": angle45,
    "d_angle45_corner_on_edge": angle45,
    "e3_density_text": global_metal1_density,
    "i_sep_same_shape": two_layer_separation,
    "i_sep_same_shape_cap": two_layer_separation,
    "j_width_partial": gf180_co6a_width,
    "f_m22b_minimal": partner_inside_receiver,
    "f_m22b_gap_290nm": gf180_m22b,
    "g_co6a_mirrored": gf180_co6a_width,
}
for _name, (_rule, _layer, _w, _v, _l, _bars) in A2_VARIANTS.items():  # loop-ok: fixture
    DAVINCI_OF[_name] = (lambda layer, w, v, run: lambda ly: wide_line_separation(ly, layer, w, v, run))(
        _layer, _w, _v, _l)

# ----------------------------------------------------------------------------------------------------------------
# Each scene's record: the class, the deck rule, the KLayout keyword, both engines' expressions, where the shapes
# come from, and what KLayout's OWN documentation of the keyword expects (the owner, 07 Dec 2026: compare KLayout
# against its documentation too). Quotes: the %DRC% blocks of the KLayout 0.30.14 sources,
# src/drc/drc/built-in-macros/<file>:<line> (collected in KLAYOUT_DOC_CONTRACTS.md of the review).
# ----------------------------------------------------------------------------------------------------------------

# DOC_ADVERSE (the supervisor, 07 Dec 2026): KLayout matches its documentation, the documentation itself calls the
# outcome an adverse effect and names the option (``transparent``) under which KLayout answers as Davinci does.
DOC_VERDICTS = ("AGREE", "DAVINCI_VS_DOC", "KLAYOUT_VS_DOC", "BOTH_VS_DOC", "DOC_SILENT", "DOC_ADVERSE")

DOC_SEPARATION = ("_drc_layer.rb:4059 (separation): \"This method performs a two-layer spacing check. [...] Locations "
                  "where edges of the layer are closer than the specified distance to the other layer are reported "
                  "as edge pair error markers. [...] As for the other DRC methods, merged semantics applies.\"")
DOC_SHIELDED = ("_drc_layer.rb:3811 (shielded): \"'shielding' is a concept where an internal or external distance is "
                "measured only if the opposite edge is not blocked by other edges between. [...] Shielding is also "
                "effective at zero distance which has an adverse effect: Consider a case, where one layer A is a "
                "subset of another layer B. If you try to check the distance between features of B vs. A, you cannot "
                "use shielding, because B features which are identical to A features will shield those entirely. "
                "Shielding is enabled by default, but can be switched off with the \"transparent\" option.\"")
DOC_DEEP = ("_drc_engine.rb:1197 (deep): \"Hierarchical mode has some more implications, like \"merged_semantics\" "
            "being implied always.\" _drc_engine.rb:1285 (max_vertex_count): \"In deep mode, polygons with more than "
            "the given number of vertexes will be split into smaller chunks to optimize performance [...] The default "
            "threshold is 16 vertexes.\"")
OWNER_PRINCIPLE = (" The owner's principle (07 Dec 2026: a separation is between two different shapes) is met: the "
                   "pair's two edges belong to two different shapes.")

A2_DOC_FLAT = {
    "quote": DOC_SEPARATION + " " + DOC_SHIELDED,
    "expectation": "0 pairs under the default shielding: the wide layer is a subset of the metal, and its twin of the "
                   "subject's own edge lies at zero distance, which the documentation says shields the pair entirely "
                   "-- an effect it calls ADVERSE, naming 'transparent' for such checks (2 pairs, Davinci's answer). "
                   "KLayout matches its documentation." + OWNER_PRINCIPLE,
    "verdict": "DOC_ADVERSE",
}
A2_DOC_DEEP = {
    "quote": DOC_SEPARATION + " " + DOC_SHIELDED + " " + DOC_DEEP,
    "expectation": "0 pairs in every mode: the twin edge shields at zero distance (the documented adverse effect; "
                   "'transparent' gives Davinci's 2 pairs), merged semantics holds in deep mode too, and the deep-mode "
                   "split is a performance device, not a change of the answer. KLayout flat matches (DOC_ADVERSE); "
                   "KLayout DEEP (1 pair: the split cuts the twin edge -- the pair the owner judged a true violation "
                   "on FMD_QNC_07a) contradicts its documentation." + OWNER_PRINCIPLE,
    "verdict": "KLAYOUT_VS_DOC",
}


def _wide_case(rule, layer, width, value, length, source="hand-made", doc=None):
    """The record of a wide-line separation scene (M1.e, Mn.e, Mn.f): metal against its own wide part."""
    lnum, dnum = layer
    return {
        "class": "A2", "rule": rule, "deck": "ihp", "command": "separation", "source": source,
        "expression_klayout": (
            f"metal = input({lnum}, {dnum}); wide = metal.sized(-0.5 * {width}.um).sized(0.5 * {width}.um); "
            f"metal.sep(wide, {value}.um, projection_limits({length}.um + 0.001.um, nil)).output(\"deck\", \"d\"); "
            f"metal.sep(wide, {value}.um, projection_limits({length}.um + 0.001.um, nil), transparent)"
            f".output(\"transparent\", \"t\")"),
        "expression_davinci": (
            f"metal = layout.read_layer({lnum}, {dnum}); wide = metal.sized({-0.5 * width}).sized({0.5 * width}); "
            f"metal.separation(wide, {value}, davinci.projection_limits({length} + 0.001, None)) "
            f"[and the same with davinci.transparent]"),
        "doc": doc or A2_DOC_FLAT,
    }


FMD07A = {"layout": "TO_Apr2025/FMD_QNC_07a_20dBm_Psat_two_way_power_amp_180GHz.gds", "top": "FMD_QNC_07a_2way_PA",
          "cycle": "cycle-15", "marker_um": [525.03, 593.22], "side": "K", "window_um": 40, "clipped": True,
          "note": "clipped with its hierarchy (metal1 only), then shrunk shape by shape while KLayout flat 0 / deep 1 "
                  "held; moved by (-500.000, -580.000) um"}
OPENTESTCHIP = {"layout": "TO_Sep2025/FMD_QNC_OpenTestChip_R1.gds", "top": "MINI (the triage's twin cut-out)",
                "cycle": "cycle-15", "marker_um": [5007.861, -4153.385], "side": "K", "window_um": 40, "clipped": False,
                "note": "the pwell_block / nwell shapes around the KLayout-only triangle; moved by (-5000.000, "
                        "+4150.000) um, the far strips dropped"}

CASES = {
    "a2_m1e_flat": _wide_case("M1.e", (8, 0), 0.3, 0.22, 1.0),
    "a2_m1e_hier": _wide_case("M1.e", (8, 0), 0.3, 0.22, 1.0, source=FMD07A, doc=A2_DOC_DEEP),
    "a2_m1e_deep_split": _wide_case("M1.e", (8, 0), 0.3, 0.22, 1.0, source=dict(FMD07A, note=FMD07A["note"]
                                    + "; the two cells' shapes put in one cell"), doc=A2_DOC_DEEP),
    "a2_m2f_flat": _wide_case("M2.f", (10, 0), 10.0, 0.6, 10.0),
    "a2_tm2br_flat": {
        "class": "A2", "rule": "TM2.bR", "deck": "ihp", "command": "separation", "source": "hand-made",
        "expression_klayout": (
            "topmetal2_drw = input(134, 0); ind_drw = input(27, 0); tm2_br_l1 = topmetal2_drw.not(ind_drw); "
            "tm2_br_l2 = tm2_br_l1.sized(-0.5 * 5.0.um).sized(0.5 * 5.0.um); "
            "topmetal2_drw.sep(tm2_br_l2, 5.0.um, projection_limits(50.0.um + 0.001.um, nil)).output(\"deck\", \"d\"); "
            "topmetal2_drw.sep(tm2_br_l2, 5.0.um, projection_limits(50.0.um + 0.001.um, nil), transparent)"
            ".output(\"transparent\", \"t\")"),
        "expression_davinci": (
            "tm2 = layout.read_layer(134, 0); wide = (tm2 - layout.read_layer(27, 0)).sized(-2.5).sized(2.5); "
            "tm2.separation(wide, 5.0, davinci.projection_limits(50.0 + 0.001, None)) [and with davinci.transparent]"),
        "doc": A2_DOC_FLAT,
    },
    "b_nbld": {
        "class": "NBL.d", "rule": "NBL.d", "deck": "ihp", "command": "separation", "source": "hand-made",
        "expression_klayout": (
            "nwell_drw = input(31, 0); pwell_block = input(46, 21); nbuLay_gen_nbulay = input(32, 0); "
            "nbl_d_pwl = pwell_block.interacting(nwell_drw); "
            "nbl_d_pwl.sep(nbuLay_gen_nbulay, 2.2.um, euclidian, without_touching_edges).output(\"deck\", \"d\"); "
            "nbl_d_pwl.sep(nbuLay_gen_nbulay, 2.2.um, euclidian, without_touching_edges, transparent)"
            ".output(\"transparent\", \"t\")"),
        "expression_davinci": (
            "region = layout.read_layer(46, 21).interacting(layout.read_layer(31, 0)); "
            "region.separation(layout.read_layer(32, 0), 2.2, davinci.without_touching_edges, "
            "metric=davinci.euclidean) [and with davinci.transparent]"),
        "doc": {
            "quote": DOC_SEPARATION + " " + DOC_SHIELDED,
            "expectation": "0 pairs under the default shielding: nBuLay carries pwell_block's own boundary (pwell_block "
                           "is drawn on nBuLay), whose edge at zero distance shields the region's bottom edge from the "
                           "finger -- the documented adverse effect; 1 pair with 'transparent' (Davinci's answer). "
                           "KLayout matches its documentation." + OWNER_PRINCIPLE,
            "verdict": "DOC_ADVERSE",
        },
    },
    "c_nwb1": {
        "class": "NW.b1", "rule": "NW.b1", "deck": "ihp", "command": "separation", "source": OPENTESTCHIP,
        "expression_klayout": (
            "nwell_drw = input(31, 0); pwell_block = input(46, 21); nw_b1_pblk = pwell_block.interacting(nwell_drw); "
            "nw_b1_pblk.sep(nwell_drw, 1.8.um, without_touching_edges).output(\"deck\", \"d\"); "
            "nw_b1_pblk.output(\"subjects\", \"s\")"),
        "expression_davinci": (
            "region = layout.read_layer(46, 21).interacting(layout.read_layer(31, 0)); "
            "region.separation(layout.read_layer(31, 0), 1.8, davinci.without_touching_edges)"),
        "doc": {
            "quote": DOC_SEPARATION + " " + DOC_SHIELDED + " " + DOC_DEEP,
            "expectation": "0 pairs: under merged semantics the rectangle and the L are one pwell_block polygon that "
                           "holds the nwell; the L's top edge meets the nwell's bottom edge only corner to corner, "
                           "across the polygon's own edge at x = 6.98 um, which blocks it under shielding. Deep mode "
                           "keeps merged semantics, and its split is a performance device. KLayout deep (1 pair, the "
                           "split frees the L's top band) contradicts this; KLayout flat and Davinci agree.",
            "verdict": "KLAYOUT_VS_DOC",
        },
    },
    "d_angle45": {
        "class": "Angle45", "rule": "topmetal2_drw_Angle45", "deck": "ihp", "command": "edges",
        "source": {"layout": "TO_May2025/FMD_QNC_10_8way_PA_180G.gds", "top": "FMD_QNC_10_8way_PA_180G",
                   "cycle": "cycle-15", "marker_um": [504.885, 1229.461], "side": "D", "window_um": 1, "clipped": True,
                   "note": "the arc's edge (504.880,1229.240)-(504.890,1229.680) and the box from (504.890,1229.660), "
                           "moved to the origin and cut short"},
        "expression_klayout": (
            "layer_polys = input(134, 0); maybe_circle1 = layer_polys.with_bbox_aspect_ratio(1); "
            "maybe_circle2 = maybe_circle1.select { |polygon| polygon.num_points >= 16 }; "
            "circles = maybe_circle2.without_holes.with_area_ratio(1.270, 1.276); "
            "non_circular = layer_polys.not(circles); non_circular.edges.without_angle(0, absolute)"
            ".without_angle(45, absolute).without_angle(90, absolute).output(\"deck\", \"d\")"),
        "expression_davinci": (
            "tm2 = layout.read_layer(134, 0); circles = tm2.area_ratio(1.270, 1.276).without_holes()"
            ".bbox_aspect_ratio(1, 1); (tm2 - circles).to_edges().without_angle(0, True).without_angle(45, True)"
            ".without_angle(90, True)"),
        "doc": {
            "quote": "_drc_layer.rb:3495 (edges): \"Polygon layers are decomposed into the edges making up the "
                     "polygons. [...] Merged semantics applies, i.e. the result reflects merged polygons rather than "
                     "individual ones unless raw mode is chosen.\"",
            "expectation": "The merged polygon's edges. The box corner (10, 420) lies 0.45 dbu inside the polygon; "
                           "the documentation does not say how a merge snaps a vertex within half a dbu of an edge. "
                           "KLayout cuts the edge at the corner, (0,0)-(10,420), and since decision 309 (07 Dec 2026) "
                           "so does Davinci: its merge follows KLayout's snapping rule (merge_snap.hpp).",
            "verdict": "DOC_SILENT",
        },
    },
    "e1_density_unread_layer": {
        "class": "DENSITY", "rule": "M1.j", "deck": "ihp", "command": "extent", "source": "hand-made",
        "expression_klayout": (
            "CHIP = extent.sized(0.0); activ = input(1, 0); metal1 = input(8, 0).join(input(8, 22)).not(input(8, 24)); "
            "ratio = metal1.area / CHIP.area; CHIP.output(\"M1.j\", \"min\") if ratio < 0.35; "
            "CHIP.output(\"M1.k\", \"max\") if ratio > 0.6"),
        "expression_davinci": (
            "(the deck's reads); chip = layout.extent.to_polygon_set().sized(0.0); metal1 = (read(8, 0) | read(8, 22)) "
            "- read(8, 24); ratio = metal1.area().microns / chip.area().microns; the marker chip.bbox"),
        "doc": {
            "quote": "_drc_source.rb:318 (extent): \"Without an argument, the extent method returns a layer with the "
                     "bounding box of the top cell.\"",
            "expectation": "The top cell's bounding box, every shape counted: -5..7 x -5..5 um here -- both engines "
                           "since decision 349 (15 Dec 2026: Davinci's extent is the reference's, by probing; it "
                           "bounded only the layers read and held (0, 0) before).",
            "verdict": "AGREE",
        },
    },
}
CASES["f_m22b_corner"] = {
    "class": "M2.2b / partner inside the receiver", "rule": "M2.2b", "deck": "gf", "command": "separation",
    "source": {"layout": "gf180mcu/mpw18h1/caravel_18100003.gds.gz", "top": "OTA_2stage_macro", "cycle": "cycle-15",
               "marker_um": [400.22, 543.557], "side": "K", "window_um": 15, "clipped": False,
               "note": "metal2 shapes touching +-15 um, flattened from the cell, moved by (-400.000, -543.000) um, "
                       "then shrunk shape by shape while KLayout flat kept the pair"},
    "expression_klayout": (
        "metal2 = input(36, 0).join(input(36, 4)); "
        "wide = metal2.sized(-5.um, 0).sized(0, -5.um).sized(5.um, 0).sized(0, 5.um).and(metal2); "
        "metal2.separation(wide, 0.3.um, euclidian, without_touching_edges).output(\"deck\", \"d\"); "
        "metal2.separation(wide, 0.3.um, euclidian).output(\"plain\", \"p\")"),
    "expression_davinci": (
        "metal2 = layout.read_layer(36, 0).join(layout.read_layer(36, 4)); "
        "wide = metal2.sized(-5, 0).sized(0, -5).sized(5, 0).sized(0, 5) & metal2; "
        "metal2.separation(wide, 0.3, metric=davinci.euclidean, without_touching_edges=True) [and without it]"),
    "doc": {
        "quote": (DOC_SEPARATION + " _drc_layer.rb:3811 (euclidian): \"perform the check using Euclidian metrics "
                  "(this is the default)\". " + DOC_SHIELDED),
        "expectation": "1 pair: the slot bottom's end (0.22, 0.49) and wide's corner (0.22, 0.625) are 0.135 um "
                       "apart (< 0.3) in the euclidean metric, and no edge stands between them (the slot's side runs "
                       "along the connector, it does not cross it). KLayout reports it; Davinci does not. The owner's "
                       "principle (a separation is between two different shapes) would side with Davinci: the wide "
                       "part is a piece of the SAME merged metal2 shape, and the two edges are separated by that "
                       "shape's own material, not by space.",
        "verdict": "DAVINCI_VS_DOC",
    },
}
CASES["g_co6a_width"] = {
    "class": "CO.6a", "rule": "CO.6a", "deck": "gf", "command": "width",
    "source": {"layout": "davinci_gf180 testing/testcases/unit_golden/contact_golden.gds", "top": "(the top cell)",
               "cycle": "the deck's testcase", "marker_um": [515.742, 801.084], "side": "K", "window_um": 2.5,
               "clipped": False,
               "note": "metal1 shapes touching +-2.5 um, moved by (-515.000, -800.000) um, shrunk while KLayout flat "
                       "kept the pair"},
    "expression_klayout": ("metal1 = input(34, 0).join(input(34, 4)); cond = metal1.width(0.34.um + 1.dbu); "
                           "cond.output(\"deck\", \"d\"); cond.first_edges.output(\"first\", \"f\"); "
                           "cond.second_edges.output(\"second\", \"s\")"),
    "expression_davinci": ("metal1 = layout.read_layer(34, 0).join(layout.read_layer(34, 4)); "
                           "cond = metal1.width(0.34 + 0.001); cond.first_edges(); cond.second_edges()"),
    "doc": {
        "quote": "_drc_layer.rb:3811 (width): \"On polygon layers, the polygons on each layer are checked for "
                 "locations where their width is less than the specified value. In that case, an edge pair error "
                 "shape is generated. [...] whole_edges: With this option, the check will return all of the edges, "
                 "even if the criterion is violated only over a part of the edge\" first_edges: \"Some checks "
                 "deliver symmetric edge pairs (e.g. space, width, etc.) for which the edges are commutable. "
                 "\"first_edges\" will deliver both edges for such edge pairs.\"",
        "expectation": "Without whole_edges, each pair holds the PARTS of the two edges where the width is below "
                       "0.341 um -- including the 0.33 um location across the bars' overlap, which both engines "
                       "report. A width pair is symmetric: 'first_edges' (and 'second_edges') 'will deliver both "
                       "edges for such edge pairs' (_drc_layer.rb first_edges), so which edge an engine names first "
                       "must not matter, and first_edges = second_edges = every pair edge. Neither engine does "
                       "so: each delivers ONE edge per pair, and they name different edges first on two of the five "
                       "pairs -- which is what CO.6a's first/second-dependent line-end step then sees.",
        "verdict": "BOTH_VS_DOC",
    },
}
for _name, (_rule, _layer, _w, _v, _l, _bars) in A2_VARIANTS.items():  # loop-ok: fixture
    CASES[_name] = _wide_case(_rule, _layer, _w, _v, _l)
CASES["a2_m1e_identical_twins"]["doc"] = {
    "quote": DOC_SEPARATION + " " + DOC_SHIELDED,
    "expectation": "0 pairs: here the wide layer's shapes ARE the metal's (no stub), the very case the documentation "
                   "names: 'B features which are identical to A features will shield those entirely', an adverse "
                   "effect for which it names 'transparent'. KLayout answers 0 flat and deep, as documented; Davinci "
                   "reports the 2 pairs (the transparent answer)." + OWNER_PRINCIPLE,
    "verdict": "DOC_ADVERSE",
}
CASES["b_nbld_identical"] = dict(CASES["b_nbld"], doc=dict(CASES["b_nbld"]["doc"], expectation=(
    "0 pairs under the default shielding: nBuLay carries pwell_block's identical copy, the documented case "
    "('B features which are identical to A features will shield those entirely', an adverse effect); 1 pair with "
    "'transparent' (Davinci's answer)." + OWNER_PRINCIPLE)))
CASES["b_nbld_plain"] = dict(CASES["b_nbld"], expression_klayout=(
    "nwell_drw = input(31, 0); pwell_block = input(46, 21); nbuLay_gen_nbulay = input(32, 0); "
    "nbl_d_pwl = pwell_block.interacting(nwell_drw); "
    "nbl_d_pwl.sep(nbuLay_gen_nbulay, 2.2.um, euclidian).output(\"deck\", \"d\"); "
    "nbl_d_pwl.sep(nbuLay_gen_nbulay, 2.2.um, euclidian, transparent).output(\"transparent\", \"t\")"),
    expression_davinci=(
    "region = layout.read_layer(46, 21).interacting(layout.read_layer(31, 0)); "
    "region.separation(layout.read_layer(32, 0), 2.2, metric=davinci.euclidean) [and with davinci.transparent]"))
CASES["c_nwb1_no_strips"] = dict(CASES["c_nwb1"], doc=dict(CASES["c_nwb1"]["doc"], quote=(
    CASES["c_nwb1"]["doc"]["quote"] + " _drc_engine.rb:1351 (max_area_ratio): \"In deep mode, polygons with a "
    "bounding box to polygon area ratio bigger than the given number will be split into smaller chunks to optimize "
    "performance.\""), expectation=(
    "0 pairs (merged semantics; the polygon's own edge blocks the corner pair). The merged pwell_block has only 12 "
    "points, but its bounding box is about 3.7x its area, so KLayout deep splits it and reports the pair.")))
CASES["c_nwb1_short"] = dict(CASES["c_nwb1_no_strips"], doc=dict(
    CASES["c_nwb1_no_strips"]["doc"], verdict="AGREE", expectation=(
        "0 pairs, and all three answers agree: 12 points and a bounding box about 2.3x the area -- KLayout deep "
        "keeps the polygon whole. The CONTROL of c_nwb1 / c_nwb1_no_strips.")))
CASES["f_m22b_gap_290nm"] = dict(CASES["f_m22b_corner"], doc=dict(CASES["f_m22b_corner"]["doc"], expectation=(
    "1 pair: the corner distance is 0.29 um (< 0.3). KLayout reports it; Davinci does not (the same shape).")))
CASES["g_co6a_mirrored"] = dict(CASES["g_co6a_width"], doc=dict(CASES["g_co6a_width"]["doc"], expectation=(
    "As g_co6a_width (mirrored in x): first_edges should deliver both edges of every width pair; which edge each "
    "engine names first is recorded.")))
CASES["a2_m1e_halves_in_cells"] = _wide_case("M1.e", (8, 0), 0.3, 0.22, 1.0)
CASES["d_angle45_corner_outside"] = dict(CASES["d_angle45"], source="hand-made", doc=dict(
    CASES["d_angle45"]["doc"], expectation=(
        "The box corner (9, 420) lies 0.545 dbu OUTSIDE the polygon: the exact union leaves the edge at the off-grid "
        "point (9.545, 420), which an integer merge must snap; the documentation does not say how. Both engines "
        "snap to (10, 420): a CONTROL of d_angle45 (the engines agree when the corner is outside).")))
CASES["d_angle45_corner_on_edge"] = dict(CASES["d_angle45"], source="hand-made", doc=dict(
    CASES["d_angle45"]["doc"], verdict="AGREE", expectation=(
        "The box corner (9, 396) lies exactly ON the edge and the box's side x = 9 runs outside the polygon above "
        "it: the union leaves the edge at (9, 396) exactly, (0,0)-(9,396) -- both engines' answer; no snapping. "
        "The CONTROL of d_angle45.")))
CASES["e3_density_text"] = dict(CASES["e1_density_unread_layer"], doc=dict(
    CASES["e1_density_unread_layer"]["doc"], expectation=(
        "The top cell's bounding box, a text on an unread layer counted as its point (KLayout's cell box counts "
        "texts) -- both engines since decision 349.")))
CASES["f_m22b_minimal"] = {
    "class": "M2.2b / partner inside the receiver", "rule": "M2.2b", "deck": "-", "command": "separation",
    "source": "hand-made (the supervisor's probe, 07 Dec 2026)",
    "expression_klayout": ("a = input(3, 0); b = input(4, 0); a.separation(b, 0.3.um, euclidian).output(\"deck\", \"d\"); "
                           "a.separation(b, 0.3.um, euclidian, transparent).output(\"transparent\", \"t\")"),
    "expression_davinci": ("a = layout.read_layer(3, 0); b = layout.read_layer(4, 0); "
                           "a.separation(b, 0.3, metric=davinci.euclidean) [and with davinci.transparent]"),
    "doc": dict(CASES["f_m22b_corner"]["doc"], expectation=(
        "By the letter, 1 pair: the end of a's bottom bar's top edge (1.0, 0.2) and b's corner (1.0, 0.335) are "
        "0.135 um apart (< 0.3), euclidean. But b lies INSIDE a's merged shape (a holds the same box, joined by a "
        "bar): the two edges are separated by a's own material, not by space -- the owner decides. KLayout reports "
        "the pair (shielded and transparent); Davinci does not.")),
}
CASES["i_sep_same_shape"] = {
    "class": "separation within one shape", "rule": "NBL.c (form)", "deck": "-", "command": "separation",
    "source": "hand-made (the owner's example, 07 Dec 2026)",
    "expression_klayout": ("a = input(3, 0); b = input(4, 0); a.separation(b, 0.22.um).output(\"deck\", \"d\"); "
                           "a.separation(b, 0.22.um, transparent).output(\"transparent\", \"t\")"),
    "expression_davinci": ("a = layout.read_layer(3, 0); b = layout.read_layer(4, 0); a.separation(b, 0.22) "
                           "[and with davinci.transparent]"),
    "doc": {
        "quote": DOC_SEPARATION + " " + DOC_SHIELDED,
        "expectation": "0 pairs in either form: a 'two-layer spacing check' is, in the owner's reading of it (07 Dec "
                       "2026), between two different shapes -- 'If klayout highlights such example, then klayout is "
                       "wrong against its own documentation'. Shielded, both engines give 0 (the identical copy "
                       "shields); TRANSPARENT, KLayout pairs the U's two slot sides, one shape with itself; Davinci "
                       "gives 0.",
        "verdict": "KLAYOUT_VS_DOC",
    },
}
CASES["i_sep_same_shape_cap"] = dict(CASES["i_sep_same_shape"], doc=dict(CASES["i_sep_same_shape"]["doc"], expectation=(
    "As i_sep_same_shape, the copy merged with a cap (the polygons differ, the slot's sides are still the U's own "
    "boundary): no pair. Shielded both give 0; transparent, KLayout pairs the slot sides, Davinci gives 0.")))
CASES["j_width_partial"] = dict(CASES["g_co6a_width"], source="hand-made", doc=dict(
    CASES["g_co6a_width"]["doc"], expectation=(
        "Without whole_edges, the pair is the PARTS of the neck's two edges where the width (0.3 um) is below "
        "0.341 um: (2,1.15)-(4,1.15) against (4,0.85)-(2,0.85) -- both engines give exactly that; first_edges "
        "should deliver both edges, and each engine gives one, KLayout the top, Davinci the bottom.")))
# KLayout 0.30.9 -- the reference since 15 Dec 2026 -- answers as Davinci does on these scenes (flat and deep: no
# pair); KLayout 0.30.14, on which they were cut, reported one. The records were re-run on 0.30.9 that day.
_K09_AGREES = {
    "c_nwb1": ("AGREE", " KLayout 0.30.9, flat and deep, gives 0 pairs too (0.30.14's deep mode gave 1)."),
    "c_nwb1_no_strips": ("AGREE", " KLayout 0.30.9, flat and deep, gives 0 pairs too (0.30.14's deep mode gave 1)."),
    "f_m22b_corner": ("BOTH_VS_DOC", " KLayout 0.30.9, flat and deep, reports no pair either (0.30.14 reported it)."),
    "f_m22b_gap_290nm": ("BOTH_VS_DOC", " KLayout 0.30.9, flat and deep, reports no pair either (0.30.14 reported it)."),
}
for _name, (_verdict, _note) in _K09_AGREES.items():  # loop-ok: four scenes
    CASES[_name] = dict(CASES[_name], doc=dict(CASES[_name]["doc"], verdict=_verdict,
                                               expectation=CASES[_name]["doc"]["expectation"] + _note))
# ... and on the deck's (shielded) form of this one; its `transparent` form still reports the pair, Davinci's does not.
CASES["f_m22b_minimal"] = dict(CASES["f_m22b_minimal"], doc=dict(CASES["f_m22b_minimal"]["doc"], expectation=(
    CASES["f_m22b_minimal"]["doc"]["expectation"] + " KLayout 0.30.9 reports no pair on the deck's (shielded) form "
    "(0.30.14 reported it); its transparent form still reports the pair, Davinci's does not.")))

# Scenes where the engines are expected to AGREE (controls, and where KLayout 0.30.9 agrees); every other scene must
# differ.
AGREE = {"c_nwb1_short", "d_angle45", "d_angle45_corner_outside", "d_angle45_corner_on_edge",
         "e1_density_unread_layer", "e2_density_origin", "e3_density_text"} | set(_K09_AGREES)
CASES["e2_density_origin"] = dict(CASES["e1_density_unread_layer"], doc={
    "quote": CASES["e1_density_unread_layer"]["doc"]["quote"],
    "expectation": "The top cell's bounding box, 10..20 um here -- both engines since decision 349 (Davinci's "
                   "extent held (0, 0) and was 0..20 um before).",
    "verdict": "AGREE",
})

# ----------------------------------------------------------------------------------------------------------------
# Davinci's answers (2d920353), exact
# ----------------------------------------------------------------------------------------------------------------

# Each class's Davinci answer, exactly. Edge pairs are (first edge, second edge) as the engine returns them, a
# polygon its points as stored; KLayout's answers are in the stored records.
M1E_GAP = [[0, 3000, 20000, 3000, 20000, 3190, 0, 3190], [20000, 3190, 0, 3190, 0, 3000, 20000, 3000]]
# FMD_QNC_07a's gap both ways: the box's top (metal1) against the plate's tilted edge (wide), and back
FMD07A_GAP = [[17685, 13130, 32375, 13130, 32380, 13315, 17690, 13320],
              [32380, 13315, 17690, 13320, 17685, 13130, 32375, 13130]]
MNE_GAP = [[0, 1000, 20000, 1000, 20000, 1200, 0, 1200], [20000, 1200, 0, 1200, 0, 1000, 20000, 1000]]
MNF_GAP = [[0, 12000, 30000, 12000, 30000, 12500, 0, 12500], [30000, 12500, 0, 12500, 0, 12000, 30000, 12000]]


def _both(pairs):
    """The deck's answer and the transparent one, the same pairs."""
    return {"deck": pairs, "transparent": pairs}


DAVINCI = {
    "a2_m1e_flat": {"deck": M1E_GAP, "transparent": M1E_GAP},
    "a2_m1e_hier": {"deck": FMD07A_GAP, "transparent": FMD07A_GAP},
    "a2_m1e_deep_split": {"deck": FMD07A_GAP, "transparent": FMD07A_GAP},
    "a2_m1e_gap_50nm": _both([[0, 3000, 20000, 3000, 20000, 3050, 0, 3050], [20000, 3050, 0, 3050, 0, 3000, 20000, 3000]]),
    # the euclidean disk reaches 111 dbu past the overlap at both ends
    "a2_m1e_overlap_5um": _both([[14889, 3000, 20000, 3000, 20111, 3190, 15000, 3190],
                                 [20111, 3190, 15000, 3190, 14889, 3000, 20000, 3000]]),
    "a2_m1e_identical_twins": _both(M1E_GAP),
    "a2_m2e_flat": _both(MNE_GAP), "a2_m3e_flat": _both(MNE_GAP), "a2_m4e_flat": _both(MNE_GAP),
    "a2_m5e_flat": _both(MNE_GAP),
    "a2_m3f_flat": _both(MNF_GAP), "a2_m4f_flat": _both(MNF_GAP), "a2_m5f_flat": _both(MNF_GAP),
    # no pair: the slot's bottom and wide's corner belong to one merged metal2 shape
    "f_m22b_corner": {"deck": [], "plain": []},
    "f_m22b_gap_290nm": {"deck": [], "plain": []},
    "f_m22b_minimal": {"deck": [], "transparent": []},
    "b_nbld_identical": _both([[10000, 0, 0, 0, 0, -1650, 10000, -1650]]),
    "b_nbld_plain": _both([[10000, 0, 0, 0, 0, -1650, 10000, -1650]]),
    "c_nwb1_no_strips": {"deck": [], "subjects": [[
        [14510, -47570], [8560, -47570], [8560, -5570], [6980, -5570], [6980, -5700], [-81020, -5700],
        [-81020, 10245], [6980, 10245], [6980, -3570], [10560, -3570], [10560, -45570], [14510, -45570]]]},
    "a2_m1e_halves_in_cells": _both(M1E_GAP),
    "d_angle45_corner_outside": {"deck": [[-35, -440, 0, 0], [0, 0, 10, 420]]},
    "d_angle45_corner_on_edge": {"deck": [[-35, -440, 0, 0], [0, 0, 9, 396]]},
    # the text 20 um away is on no layer the run read: the extent stays the shapes'; KLayout's reaches x = 20 um
    # the extent is the top cell's box, the text on the unread 63/63 counted as its point (decision 349)
    "e3_density_text": {"M1.j": [[-5000, -5000, 20000, 5000]], "M1.k": [], "ratio_percent": 1.6},
    # no pair across the U's own slot, shielded or transparent (KLayout pairs it transparent)
    "i_sep_same_shape": {"deck": [], "transparent": []},
    "i_sep_same_shape_cap": {"deck": [], "transparent": []},
    # the neck's partial edges, as KLayout, the top edge first as KLayout (decision 349: the scanner's pick)
    "j_width_partial": {"deck": [[2000, 1150, 4000, 1150, 4000, 850, 2000, 850]], "first": [[2000, 1150, 4000, 1150]],
                        "second": [[4000, 850, 2000, 850]]},
    "c_nwb1_short": {"deck": [], "subjects": [[
        [14510, -17570], [8560, -17570], [8560, -5570], [6980, -5570], [6980, -5700], [-5000, -5700],
        [-5000, 10245], [6980, 10245], [6980, -3570], [10560, -3570], [10560, -15570], [14510, -15570]]]},
    # the mirrored Z: every pair split as KLayout splits it, flat and deep (decision 349: the scanner's pick)
    "g_co6a_mirrored": {
        "deck": [[-1367, 1219, -817, 1219, -667, 919, -1367, 919], [-950, 1219, -817, 1219, -534, 1029, -667, 1029],
                 [-817, 1219, -817, 1249, -667, 1029, -667, 919], [-817, 1249, -581, 1249, -667, 919, -903, 919],
                 [-817, 1249, -157, 1249, -157, 1029, -667, 1029]],
        "first": [[-1367, 1219, -817, 1219], [-950, 1219, -817, 1219], [-817, 1219, -817, 1249],
                  [-817, 1249, -581, 1249], [-817, 1249, -157, 1249]],
        "second": [[-667, 919, -1367, 919], [-667, 919, -903, 919], [-667, 1029, -667, 919], [-534, 1029, -667, 1029],
                   [-157, 1029, -667, 1029]]},
    # the same five width pairs as KLayout, each split as KLayout splits it, flat and deep (decision 349)
    "g_co6a_width": {
        "deck": [[581, 1249, 817, 1249, 903, 919, 667, 919], [667, 919, 667, 1029, 817, 1249, 817, 1219],
                 [667, 1029, 157, 1029, 157, 1249, 817, 1249], [667, 1029, 534, 1029, 817, 1219, 950, 1219],
                 [817, 1219, 1367, 1219, 1367, 919, 667, 919]],
        "first": [[581, 1249, 817, 1249], [667, 919, 667, 1029], [667, 1029, 157, 1029], [667, 1029, 534, 1029],
                  [817, 1219, 1367, 1219]],
        "second": [[157, 1249, 817, 1249], [817, 1219, 950, 1219], [817, 1249, 817, 1219], [903, 919, 667, 919],
                   [1367, 919, 667, 919]]},
    "a2_m2f_flat": {"deck": [[0, 12000, 30000, 12000, 30000, 12500, 0, 12500],
                             [30000, 12500, 0, 12500, 0, 12000, 30000, 12000]],
                    "transparent": [[0, 12000, 30000, 12000, 30000, 12500, 0, 12500],
                                    [30000, 12500, 0, 12500, 0, 12000, 30000, 12000]]},
    "a2_tm2br_flat": {"deck": [[0, 6000, 60000, 6000, 60000, 10000, 0, 10000],
                               [60000, 10000, 0, 10000, 0, 6000, 60000, 6000]],
                      "transparent": [[0, 6000, 60000, 6000, 60000, 10000, 0, 10000],
                                      [60000, 10000, 0, 10000, 0, 6000, 60000, 6000]]},
    # the region's bottom edge against the finger's top, 1.65 um: the twin edge on nBuLay does not hide it
    "b_nbld": {"deck": [[10000, 0, 0, 0, 0, -1650, 10000, -1650]],
               "transparent": [[10000, 0, 0, 0, 0, -1650, 10000, -1650]]},
    # one merged subject (28 points), no pair: the nwell lies inside it
    "c_nwb1": {"deck": [],
               "subjects": [[[14510, -47570], [8560, -47570], [8560, -5570], [6980, -5570], [6980, -5700],
                             [-8520, -5700], [-8520, -205700], [-10520, -205700], [-10520, -5700], [-14520, -5700],
                             [-14520, -205700], [-16520, -205700], [-16520, -5700], [-20520, -5700],
                             [-20520, -205700], [-22520, -205700], [-22520, -5700], [-26520, -5700],
                             [-26520, -205700], [-28520, -205700], [-28520, -5700], [-81020, -5700], [-81020, 10245],
                             [6980, 10245], [6980, -3570], [10560, -3570], [10560, -45570], [14510, -45570]]]},
    # the near-vertical edge cut at the box corner (10, 420), as KLayout's (decision 309: the merge snaps a vertex
    # within half a dbu of an edge onto the edge; test_merge_snap.py)
    "d_angle45": {"deck": [[-35, -440, 0, 0], [0, 0, 10, 420]]},
    # the extent is the top cell's box over every layer (decision 349): the unread 300/0 shape counts, to x = 7 um
    "e1_density_unread_layer": {"M1.j": [[-5000, -5000, 7000, 5000]], "M1.k": [], "ratio_percent": 3.333},
    # the top cell's box, the shapes' 10..20 um; the origin is not part of it
    "e2_density_origin": {"M1.j": [[10000, 10000, 20000, 20000]], "M1.k": [], "ratio_percent": 4.0},
}


@pytest.mark.parametrize("name", sorted(SCENES))
def test_davinci_answer(scene, name):
    got = DAVINCI_OF[name](scene(name))
    assert got == DAVINCI[name], shown(name, got)


@pytest.mark.parametrize("name", sorted(SCENES))
def test_the_stored_record_is_this_scene(name):
    """The record's scene, expressions, documentation verdict and Davinci answer are this module's."""
    record = record_of(name)
    assert record["davinci"]["outputs"] == DAVINCI[name], shown(name, DAVINCI[name])
    assert record["doc"]["verdict"] in DOC_VERDICTS


@pytest.mark.parametrize("name", sorted(SCENES))
def test_the_engines_differ_on_the_scene(name):
    """KLayout's stored answer (flat or deep) differs from Davinci's on every scene but the controls (AGREE)."""
    record = record_of(name)
    modes = record["klayout"]["modes"]
    keys = DAVINCI[name].keys() & modes["flat"].keys()
    differs = [mode for mode in ("flat", "deep")  # loop-ok: fixed
               if any(_comparable(modes[mode][k]) != _comparable(DAVINCI[name][k]) for k in keys)]
    if name in AGREE:
        assert not differs, shown(name, DAVINCI[name])
    else:
        assert differs, shown(name, DAVINCI[name])


def _comparable(value):
    """Polygons as point sets (the engines start a ring at different points); edge pairs keep their order (which
    edge is first is part of the answer: ``first_edges`` reads it)."""
    if isinstance(value, list) and value and isinstance(value[0], list) and value[0] and isinstance(value[0][0], list):
        return sorted(sorted(tuple(point) for point in ring) for ring in value)
    return value
