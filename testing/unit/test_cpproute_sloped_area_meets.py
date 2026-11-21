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
"""``not_outside`` / ``outside`` against SLOPED partners, held to KLayout.

THE RULE IS THE REFERENCE'S, NOT THE EXACT ONE. KLayout 0.30.9 decides
the two commands on its edge sweep after moving every edge onto the
integer grid, so where a sloped partner crosses a receiver off the grid
its answer is not "any real overlap shares area":

- a receiver box whose exact overlap with the partner is a sliver under a
  dbu^2 (the crossings round onto one side or a corner) is OUTSIDE;
- a 0.5 dbu^2 triangle left by the rounded crossings is outside too when
  the partner's edge is also bent through the box's corner (its pixel
  holds the corner);
- a zero-width spike of the partner inside the box (two crossings rounded
  to one point) is NOT outside: the sweep sees the partner open there;
- a real 1.5 dbu^2 triangle of overlap stays (the C++ route's clip used to
  drop it: Clipper2 discards a three-vertex answer with two vertices a unit
  apart);
- a horizontal partner edge and its opposite twin inside a receiver (a
  zero-width spike) cancel however the grid cuts them;
- a receiver that touches itself at a vertex (two boxes meeting at a
  corner merge into one such ring) shares nothing with a partner that
  leaves that vertex into one of its two EMPTY quadrants;
- a receiver the moves cleared stays outside even where an original
  partner edge still runs through the receiver's inner probe point (a
  45-degree edge along a unit box's diagonal, pulled onto two of its
  sides).

``_TWIN`` is a sloped layout (diamonds, random star polygons, a keyholed
frame, a 1-dbu sliver box) whose partner is already merged, so both tools
read the same geometry; ``_KLAYOUT_NOT_OUTSIDE`` is KLayout 0.30.9's answer
on it, the same in deep and in flat mode -- the boxes of the receiver's
merged polygons it keeps (115 of 334; ``outside`` is the rest).
``TestRandomSlopedPartners`` holds the route to KLayout LIVE on random
sloped partners: lattices of lone boxes, and of rectilinear receivers (L,
T and U shapes, frames with a hole, boxes touching at a corner).
``TestHandTwins`` holds the smallest cases of the last two rules above.

``TestRawPartner`` records where the C++ route still parts from KLayout:
a partner whose own polygons overlap.
"""

import random

import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci.settings import settings

pytestmark = pytest.mark.host

#: The partner (layer 2/0): merged polygons, one ring each (keyholed where
#: a polygon has a hole), as the file holds them.
_B_RINGS = [
    [(50, 0), (0, 50), (50, 100), (100, 50)],
    [(100243, 172), (100214, 201), (100243, 211), (100265, 206), (100281, 210), (100306, 190), (100325, 180),
     (100291, 190)],
    [(100213, 99), (100224, 148), (100222, 156), (100225, 160), (100225, 160), (100227, 160), (100227, 162),
     (100225, 160), (100225, 160), (100194, 155), (100202, 131), (100188, 157), (100212, 209), (100197, 164),
     (100244, 163), (100227, 160), (100224, 148), (100229, 129)],
    [(100272, 61), (100288, 105), (100241, 104), (100260, 141), (100282, 141), (100312, 134), (100287, 79)],
    [(100053, 96), (100066, 124), (100107, 162), (100135, 152), (100065, 100)],
    [(100158, 198), (100105, 260), (100150, 278), (100136, 242)],
    [(100145, 169), (100086, 187), (100100, 206), (100103, 206), (100089, 236), (100113, 244)],
    [(100220, 222), (100255, 262), (100268, 230), (100274, 223)],
    [(100272, 3), (100283, 52), (100289, 52)],
    [(100296, -49), (100286, -39), (100238, -4), (100239, 4), (100266, 14)],
    [(200061, 40), (200010, 62), (199986, 86), (200031, 57), (200040, 60), (200069, 76)],
    [(200322, 205), (200259, 228), (200314, 284), (200353, 236)],
    [(200160, 113), (200174, 133), (200183, 146), (200183, 149), (200179, 150), (200178, 153), (200169, 158),
     (200166, 158), (200152, 133), (200141, 150), (200152, 160), (200150, 160), (200114, 163), (200149, 186),
     (200169, 230), (200173, 213), (200206, 231), (200206, 239), (200176, 273), (200241, 282), (200248, 218),
     (200223, 223), (200206, 220), (200173, 213), (200180, 184), (200182, 186), (200180, 182), (200181, 178),
     (200186, 178), (200185, 163), (200188, 148), (200183, 150), (200183, 149), (200185, 149), (200183, 146),
     (200181, 124)],
    [(200098, 126), (200096, 160), (200092, 176), (200091, 182), (200063, 193), (200094, 230), (200110, 226)],
    [(200030, 108), (200002, 181), (200005, 193), (199996, 202), (199987, 204), (200005, 232), (200001, 235),
     (200033, 278), (200045, 261), (200026, 214), (200007, 230), (200016, 201), (200029, 185), (200034, 172),
     (200037, 134)],
    [(300050, 50), (300050, 60), (300060, 60), (300240, 60), (300240, 193), (300224, 181), (300219, 195),
     (300231, 215), (300239, 211), (300240, 211), (300240, 240), (300060, 240), (300060, 124), (300064, 102),
     (300060, 103), (300060, 60), (300050, 60), (300050, 105), (300014, 112), (300002, 155), (300049, 183),
     (300050, 178), (300050, 250), (300250, 250), (300250, 215), (300282, 226), (300250, 201), (300250, 50)],
    [(300121, 142), (300074, 169), (300084, 172), (300125, 154)],
    [(300240, 301), (300237, 302), (300199, 326)],
    [(400166, 8), (400141, 30), (400151, 50), (400050, 50), (400050, 60), (400060, 60), (400156, 60),
     (400160, 68), (400176, 60), (400240, 60), (400240, 101), (400233, 82), (400240, 128), (400240, 159),
     (400225, 175), (400240, 204), (400240, 240), (400086, 240), (400124, 204), (400084, 234), (400060, 219),
     (400060, 60), (400050, 60), (400050, 212), (400043, 208), (400048, 256), (400030, 254), (400027, 294),
     (400014, 288), (400051, 324), (400047, 303), (400054, 296), (400045, 294), (400049, 271), (400051, 289),
     (400079, 250), (400175, 250), (400158, 271), (400164, 333), (400182, 261), (400182, 250), (400250, 250),
     (400250, 202), (400279, 190), (400287, 157), (400290, 150), (400291, 120), (400283, 113), (400250, 148),
     (400250, 122), (400256, 118), (400278, 97), (400250, 111), (400250, 50), (400180, 50), (400181, 19)],
    [(400300, -10), (400259, -4), (400245, -5), (400249, 7), (400246, 5), (400249, 9), (400221, 16),
     (400254, 17), (400259, 26), (400263, 47), (400304, 74), (400327, 58), (400313, 34), (400273, 24),
     (400265, 18), (400290, 19)],
    [(400272, 216), (400268, 264), (400272, 280)],
    [(500000, -5), (500000, 0), (501000, 1), (502000, 1), (502000, -5)],
]

#: The receiver (layer 1/0): merged polygons, a box as (x0, y0, x1, y1).
_A_RINGS = [
    [(74, 74), (74, 80), (76, 80), (76, 90), (90, 90), (90, 76), (80, 76), (80, 74)],
    [(100291, 94), (100291, 103), (100287, 103), (100287, 110), (100294, 110), (100294, 104), (100302, 104),
     (100302, 94)],
    [(100103, 171), (100103, 172), (100108, 172), (100108, 176), (100114, 176), (100114, 183), (100116, 183),
     (100116, 176), (100117, 176), (100117, 172), (100112, 172), (100112, 171)],
    [(100248, 260), (100248, 264), (100246, 264), (100246, 272), (100256, 272), (100256, 268), (100258, 268),
     (100258, 267), (100263, 267), (100263, 265), (100258, 265), (100258, 260)],
    [(100146, 242), (100146, 243), (100143, 243), (100143, 247), (100146, 247), (100146, 248), (100155, 248),
     (100155, 242)],
    [(100086, 223), (100086, 225), (100085, 225), (100085, 224), (100079, 224), (100079, 228), (100080, 228),
     (100080, 230), (100087, 230), (100087, 226), (100096, 226), (100096, 223)],
    [(100244, 14), (100244, 21), (100242, 21), (100242, 31), (100252, 31), (100252, 34), (100257, 34),
     (100257, 26), (100253, 26), (100253, 25), (100257, 25), (100257, 22), (100253, 22), (100253, 21),
     (100248, 21), (100248, 14)],
    [(100213, 212), (100213, 213), (100210, 213), (100210, 214), (100213, 214), (100213, 222), (100220, 222),
     (100220, 216), (100228, 216), (100228, 214), (100220, 214), (100220, 212)],
    [(100086, 173), (100086, 175), (100093, 175), (100093, 181), (100101, 181), (100101, 173)],
    [(100269, 234), (100269, 236), (100259, 236), (100259, 238), (100270, 238), (100270, 236), (100274, 236),
     (100274, 234)],
    [(100072, 95), (100072, 106), (100083, 106), (100083, 100), (100089, 100), (100089, 95)],
    [(200127, 135), (200127, 146), (200131, 146), (200131, 148), (200136, 148), (200136, 141), (200132, 141),
     (200132, 135)],
    [(200052, 76), (200052, 81), (200053, 81), (200053, 86), (200064, 86), (200064, 80), (200061, 80),
     (200061, 76)],
    [(200059, 126), (200059, 128), (200058, 128), (200058, 131), (200055, 131), (200055, 139), (200050, 139),
     (200050, 143), (200060, 143), (200060, 139), (200068, 139), (200068, 135), (200071, 135), (200071, 127),
     (200063, 127), (200063, 128), (200060, 128), (200060, 126)],
    [(200262, 278), (200262, 281), (200258, 281), (200258, 282), (200262, 282), (200262, 288), (200268, 288),
     (200268, 282), (200269, 282), (200269, 281), (200268, 281), (200268, 278)],
    [(200012, 196), (200012, 201), (200022, 201), (200022, 208), (200023, 208), (200023, 196)],
    [(200232, 268), (200232, 273), (200223, 273), (200223, 275), (200232, 275), (200232, 276), (200235, 276),
     (200235, 268)],
    [(200167, 210), (200167, 220), (200172, 220), (200172, 221), (200178, 221), (200178, 212), (200177, 212),
     (200177, 210)],
    [(200192, 214), (200192, 216), (200184, 216), (200184, 225), (200192, 225), (200192, 224), (200198, 224),
     (200198, 223), (200201, 223), (200201, 214)],
    [(300121, 229), (300121, 234), (300126, 234), (300126, 232), (300128, 232), (300128, 230), (300126, 230),
     (300126, 229)],
    [(300130, 179), (300130, 188), (300136, 188), (300136, 189), (300137, 189), (300137, 179)],
    [(300054, 87), (300054, 96), (300058, 96), (300058, 92), (300065, 92), (300065, 88), (300058, 88),
     (300058, 87)],
    [(300006, 186), (300006, 193), (300004, 193), (300004, 196), (300015, 196), (300015, 191), (300017, 191),
     (300017, 187), (300015, 187), (300015, 186)],
    [(300203, 156), (300203, 159), (300198, 159), (300198, 160), (300203, 160), (300203, 161), (300213, 161),
     (300213, 156)],
    [(300142, 167), (300142, 172), (300143, 172), (300143, 181), (300151, 181), (300151, 170), (300148, 170),
     (300148, 167)],
    [(300225, 77), (300225, 80), (300228, 80), (300228, 81), (300230, 81), (300230, 80), (300235, 80),
     (300235, 77)],
    [(300200, 231), (300200, 241), (300199, 241), (300199, 250), (300209, 250), (300209, 241), (300202, 241),
     (300202, 231)],
    [(300181, 176), (300181, 177), (300180, 177), (300180, 185), (300181, 185), (300181, 187), (300183, 187),
     (300183, 185), (300187, 185), (300187, 177), (300183, 177), (300183, 176)],
    [(300265, 211), (300265, 213), (300257, 213), (300257, 222), (300267, 222), (300267, 213), (300266, 213),
     (300266, 211)],
    [(300155, 159), (300155, 162), (300154, 162), (300154, 172), (300165, 172), (300165, 162), (300159, 162),
     (300159, 159)],
    [(400287, 24), (400287, 31), (400296, 31), (400296, 27), (400302, 27), (400302, 24)],
    [(400100, 164), (400100, 171), (400091, 171), (400091, 172), (400108, 172), (400108, 164)],
    [(400105, 15), (400105, 19), (400109, 19), (400109, 23), (400112, 23), (400112, 19), (400116, 19),
     (400116, 15)],
    [(400296, 70), (400296, 80), (400298, 80), (400298, 83), (400299, 83), (400299, 80), (400304, 80),
     (400304, 79), (400307, 79), (400307, 73), (400304, 73), (400304, 70)],
    [(400250, 174), (400250, 176), (400245, 176), (400245, 177), (400250, 177), (400250, 178), (400253, 178),
     (400253, 174)],
    [(400152, 175), (400152, 177), (400147, 177), (400147, 179), (400152, 179), (400152, 184), (400155, 184),
     (400155, 175)],
    [(400226, 256), (400226, 264), (400236, 264), (400236, 262), (400238, 262), (400238, 260), (400236, 260),
     (400236, 256)],
    [(400235, 111), (400235, 112), (400234, 112), (400234, 119), (400245, 119), (400245, 112), (400246, 112),
     (400246, 111)],
    [(400080, 198), (400080, 200), (400083, 200), (400083, 201), (400084, 201), (400084, 200), (400087, 200),
     (400087, 198)],
    [(400197, 110), (400197, 121), (400207, 121), (400207, 119), (400208, 119), (400208, 116), (400207, 116),
     (400207, 110)],
    [(400238, 184), (400238, 187), (400236, 187), (400236, 198), (400247, 198), (400247, 190), (400249, 190),
     (400249, 184)],
    [(400012, 66), (400012, 71), (400009, 71), (400009, 72), (400012, 72), (400012, 71), (400012, 75),
     (400013, 75), (400013, 66)],
    [(400298, 3), (400298, 10), (400292, 10), (400292, 16), (400303, 16), (400303, 10), (400302, 10),
     (400302, 3)],
    [(400220, 125), (400220, 128), (400214, 128), (400214, 130), (400220, 130), (400220, 136), (400226, 136),
     (400226, 125)],
    [(400201, 34), (400201, 42), (400196, 42), (400196, 53), (400205, 53), (400205, 37), (400210, 37),
     (400210, 34)],
    (500000, 0, 501000, 1), (400211, 258, 400215, 264), (400208, 228, 400216, 236),
    (400211, 151, 400220, 152), (400209, 41, 400216, 49), (400292, 155, 400302, 158),
    (400235, 237, 400245, 241), (400239, 286, 400250, 291), (400289, 241, 400298, 252),
    (400238, 1, 400243, 2), (400288, 73, 400292, 84), (400274, 71, 400284, 79),
    (400279, 12, 400287, 19), (400252, 165, 400254, 166), (400288, 116, 400298, 120),
    (400218, 219, 400224, 230), (400215, 27, 400225, 31), (400260, 190, 400262, 201),
    (400248, 70, 400258, 79), (400286, 207, 400291, 209), (400213, 275, 400215, 280),
    (400251, 33, 400261, 43), (400235, 99, 400246, 110), (400269, 104, 400278, 112),
    (400227, 134, 400238, 135), (400280, 240, 400288, 251), (400212, 137, 400213, 146),
    (400230, 44, 400235, 51), (400293, 191, 400304, 199), (400277, 211, 400279, 215),
    (400282, 177, 400292, 184), (400238, 222, 400248, 227), (400174, 89, 400184, 98),
    (400111, 169, 400113, 177), (400127, 140, 400134, 148), (400180, 186, 400188, 189),
    (400159, 71, 400164, 76), (400125, 26, 400134, 31), (400101, 59, 400102, 70),
    (400089, 14, 400097, 25), (400054, 208, 400065, 218), (400026, 42, 400035, 44),
    (400022, 45, 400032, 50), (400136, 136, 400142, 145), (400007, 37, 400017, 45),
    (400170, 72, 400176, 81), (400064, 111, 400074, 122), (400180, 253, 400189, 254),
    (400040, 71, 400044, 80), (400092, 200, 400099, 207), (400140, 238, 400145, 246),
    (400131, 104, 400141, 106), (400045, 9, 400051, 19), (400180, 297, 400188, 301),
    (400101, 297, 400112, 306), (400014, 186, 400017, 191), (400199, 226, 400202, 236),
    (400115, 97, 400116, 98), (400104, 60, 400113, 71), (400096, 187, 400105, 192),
    (400020, 202, 400029, 206), (400097, 243, 400108, 244), (400139, 10, 400143, 21),
    (400136, 147, 400145, 151), (400186, 41, 400187, 52), (400178, 276, 400179, 285),
    (400078, 281, 400089, 288), (400162, 24, 400164, 29), (400147, 118, 400157, 120),
    (400066, 283, 400068, 294), (400209, 154, 400212, 161), (400056, 175, 400057, 184),
    (400163, 52, 400173, 59), (400045, 237, 400046, 238), (400108, 203, 400116, 214),
    (400057, 4, 400062, 8), (400021, 137, 400027, 145), (400104, 93, 400112, 97),
    (400168, 275, 400177, 285), (400010, 96, 400012, 103), (400016, 289, 400024, 296),
    (400076, 70, 400086, 72), (400185, 16, 400189, 21), (400100, 29, 400104, 32),
    (400178, 165, 400189, 166), (400195, 248, 400197, 254), (400031, 8, 400039, 16),
    (400049, 291, 400050, 296), (400177, 62, 400181, 63), (400038, 212, 400042, 216),
    (400095, 106, 400099, 117), (400137, 58, 400140, 62), (400160, 157, 400164, 158),
    (400192, 232, 400193, 237), (400144, 264, 400149, 272), (400095, 145, 400102, 153),
    (400061, 234, 400069, 235), (400058, 100, 400063, 111), (400079, 26, 400080, 28),
    (400175, 148, 400183, 158), (400030, 239, 400041, 247), (400047, 266, 400057, 272),
    (400138, 290, 400141, 298), (400080, 255, 400089, 260), (400169, 261, 400179, 269),
    (400024, 123, 400025, 127), (400072, 143, 400075, 149), (400141, 46, 400151, 53),
    (400012, 170, 400020, 172), (300137, 148, 300142, 159), (300225, 144, 300230, 153),
    (300072, 151, 300073, 161), (300113, 147, 300120, 156), (300268, 165, 300278, 168),
    (300120, 215, 300129, 220), (300067, 189, 300070, 192), (300148, 182, 300150, 184),
    (300221, 246, 300224, 252), (300179, 226, 300188, 237), (300162, 209, 300168, 214),
    (300230, 252, 300236, 255), (300232, 198, 300236, 205), (300256, 244, 300263, 254),
    (300189, 211, 300193, 213), (300090, 163, 300093, 168), (300075, 196, 300078, 202),
    (300114, 238, 300122, 241), (300137, 252, 300140, 262), (300056, 204, 300059, 209),
    (300264, 204, 300275, 208), (300164, 230, 300166, 239), (300270, 195, 300276, 196),
    (300103, 183, 300104, 192), (300229, 170, 300236, 173), (300063, 165, 300071, 171),
    (300257, 204, 300259, 206), (300246, 229, 300257, 239), (300213, 201, 300219, 204),
    (300173, 156, 300178, 157), (300154, 222, 300157, 232), (300266, 245, 300273, 255),
    (300110, 169, 300119, 178), (300151, 192, 300152, 193), (300134, 247, 300135, 253),
    (300087, 204, 300091, 208), (300255, 188, 300262, 194), (300149, 250, 300157, 260),
    (300176, 207, 300179, 215), (300174, 231, 300176, 240), (300230, 213, 300234, 221),
    (300069, 241, 300075, 245), (300110, 46, 300116, 50), (300144, 115, 300146, 122),
    (300044, 134, 300045, 142), (300250, 107, 300258, 109), (300084, 104, 300089, 106),
    (300097, 116, 300102, 119), (300085, 90, 300092, 99), (300229, 128, 300238, 139),
    (300206, 53, 300217, 56), (300264, 59, 300268, 70), (300160, 120, 300166, 122),
    (300000, 83, 300010, 90), (300080, 81, 300089, 84), (300067, 52, 300077, 63),
    (300164, 106, 300168, 115), (300212, 111, 300219, 112), (300088, 136, 300095, 141),
    (300062, 130, 300071, 137), (300188, 132, 300189, 142), (300068, 77, 300075, 79),
    (300242, 101, 300252, 103), (300264, 113, 300267, 119), (300009, 115, 300011, 117),
    (300129, 85, 300137, 87), (300187, 48, 300188, 52), (300237, 103, 300240, 108),
    (300025, 51, 300028, 53), (300149, 88, 300156, 98), (300099, 140, 300100, 143),
    (300263, 96, 300270, 99), (300272, 100, 300280, 110), (300152, 50, 300161, 54),
    (300198, 83, 300200, 94), (300053, 67, 300061, 74), (300137, 125, 300140, 128),
    (300014, 150, 300025, 151), (300247, 71, 300255, 82), (300207, 82, 300209, 88),
    (300001, 72, 300002, 78), (300282, 102, 300288, 110), (200064, 147, 200068, 156),
    (200088, 145, 200099, 156), (200117, 191, 200128, 192), (200144, 199, 200154, 208),
    (200145, 274, 200152, 275), (200288, 220, 200293, 231), (200181, 238, 200192, 243),
    (200154, 176, 200155, 187), (200265, 256, 200269, 265), (200166, 240, 200177, 249),
    (200128, 231, 200133, 240), (200280, 278, 200285, 281), (200201, 256, 200206, 262),
    (200181, 152, 200187, 159), (200215, 197, 200222, 207), (200249, 200, 200257, 204),
    (200173, 252, 200179, 257), (200173, 271, 200181, 282), (200134, 280, 200139, 283),
    (200233, 187, 200239, 191), (200109, 222, 200115, 225), (200216, 224, 200224, 227),
    (200170, 199, 200181, 208), (200269, 224, 200274, 231), (200294, 284, 200304, 286),
    (200121, 206, 200122, 213), (200195, 225, 200201, 227), (200172, 264, 200180, 267),
    (200294, 220, 200305, 225), (200094, 212, 200097, 213), (200101, 172, 200105, 179),
    (200097, 202, 200100, 211), (200061, 186, 200062, 196), (200044, 200, 200048, 204),
    (200035, 168, 200038, 174), (200003, 183, 200013, 188), (200004, 266, 200005, 276),
    (200043, 277, 200046, 281), (200090, 189, 200098, 197), (200071, 186, 200076, 195),
    (200024, 175, 200027, 181), (200036, 226, 200047, 230), (200014, 260, 200025, 263),
    (200039, 247, 200048, 254), (200006, 263, 200008, 271), (200045, 54, 200047, 64),
    (200012, 77, 200016, 82), (200027, 116, 200033, 126), (200001, 38, 200011, 45),
    (200084, 128, 200093, 135), (200044, 66, 200050, 71), (200022, 35, 200030, 46),
    (200024, 84, 200030, 93), (200114, 112, 200121, 114), (200169, 141, 200178, 148),
    (200150, 123, 200151, 124), (200234, 125, 200240, 127), (200150, 137, 200154, 140),
    (200129, 113, 200138, 115), (200143, 135, 200146, 142), (200164, 106, 200168, 116),
    (200128, 106, 200132, 111), (200169, 109, 200173, 111), (200242, 135, 200251, 143),
    (100254, 141, 100260, 144), (100283, 179, 100284, 185), (100121, 229, 100126, 231),
    (100282, 83, 100293, 89), (100257, 63, 100261, 68), (100109, 148, 100116, 149),
    (100195, 202, 100203, 208), (100285, 33, 100287, 43), (100283, 138, 100289, 141),
    (100235, 223, 100238, 228), (100094, 220, 100102, 221), (100207, 156, 100214, 158),
    (100295, 76, 100299, 84), (100258, 240, 100262, 248), (100191, 194, 100202, 199),
    (100227, 173, 100231, 180), (100187, 157, 100189, 166), (100067, 134, 100071, 141),
    (100228, 158, 100232, 165), (100077, 176, 100087, 187), (100065, 108, 100066, 112),
    (100233, 197, 100241, 207), (100136, 166, 100139, 170), (100135, 94, 100137, 104),
    (100147, 204, 100158, 208), (100245, 116, 100249, 123), (0, 0, 25, 25),
    (40, 40, 60, 60), (49, -5, 51, 1), (99, 49, 110, 51),
    (100248, 190, 100253, 192), (100155, 220, 100161, 227), (100127, 188, 100128, 195),
    (100279, 42, 100280, 48),
]

#: KLayout 0.30.9, deep and flat, on ``_write_twin``'s file:
#: ``input(1, 0).not_outside(input(2, 0))`` -- the boxes of the merged
#: receiver polygons it keeps.
_KLAYOUT_NOT_OUTSIDE = [
    (40, 40, 60, 60), (49, -5, 51, 1), (74, 74, 90, 90),
    (99, 49, 110, 51), (100065, 108, 100066, 112), (100079, 223, 100096, 230),
    (100094, 220, 100102, 221), (100103, 171, 100117, 183), (100109, 148, 100116, 149),
    (100127, 188, 100128, 195), (100147, 204, 100158, 208), (100187, 157, 100189, 166),
    (100207, 156, 100214, 158), (100228, 158, 100232, 165), (100233, 197, 100241, 207),
    (100235, 223, 100238, 228), (100245, 116, 100249, 123), (100246, 260, 100263, 272),
    (100248, 190, 100253, 192), (100258, 240, 100262, 248), (100259, 234, 100274, 238),
    (100282, 83, 100293, 89), (100283, 138, 100289, 141), (100285, 33, 100287, 43),
    (100287, 94, 100302, 110), (200003, 183, 200013, 188), (200012, 196, 200023, 208),
    (200014, 260, 200025, 263), (200024, 175, 200027, 181), (200027, 116, 200033, 126),
    (200039, 247, 200048, 254), (200045, 54, 200047, 64), (200071, 186, 200076, 195),
    (200088, 145, 200099, 156), (200090, 189, 200098, 197), (200094, 212, 200097, 213),
    (200097, 202, 200100, 211), (200101, 172, 200105, 179), (200109, 222, 200115, 225),
    (200150, 137, 200154, 140), (200154, 176, 200155, 187), (200164, 106, 200168, 116),
    (200167, 210, 200178, 221), (200170, 199, 200181, 208), (200173, 271, 200181, 282),
    (200181, 152, 200187, 159), (200184, 214, 200201, 225), (200195, 225, 200201, 227),
    (200201, 256, 200206, 262), (200216, 224, 200224, 227), (200223, 268, 200235, 276),
    (200269, 224, 200274, 231), (200288, 220, 200293, 231), (200294, 220, 200305, 225),
    (300014, 150, 300025, 151), (300044, 134, 300045, 142), (300053, 67, 300061, 74),
    (300054, 87, 300065, 96), (300056, 204, 300059, 209), (300067, 52, 300077, 63),
    (300069, 241, 300075, 245), (300090, 163, 300093, 168), (300113, 147, 300120, 156),
    (300114, 238, 300122, 241), (300134, 247, 300135, 253), (300152, 50, 300161, 54),
    (300187, 48, 300188, 52), (300199, 231, 300209, 250), (300206, 53, 300217, 56),
    (300221, 246, 300224, 252), (300230, 213, 300234, 221), (300232, 198, 300236, 205),
    (300242, 101, 300252, 103), (300246, 229, 300257, 239), (300247, 71, 300255, 82),
    (300257, 211, 300267, 222), (400016, 289, 400024, 296), (400047, 266, 400057, 272),
    (400049, 291, 400050, 296), (400054, 208, 400065, 218), (400056, 175, 400057, 184),
    (400058, 100, 400063, 111), (400061, 234, 400069, 235), (400097, 243, 400108, 244),
    (400101, 59, 400102, 70), (400108, 203, 400116, 214), (400137, 58, 400140, 62),
    (400140, 238, 400145, 246), (400141, 46, 400151, 53), (400162, 24, 400164, 29),
    (400163, 52, 400173, 59), (400168, 275, 400177, 285), (400169, 261, 400179, 269),
    (400180, 253, 400189, 254), (400186, 41, 400187, 52), (400195, 248, 400197, 254),
    (400196, 34, 400210, 53), (400230, 44, 400235, 51), (400234, 111, 400246, 119),
    (400235, 99, 400246, 110), (400235, 237, 400245, 241), (400236, 184, 400249, 198),
    (400238, 222, 400248, 227), (400245, 174, 400253, 178), (400248, 70, 400258, 79),
    (400251, 33, 400261, 43), (400252, 165, 400254, 166), (400260, 190, 400262, 201),
    (400269, 104, 400278, 112), (400279, 12, 400287, 19), (400287, 24, 400302, 31),
    (400288, 116, 400298, 120), (400292, 3, 400303, 16), (400296, 70, 400307, 83),
    (500000, 0, 501000, 1),
]

#: The four receiver polygons on which the exact rule and the reference
#: part (box, KLayout keeps it): three boxes whose exact overlap is a
#: sub-dbu sliver, and a U-shaped polygon holding a 1.5 dbu^2 triangle.
_THE_FOUR = [((100077, 176, 100087, 187), False), ((400178, 276, 400179, 285), False),
             ((400282, 177, 400292, 184), False), ((400292, 3, 400303, 16), True)]


def _ring(item):
    """A receiver entry as a ring: a box tuple, or the ring itself.

    Returns
    -------
    list of tuple
        The ring's vertices, first not repeated.
    """
    if isinstance(item, tuple):
        x0, y0, x1, y1 = item
        return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    return item


def _write_twin(path):
    """The twin layout, one flat cell: receivers on 1/0, partners on 2/0.

    Returns
    -------
    str
        ``path``.
    """
    body = b"".join([g.boundary(1, 0, _ring(a)) for a in _A_RINGS]
                    + [g.boundary(2, 0, r) for r in _B_RINGS])
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _boxes(layer):
    """The boxes of a polygon layer's flat rows.

    Returns
    -------
    list of tuple
        ``(x0, y0, x1, y1)`` per row, sorted.
    """
    flat = layer.as_flat()
    out = []
    for i in range(flat.size):                              # loop-ok: rows
        v = flat.vertices_of(i)
        out.append((int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())))
    return sorted(out)


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test in deep mode, the session's mode afterwards.

    Yields
    ------
    str
        The route.
    """
    before = (settings.mode, settings.flat_ratio_force_flattening)
    settings.mode = "deep"
    settings.flat_ratio_force_flattening = 0.0
    yield request.param
    (settings.mode, settings.flat_ratio_force_flattening) = before


@pytest.fixture
def twin(tmp_path):
    """The twin's two layers.

    Returns
    -------
    tuple of Layer
        Receivers, partners.
    """
    layout = davinci.Layout(_write_twin(str(tmp_path / "sloped_twin.gds")))
    return layout.read_layer(1, 0), layout.read_layer(2, 0)


class TestTheSlopedTwin:
    """Both commands, row for row, against KLayout's stored answer."""

    def test_not_outside(self, route, twin):
        rec, part = twin
        assert _boxes(rec.not_outside(part)) == sorted(_KLAYOUT_NOT_OUTSIDE)

    def test_outside(self, route, twin):
        rec, part = twin
        kept = set(_KLAYOUT_NOT_OUTSIDE)
        want = sorted(b for b in _boxes(rec.merged()) if b not in kept)
        assert _boxes(rec.outside(part)) == want

    def test_the_four_rows(self, route, twin):
        rec, part = twin
        got = set(_boxes(rec.not_outside(part)))
        assert [(box, box in got) for box, _ in _THE_FOUR] == _THE_FOUR


def _star(rng, cx, cy, reach):
    """A random star-shaped polygon: 3-8 vertices at sorted angles.

    Returns
    -------
    list of tuple
        Its vertices.
    """
    import math

    n = rng.randint(3, 8)
    angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
    pts = [(int(cx + rng.randint(3, reach) * math.cos(t)),
            int(cy + rng.randint(3, reach) * math.sin(t))) for t in angles]
    return [p for i, p in enumerate(pts) if p != pts[i - 1]]


def _write_random(path, seed):
    """Random sloped partners merged by KLayout, and a lattice of boxes.

    The boxes sit 12 dbu apart with 1-8 dbu sides, so no two merge and
    every receiver is a lone box; the partner is written as KLayout's
    merged polygons, so both tools read the same geometry.

    Returns
    -------
    str
        ``path``.
    """
    import klayout.db as kdb

    rng = random.Random(seed)
    part = kdb.Region()
    for _ in range(rng.randint(3, 9)):
        pts = _star(rng, rng.randint(0, 240), rng.randint(0, 240), 60)
        if len(set(pts)) >= 3:
            part.insert(kdb.Polygon([kdb.Point(x, y) for x, y in pts]))
    body = []
    for x in range(0, 252, 12):
        for y in range(0, 252, 12):
            w, h = rng.randint(1, 8), rng.randint(1, 8)
            dx, dy = rng.randint(0, 2), rng.randint(0, 2)
            body.append(g.boundary(1, 0, _ring((x + dx, y + dy, x + dx + w, y + dy + h))))
    for poly in part.merged().each():
        if poly.holes():
            poly = poly.resolved_holes()
        body.append(g.boundary(2, 0, [(p.x, p.y) for p in poly.each_point_hull()]))
    return _layoutgen.write(path, g.library(g.structure("TOP", b"".join(body))))


def _klayout_not_outside(path):
    """KLayout's ``not_outside`` on a file: the boxes it keeps.

    Returns
    -------
    list of tuple
        Sorted boxes.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    rec = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    part = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    return sorted((p.bbox().left, p.bbox().bottom, p.bbox().right, p.bbox().top)
                  for p in rec.not_outside(part).each())


class TestRandomSlopedPartners:
    """The route against KLayout, LIVE, on random sloped partners."""

    @pytest.mark.parametrize("seed", range(6))
    def test_lone_boxes(self, route, tmp_path, seed):
        path = _write_random(str(tmp_path / f"sloped_{seed}.gds"), seed)
        layout = davinci.Layout(path)
        got = _boxes(layout.read_layer(1, 0).not_outside(layout.read_layer(2, 0)))
        assert got == _klayout_not_outside(path)

    @pytest.mark.parametrize("seed", range(6))
    def test_rectilinear_receivers(self, route, tmp_path, seed):
        path = _write_random_rectilinear(str(tmp_path / f"rectilinear_{seed}.gds"), seed)
        assert _area_mismatches(path) == []

    @pytest.mark.parametrize("seed", range(3))
    def test_receivers_in_placed_cells(self, route, tmp_path, seed):
        path = _write_random_rectilinear(str(tmp_path / f"placed_{seed}.gds"), seed, placed=True)
        assert _area_mismatches(path) == []


def _klayout_region(layer):
    """A polygon layer's flat rows as one merged KLayout region.

    Returns
    -------
    klayout.db.Region
        The rows' union.
    """
    import klayout.db as kdb

    flat = layer.as_flat()
    region = kdb.Region()
    for i in range(flat.size):                              # loop-ok: rows
        region.insert(kdb.Polygon([kdb.Point(int(x), int(y)) for x, y in flat.vertices_of(i)]))
    return region.merged()


def _area_mismatches(path):
    """Where both commands part from KLayout on a file, by AREA.

    Compared as covered area (the XOR of the two answers), not as boxes:
    the tools may part a receiver that touches itself at a vertex into one
    polygon or two, which changes the boxes and not the answer.

    Returns
    -------
    list of tuple
        ``(command, XOR area in dbu^2)`` per command whose answer differs;
        empty when both match.
    """
    import klayout.db as kdb

    ref = kdb.Layout()
    ref.read(path)
    top = ref.top_cell()
    ref_rec = kdb.Region(top.begin_shapes_rec(ref.layer(1, 0)))
    ref_part = kdb.Region(top.begin_shapes_rec(ref.layer(2, 0)))
    layout = davinci.Layout(path)
    rec, part = layout.read_layer(1, 0), layout.read_layer(2, 0)
    out = []
    for name, ours, theirs in (("not_outside", rec.not_outside(part), ref_rec.not_outside(ref_part)),
                               ("outside", rec.outside(part), ref_rec.outside(ref_part))):
        differ = _klayout_region(ours) ^ theirs
        if not differ.is_empty():
            out.append((name, differ.area()))
    return out


#: Hand twins, smallest first: receivers (layer 1/0) and partners (2/0),
#: and whether KLayout 0.30.9 keeps any receiver in ``not_outside``.
_HAND_TWINS = {
    # two boxes touching at a corner (one ring through (2, 2) twice); the
    # triangle leaves (2, 2) into the empty upper-left quadrant only
    "pinch_two_boxes": ([[(0, 0), (0, 2), (2, 2), (2, 0)], [(2, 2), (2, 4), (4, 4), (4, 2)]],
                        [[(2, 2), (-3, 5), (-3, 9)]], False),
    # the same kind of ring written as one, from a random lattice
    "pinch_one_ring": ([[(8, 28), (9, 28), (9, 31), (10, 31), (10, 32), (9, 32), (9, 31), (8, 31)]],
                       [[(9, 31), (5, 34), (3, 32), (1, 36), (7, 37), (4, 40), (7, 40), (10, 33)]], False),
    # a pinched ring whose upper lobe the partner covers once its edge is
    # moved onto the grid, the lower lobe apart: each lobe needs its own
    # probe point (kept)
    "pinch_partner_on_one_lobe": ([[(49, 58), (49, 59), (51, 59), (51, 61), (52, 61), (52, 59), (51, 59),
                                    (51, 58)]], [[(54, 57), (49, 62), (54, 61)]], True),
    # the upper lobe wholly inside the partner, no partner edge through
    # either lobe (kept)
    "pinch_one_lobe_inside": ([[(0, 0), (0, 2), (2, 2), (2, 0)], [(2, 2), (2, 4), (4, 4), (4, 2)]],
                              [[(2, 2), (10, 2), (2, 10)]], True),
    # the partner's edge (25, 71)-(30, 66) runs along the unit box's
    # diagonal, through its centre, and is pulled onto two of its sides
    "probe_on_moved_edge": ([[(29, 66), (29, 67), (30, 67), (30, 66)]],
                            [[(24, 61), (23, 62), (18, 62), (25, 71), (30, 66)]], False),
    # control: a 45-degree edge through a larger box's probe cell, and a
    # real overlap of the box (kept)
    "probe_on_kept_edge": ([[(0, 0), (0, 6), (6, 6), (6, 0)]], [[(-5, 6), (1, 0), (-5, -6)]], True),
}


class TestHandTwins:
    """The smallest cases of the vertex and probe rules."""

    @pytest.mark.parametrize("case", sorted(_HAND_TWINS))
    def test_against_klayout(self, route, tmp_path, case):
        receivers, partners, kept = _HAND_TWINS[case]
        body = b"".join([g.boundary(1, 0, r) for r in receivers] + [g.boundary(2, 0, r) for r in partners])
        path = _layoutgen.write(str(tmp_path / f"{case}.gds"), g.library(g.structure("TOP", body)))
        assert bool(_klayout_not_outside(path)) == kept
        assert _area_mismatches(path) == []


#: Receivers with holes that touch at a vertex, each a box less some boxes
#: (written as KLayout's merged polygon, the holes keyholed), a partner on
#: layer 2/0, and whether KLayout 0.30.9 keeps the receiver.
_HOLE_TWINS = {
    # holes (2, 2)-(5, 5) and (5, 5)-(8, 8) meet at (5, 5); the partner
    # leaves that point into the material between them
    "holes_meeting_into_material": (((0, 0, 10, 10), [(2, 2, 5, 5), (5, 5, 8, 8)]),
                                    [[(5, 5), (7, 3), (9, 3), (8, 4)]], True),
    # the notch (0, 6)-(4, 10) leaves a reflex corner at (4, 6), which the
    # hole (4, 2)-(7, 6) touches; the partner leaves (4, 6) into the
    # material below the notch
    "hole_at_reflex_corner": (((0, 0, 10, 10), [(0, 6, 4, 10), (4, 2, 7, 6)]),
                              [[(4, 6), (1, 5), (3, 3)]], True),
}


class TestHolesTouchingAtAVertex:
    """A receiver whose holes touch a hole or the hull at one point."""

    @pytest.mark.parametrize("case", sorted(_HOLE_TWINS))
    def test_against_klayout(self, route, tmp_path, case):
        import klayout.db as kdb

        (outer, cuts), partners, kept = _HOLE_TWINS[case]
        receiver = kdb.Region(kdb.Box(*outer))
        for cut in cuts:
            receiver -= kdb.Region(kdb.Box(*cut))
        rings = [[(p.x, p.y) for p in poly.resolved_holes().each_point_hull()]
                 for poly in receiver.merged().each()]
        body = b"".join([g.boundary(1, 0, r) for r in rings] + [g.boundary(2, 0, r) for r in partners])
        path = _layoutgen.write(str(tmp_path / f"{case}.gds"), g.library(g.structure("TOP", body)))
        assert bool(_klayout_not_outside(path)) == kept
        assert _area_mismatches(path) == []


#: Thin partners: three-vertex polygons with two vertices within one unit
#: of each other on both axes -- the needles a boolean of nearly parallel
#: sloped edges leaves -- and the boxes they reach. Real material, which
#: the reference's merge keeps whatever its size.
_NEEDLE_TWINS = {
    # a 2 dbu^2 needle whose tip enters a box
    "needle_into_box": ([(47, 10, 52, 14)], [[(53, 5), (49, 12), (49, 13)]]),
    # the same needle, the box a strip beside its blunt end
    "needle_into_strip": ([(48, 11, 50, 14)], [[(53, 5), (49, 12), (49, 13)]]),
    # a 3 dbu^2 lobe of a five-vertex partner, the box a strip beside it
    "lobe_beside_strip": ([(59, 44, 62, 45)], [[(61, 44), (60, 57), (62, 55), (67, 46), (61, 50)]]),
    # a 1 dbu^2 sliver triangle under a box
    "sliver_under_box": ([(-40, -52, -28, -46)], [[(-60, -53), (-32, -48), (-26, -47)]]),
}


def _write_hand(path, receivers, partners):
    """A one-cell layout: box tuples or rings on 1/0, rings on 2/0.

    Returns
    -------
    str
        ``path``.
    """
    body = b"".join([g.boundary(1, 0, _ring(r)) for r in receivers] + [g.boundary(2, 0, r) for r in partners])
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


class TestThinPartners:
    """Needle-thin partners reach the area test whole.

    The small ones in ``_NEEDLE_TWINS`` -- the 2 and 1 dbu^2 triangles and
    the five-vertex partner's 3 dbu^2 lobe -- were lost by the C++ route's
    merge (the read merge and ``merged()`` alike) where KLayout's merge
    keeps them: in each the long edge passes within half a unit of the near
    vertex, and the union's join took that vertex as lying on the edge and
    split the triangle into pieces of no area (Clipper2 patch 0006,
    ``src/third_party/clipper2/patches/README.md``). They are held to KLayout
    now. The long needles, two vertices a unit apart diagonally, are kept.
    """

    @pytest.mark.parametrize("case", sorted(_NEEDLE_TWINS))
    def test_against_klayout(self, route, tmp_path, case):
        receivers, partners = _NEEDLE_TWINS[case]
        path = _write_hand(str(tmp_path / f"{case}.gds"), receivers, partners)
        assert _area_mismatches(path) == []

    @pytest.mark.parametrize("length", [10, 100, 1000, 100000])
    def test_long_needle(self, route, tmp_path, length):
        # (1, 0), (0, 1), (L, L): two vertices a unit apart, area L - 1/2;
        # the box sits at the needle's middle
        import klayout.db as kdb

        mid = length // 2
        path = _write_hand(str(tmp_path / f"needle_{length}.gds"), [(mid - 2, mid - 2, mid + 2, mid + 2)],
                           [[(1, 0), (0, 1), (length, length)]])
        layout = davinci.Layout(path)
        ours = _klayout_region(layout.read_layer(2, 0).merged())
        want = kdb.Region(kdb.Polygon([kdb.Point(1, 0), kdb.Point(0, 1), kdb.Point(length, length)]))
        assert (ours ^ want).is_empty()
        assert _klayout_not_outside(path)
        assert _area_mismatches(path) == []


def _write_raw_partner(path, seed):
    """Random sloped partners written RAW (overlapping, unmerged), and boxes.

    Four to twelve star polygons, each its own boundary, so they overlap
    and cross one another; receivers are a lattice of lone boxes 6 dbu
    apart with 1-5 dbu sides.

    Returns
    -------
    str
        ``path``.
    """
    rng = random.Random(seed)
    body = []
    for _ in range(rng.randint(4, 12)):
        pts = _star(rng, rng.randint(0, 120), rng.randint(0, 120), 40)
        if len(set(pts)) >= 3:
            body.append(g.boundary(2, 0, pts))
    for x in range(0, 128, 6):
        for y in range(0, 128, 6):
            body.append(g.boundary(1, 0, _ring((x, y, x + rng.randint(1, 5), y + rng.randint(1, 5)))))
    return _layoutgen.write(path, g.library(g.structure("TOP", b"".join(body))))


def _klayout_both_partners(path):
    """KLayout's ``not_outside`` against the partner read raw and merged.

    Returns
    -------
    tuple of list
        Sorted kept boxes: partner as drawn, partner merged.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    rec = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    part = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))

    def kept(other):
        return sorted((p.bbox().left, p.bbox().bottom, p.bbox().right, p.bbox().top)
                      for p in rec.not_outside(other).each())

    return kept(part), kept(part.merged())


class TestRawPartner:
    """KLayout reads the partner of ``not_outside`` UNMERGED.

    For this command KLayout 0.30.9 sweeps the partner's shapes as drawn:
    where two partner polygons overlap or cross, their crossings are moved
    onto the grid too, and a box can share area with the raw partner and
    not with its merged form, or the other way round. The C++ route merges
    the partner first, and its merge rounds the partner's own sloped
    crossings differently from KLayout's merge (a sub-dbu sliver between two
    overlapping stars is dropped where KLayout keeps it as material), so on
    such partners it matches neither reading everywhere. Measured on 40
    seeds of this layout (19,360 lone boxes): KLayout raw against KLayout
    merged differ on 46 boxes, the C++ route against KLayout raw on 46 and
    against KLayout merged on 18. A known failure until the area test reads
    the partner raw.
    """

    @staticmethod
    def _ours(path):
        before = settings.mode
        settings.mode = "deep"
        try:
            layout = davinci.Layout(path)
            return _boxes(layout.read_layer(1, 0).not_outside(layout.read_layer(2, 0)))
        finally:
            settings.mode = before

    def test_the_two_readings_part(self, tmp_path):
        raw, merged = _klayout_both_partners(_write_raw_partner(str(tmp_path / "raw_2.gds"), 2))
        assert raw != merged

    @pytest.mark.xfail(strict=True, reason=(
        "the C++ route merges the partner before the area test; KLayout "
        "sweeps it as drawn, crossings between its own polygons included"))
    def test_raw_partner(self, tmp_path):
        path = _write_raw_partner(str(tmp_path / "raw_2.gds"), 2)
        assert self._ours(path) == _klayout_both_partners(path)[0]


def _write_random_rectilinear(path, seed, placed=False):
    """Random sloped partners and a lattice of RECTILINEAR receivers.

    Each lattice cell, 16 dbu square, holds the union of one to three
    random boxes (an L, a T, a U, a box, boxes touching at a corner) and
    now and then a square frame (a receiver with a hole). Both operands
    are written as KLayout's merged polygons, holes keyholed, so boxes
    touching at a corner arrive as one ring through that point twice.

    With ``placed`` the receivers live in a cell ``CHILD`` placed twice in
    ``TOP`` -- at the origin, and turned 90 degrees at x = 1000 -- and the
    partner, at ``TOP``, is drawn over both placements.

    Returns
    -------
    str
        ``path``.
    """
    import klayout.db as kdb

    rng = random.Random(1000 + seed)
    body = []

    def rings(region):
        return [[(p.x, p.y) for p in poly.resolved_holes().each_point_hull()]
                for poly in region.merged().each()]

    for x in range(0, 256, 16):
        for y in range(0, 256, 16):
            cell = kdb.Region()
            if rng.random() < 0.08:
                x0, y0, w = x + rng.randint(0, 2), y + rng.randint(0, 2), rng.randint(6, 11)
                cell = (kdb.Region(kdb.Box(x0, y0, x0 + w, y0 + w))
                        - kdb.Region(kdb.Box(x0 + 2, y0 + 2, x0 + w - 2, y0 + w - 2)))
            for _ in range(rng.randint(1, 3)):
                x0, y0 = x + rng.randint(0, 8), y + rng.randint(0, 8)
                cell += kdb.Region(kdb.Box(x0, y0, x0 + rng.randint(1, 6), y0 + rng.randint(1, 6)))
            body += [g.boundary(1, 0, r) for r in rings(cell)]
    part = kdb.Region()
    for _ in range(rng.randint(3, 9)):
        pts = _star(rng, rng.randint(0, 250), rng.randint(0, 250), 60)
        if len(set(pts)) >= 3:
            part.insert(kdb.Polygon([kdb.Point(px, py) for px, py in pts]))
    if not placed:
        body += [g.boundary(2, 0, r) for r in rings(part)]
        return _layoutgen.write(path, g.library(g.structure("TOP", b"".join(body))))
    turned = part.transformed(kdb.Trans(1, False, 1000, 0))
    top = ([g.sref("CHILD", 0, 0), g.sref("CHILD", 1000, 0, angle=90.0)]
           + [g.boundary(2, 0, r) for r in rings(part) + rings(turned)])
    return _layoutgen.write(path, g.library(g.structure("CHILD", b"".join(body))
                                            + g.structure("TOP", b"".join(top))))
