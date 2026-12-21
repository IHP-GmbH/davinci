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
"""``polygons`` -- the flat command matrix: each edge pair as the polygon between its edges.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout 0.30.9 oracle for one command replayed over
group 7's corpus (``data/polygons/klayout_0_30_9.json``): twenty
producers times three enlargements, RAW and MERGED, through
``_flatoracle.PairConversionOracle``.

THE RAW HALF IS EXACT. The reference's region holds one polygon per
surviving pair in its own hull order, and the kernel reproduces that
order -- start point and direction -- so sixty categories compare as
exact vertex sequences, both containers.

THE MERGED HALF IS THE COMMAND'S ANSWER, held to the reference's
``.merged`` as three integers and the straight-through-vertex-free
rings. Eight categories are adjudicated below: the numbers are
davinci's OWN measurement, so the difference can neither grow nor
quietly vanish, and each has its reasoning in ``_flatdivergence``.
"""

from _flatoracle import PairConversionOracle


# THE EIGHT MERGED CATEGORIES WHERE THE TWO MERGES DIFFER. Not the
# conversion's doing -- every raw category is exact -- but the union
# each engine runs over the same raw polygons:
#
#   pinch      two pieces touching at ONE vertex are one polygon to the
#              reference and two to davinci; the area is identical
#   rounding   an irrational intersection of two sloped edges lands a
#              database unit apart in the two merges
#   bow-tie    a self-intersecting quad: the reference's merge fills
#              both lobes, davinci's union the positively wound one
#
# The registry (`_flatdivergence`) carries each with its reasoning.
# The five PINCH cases (layer_202/210/218/220/234_0) are no longer held:
# two pieces touching at one vertex merge into one polygon here as they
# do on the reference, and a ring of them closes around its hole, so
# the stored answers apply directly -- retired in
# ``_flatdivergence.RETIRED``. So is the ROUNDING case layer_262_0 (07 Dec
# 2026): the merge rounds and snaps a crossing as KLayout's edge processor
# does (decision 309, geometry/merge_snap.hpp) and answers its area exactly.
ADJUDICATED = {
    "layer_222_0": {"count": 54, "area_dbu2": 24236296,        # bow-tie
                    "bbox": [-50, -50, 206050, 8050]},
    "layer_266_0": {"count": 8, "area_dbu2": 4523000},         # rounding
}

# ON THE C++ ROUTE the command's rows are merged by the C++ core, not
# release 1.2.0's Python union (the adjudicated numbers above), and that
# merge answers the reference's own numbers on the bow-tie (layer_222_0:
# 54 / 24,237,512 dbu^2), on layer_266_0 (4,522,500 dbu^2) and on
# layer_262_0 (9,509,509 dbu^2, since decision 309; the 1.2.0 union landed
# 300 dbu^2 from it). Nothing is held to its own number.
ADJUDICATED_ON_CPP = {}

CHECK = PairConversionOracle(
    "polygons",
    tuple(f"layer_{v}_0" for p in range(20) for v in range(201 + 8 * p, 207 + 8 * p)),
    adjudicated=ADJUDICATED)


class TestTheCommand:
    """The stored oracle's matrix.

    The stored answers are replayed record by record, in both containers
    and under the ``ADJUDICATED`` numbers above, by
    ``test_cmd_polygons.py::test_matches_the_reference`` -- the same
    records, the same per-process receivers and the same comparison, so
    the two whole replays here (GDS and OASIS) asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        CHECK.assert_matrix()
