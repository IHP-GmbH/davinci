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
"""The rectangle error filter over a DEEP receiver, against the reference.

The IHP endcap rules (Via4 in Metal4, Via4 in Metal5) run
``enclosed(metal, projection, whole_edges, one_side_allowed,
two_opposite_sides_allowed)`` on vias that live in placed cells. Every
real design routes such a layer deep, and the deep check used to refuse
the filter outright, so both rules failed on every hierarchical design
while the flat unit layouts passed.

The layout below places the sixteen side patterns of a via -- each
side's enclosure under the rule or not -- in every way a design does:
the eight quarter-turn orientations, nested, as arrays, a via cell whose
metal comes from the parent (one cell, sixteen contexts), metal and via
split across the hierarchy, and a subject that is not a box. Every
answer is compared, as the set of marker edge pairs, with KLayout on the
same file flattened.
"""

import itertools

import klayout.db as kdb
import pytest

from davinci import (Layout, negative, projection, whole_edges)
from davinci.settings import settings

R = kdb.Region
VIA = 190                      # dbu: the via
OK, BAD, RULE = 100, 30, 50    # enclosures, and the rule, in dbu
PATTERNS = list(itertools.product([False, True], repeat=4))
PITCH = 5000                   # dbu between two patterns
#: The reference's enum per mode name.
MODES = {"one_side_allowed": R.OneSideAllowed,
         "two_sides_allowed": R.TwoSidesAllowed,
         "two_connected_sides_allowed": R.TwoConnectedSidesAllowed,
         "two_opposite_sides_allowed": R.TwoOppositeSidesAllowed,
         "three_sides_allowed": R.ThreeSidesAllowed,
         "four_sides_allowed": R.FourSidesAllowed}
#: The decks' own combination, for the endcap rules.
DECK = ("one_side_allowed", "two_opposite_sides_allowed")
#: The eight quarter-turn orientations.
ORIENTATIONS = (kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270,
                kdb.Trans.M0, kdb.Trans.M45, kdb.Trans.M90, kdb.Trans.M135)


def _kl_filter(names):
    """The reference's filter value for one or more mode names."""
    value = 0
    for name in names:                               # loop-ok: args
        value |= int(MODES[name])
    return R.RectFilter(value)


def _metal_around(x0, y0, under):
    """The metal box around a via at ``(x0, y0)`` with the sides ``under`` short.

    Parameters
    ----------
    x0, y0 : int
        The via's lower-left corner, in dbu.
    under : tuple of bool
        Left, bottom, right, top: whether that side's enclosure is
        under the rule.

    Returns
    -------
    klayout.db.Box
        The metal.
    """
    e_l, e_b, e_r, e_t = [BAD if u else OK for u in under]
    return kdb.Box(x0 - e_l, y0 - e_b, x0 + VIA + e_r, y0 + VIA + e_t)


def _build(path):
    """Write the hierarchical case; layer 1/0 is the via, 2/0 the metal.

    Cells
    -----
    P16
        The sixteen patterns, via and metal both in the cell.
    VIA_ONLY
        A bare via: the parent draws the metal, a different pattern under
        each of its sixteen placements.
    ONE, CORNER
        One pattern each (one side short; two adjacent sides short),
        placed as 3 x 2 arrays.
    HALF_METAL
        A via and the left part of its metal; the parent draws the rest,
        which is short on the right (one side) or right and top (a
        corner).
    HALF_VIA
        The left half of a via; the parent draws the right half, so the
        merged via is a box that exists only in the parent's frame.
    ELL
        An L-shaped via with every side short: never a box, never waived.
    MID
        Two placements of P16, nested, placed twice in the top.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    via_l, metal_l = ly.layer(1, 0), ly.layer(2, 0)
    top = ly.create_cell("TOP")

    p16 = ly.create_cell("P16")
    for k, under in enumerate(PATTERNS):             # loop-ok: fixture
        p16.shapes(via_l).insert(kdb.Box(k * PITCH, 0, k * PITCH + VIA, VIA))
        p16.shapes(metal_l).insert(_metal_around(k * PITCH, 0, under))
    for i, rot in enumerate(ORIENTATIONS):           # loop-ok: fixture
        top.insert(kdb.CellInstArray(
            p16.cell_index(), kdb.Trans(rot, 200000 * i, 200000 * i)))

    via_only = ly.create_cell("VIA_ONLY")
    via_only.shapes(via_l).insert(kdb.Box(0, 0, VIA, VIA))
    for k, under in enumerate(PATTERNS):             # loop-ok: fixture
        x0, y0 = 2000000 + k * PITCH, -500000
        rot = ORIENTATIONS[k % len(ORIENTATIONS)]
        # the placement's own frame: a quarter turn about the via's
        # centre keeps it on the same square
        at = kdb.Trans(x0, y0) * kdb.Trans(VIA // 2, VIA // 2) \
            * kdb.Trans(rot, 0, 0) * kdb.Trans(-(VIA // 2), -(VIA // 2))
        top.insert(kdb.CellInstArray(via_only.cell_index(), at))
        top.shapes(metal_l).insert(_metal_around(x0, y0, under))

    for name, under, y in (("ONE", (False, False, True, False), -800000),
                           ("CORNER", (False, False, True, True), -900000)):
        cell = ly.create_cell(name)                  # loop-ok: fixture
        cell.shapes(via_l).insert(kdb.Box(0, 0, VIA, VIA))
        cell.shapes(metal_l).insert(_metal_around(0, 0, under))
        top.insert(kdb.CellInstArray(
            cell.cell_index(), kdb.Trans(kdb.Trans.R90, 0, y),
            kdb.Vector(2000, 0), kdb.Vector(0, 3000), 3, 2))

    half = ly.create_cell("HALF_METAL")
    half.shapes(via_l).insert(kdb.Box(0, 0, VIA, VIA))
    half.shapes(metal_l).insert(kdb.Box(-OK, -OK, VIA // 2, VIA + OK))
    for i, top_short in enumerate((False, True)):    # loop-ok: fixture
        x0 = 3000000 + i * PITCH
        top.insert(kdb.CellInstArray(half.cell_index(), kdb.Trans(x0, 0)))
        top.shapes(metal_l).insert(kdb.Box(
            x0 + VIA // 2, -OK, x0 + VIA + BAD,
            VIA + (BAD if top_short else OK)))

    half_via = ly.create_cell("HALF_VIA")
    half_via.shapes(via_l).insert(kdb.Box(0, 0, VIA // 2, VIA))
    for i, under in enumerate(((True, False, False, False),
                               (True, True, False, False),
                               (True, False, True, False))):  # loop-ok
        x0 = 3500000 + i * PITCH
        top.insert(kdb.CellInstArray(half_via.cell_index(),
                                     kdb.Trans(x0, 0)))
        top.shapes(via_l).insert(kdb.Box(x0 + VIA // 2, 0, x0 + VIA, VIA))
        top.shapes(metal_l).insert(_metal_around(x0, 0, under))

    ell = ly.create_cell("ELL")
    ell.shapes(via_l).insert(kdb.Polygon([
        kdb.Point(0, 0), kdb.Point(300, 0), kdb.Point(300, 150),
        kdb.Point(150, 150), kdb.Point(150, 300), kdb.Point(0, 300)]))
    ell.shapes(metal_l).insert(kdb.Box(-BAD, -BAD, 300 + BAD, 300 + BAD))
    top.insert(kdb.CellInstArray(ell.cell_index(),
                                 kdb.Trans(kdb.Trans.M45, 4000000, 0)))

    mid = ly.create_cell("MID")
    mid.insert(kdb.CellInstArray(p16.cell_index(), kdb.Trans(0, 0)))
    mid.insert(kdb.CellInstArray(p16.cell_index(),
                                 kdb.Trans(kdb.Trans.M135, 0, 300000)))
    top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(0, 3000000)))
    top.insert(kdb.CellInstArray(mid.cell_index(),
                                 kdb.Trans(kdb.Trans.R270, 1000000, 4000000)))
    ly.write(path)


def _pairs(layer):
    """A davinci edge-pair layer as a set of ``(first, second)`` edges."""
    a = layer.edge_pair_array
    return {((int(a.a_x1[i]), int(a.a_y1[i]), int(a.a_x2[i]), int(a.a_y2[i])),
             (int(a.b_x1[i]), int(a.b_y1[i]), int(a.b_x2[i]), int(a.b_y2[i])))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_pairs(pairs):
    """A KLayout ``EdgePairs`` as the same set."""
    return {((p.first.x1, p.first.y1, p.first.x2, p.first.y2),
             (p.second.x1, p.second.y1, p.second.x2, p.second.y2))
            for p in pairs.each()}                   # loop-ok: rows


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """The file, davinci's two merged layers routed deep, and the regions."""
    path = str(tmp_path_factory.mktemp("deeprect") / "deep_rect.gds")
    _build(path)
    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    regions = {n: R(top.begin_shapes_rec(ly.layer(n, 0))) for n in (1, 2)}
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        layout = Layout(path)
        via = layout.read_layer(1, 0).merged()
        metal = layout.read_layer(2, 0).merged()
        yield via, metal, regions
    finally:
        settings.flat_ratio_force_flattening = was


def _assert_deep(layer):
    """The case means nothing unless the receiver really routes deep."""
    from davinci import flatness

    assert flatness.prefers_deep(layer), "the via layer routes flat; the case tests nothing"


@pytest.mark.parametrize("names", [(m,) for m in MODES] + [DECK],
                         ids=lambda n: "+".join(n))
def test_deep_enclosed_filter_is_the_reference(case, names):
    """Every mode, and the decks' combination, as KLayout answers it flat."""
    via, metal, regions = case
    _assert_deep(via)
    got = via.enclosed(metal, 0.05, projection, whole_edges,
                       rect_filter=names)
    want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                     metrics=R.Projection,
                                     rect_filter=_kl_filter(names))
    assert want.count() > 0
    assert _pairs(got) == _kl_pairs(want)


def test_the_filter_waives_something_here(case):
    """Without the filter there are more markers: the case exercises it."""
    via, metal, regions = case
    plain = via.enclosed(metal, 0.05, projection, whole_edges)
    want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                     metrics=R.Projection)
    assert _pairs(plain) == _kl_pairs(want)
    deck = via.enclosed(metal, 0.05, projection, whole_edges,
                        rect_filter=DECK)
    assert deck.size < plain.size


@pytest.mark.parametrize("names", [("one_side_allowed",),
                                   ("three_sides_allowed",), DECK],
                         ids=lambda n: "+".join(n))
def test_deep_negative_output_is_filtered_like_the_reference(case, names):
    """The untouched sides, filtered per box, in every placed copy."""
    via, metal, regions = case
    got = via.enclosed(metal, 0.05, projection, whole_edges, negative,
                       rect_filter=names)
    want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                     metrics=R.Projection,
                                     rect_filter=_kl_filter(names),
                                     negative=True)
    assert _pairs(got) == _kl_pairs(want)


def test_deep_enclosing_filter_is_the_reference(case):
    """The metal as the subject: its boxes judged by their own sides."""
    via, metal, regions = case
    got = metal.enclosing(via, 0.05, projection, whole_edges,
                          rect_filter=DECK)
    want = regions[2].enclosing_check(regions[1], RULE, whole_edges=True,
                                      metrics=R.Projection,
                                      rect_filter=_kl_filter(DECK))
    assert _pairs(got) == _kl_pairs(want)


@pytest.mark.parametrize("mode", tuple(MODES))
def test_native_independent_side_geometry(tmp_path, mode):
    """Exact side geometry for every mode, with no live reference execution."""
    from test_rect_filter_rows import _check_pattern_truth

    _check_pattern_truth(tmp_path, True, mode)
