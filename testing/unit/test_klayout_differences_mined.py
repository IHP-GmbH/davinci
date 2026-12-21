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
"""Scenes MINED from the real Davinci-vs-KLayout differences of the loop gate (decisions 295-297). STATUS: REVIEW.

Every scene is a piece of a real layout of the test set: the whole shapes of a rule's input layers that touch a window
around one marker the loop gate found on one side only (Davinci-only ``D`` or KLayout-only ``K``), flattened at their
real coordinates. On that cut-out both real decks were run -- the IHP reference deck under KLayout 0.30.14 (deep AND flat)
and the Davinci IHP deck -- and the scene was kept only when the rule differs there the way the gate saw it on the full
layout. The KLayout answers stored in the scenes are KLayout 0.30.9's (re-run on 15 Dec 2026, the version the project
matches, the native build of the references): the same as 0.30.14's on 830 of the 834 scenes; on the other four (NW.b1
OpenTestChip R1 / R123, GF180 M2.2b caravel_18100003, MIM.1 mim_a_golden) 0.30.9 reports nothing, as Davinci does. Each scene is a JSON file under ``data/klayout_differences/mined/<deck>/<rule>/``: the polygons (dbu), the deck
lines of both engines, KLayout's answers (flat, deep; stored data), Davinci's answer, the provenance (layout, top cell,
loop cycle, marker, window) and the documentation column: the deciding sentences of KLayout's OWN documentation of the
command, the expectation they give for the scene and a verdict (AGREE / DAVINCI_VS_DOC / KLAYOUT_VS_DOC / BOTH_VS_DOC /
DOC_SILENT).

The test runs the rule's Davinci expression -- the deck's expression in the engine API, one function per rule below --
on the scene and asserts that Davinci's answer is EXACTLY the stored one (the count, each item within 1 dbu). KLayout's
answer and the verdict are shown in the message. When the stored scene was made, the same function's answer was proven
equal to the Davinci DECK's markers on the cut-out. Nothing here rules which engine is right: the scenes are the material
of the owner's review, and a ruling changes the stored Davinci answer (or the engine) explicitly.

The classes (``class`` in each scene; ``one_sided`` lists the items of the differing side and whether their two edges
lie on two merged shapes of the rule's layer or on one):

- ``A2_SHIELDED_BY_TWIN`` (Davinci-only): the deck checks the metal against its OWN wide part (an opening of it), so every
  wide edge has a twin metal edge. KLayout's own check without shielding (``transparent``, stored as
  ``klayout.transparent_flat``) reports Davinci's pairs; KLayout hides them by shielding, as its documentation of
  shielding says ("Consider a case, where one layer A is a subset of another layer B. ... B features which are identical
  to A features will shield those entirely"). Davinci reports them since the owner's ruling 291-Q1 (shielding amendment
  A2). Verdict DAVINCI_VS_DOC.
- ``K_ONLY`` (KLayout-only): KLayout pairs a metal edge with the wide part's edge across a notch of ONE merged shape;
  Davinci leaves a shape's own boundary on the other layer out (the owner, 07 Dec 2026: "separation should be between 2
  different shapes"). Verdict KLAYOUT_VS_DOC by that reading.
- ``K_DEEP_ONLY`` (KLayout-only, deep mode alone): KLayout deep reports a marker that KLayout flat on the same cut-out
  does not, nor Davinci. IHP NW.b1 (OpenTestChip R1 / R123): deep keeps pwell_block unmerged (its polygon splitting), so
  the L-shaped piece pairs with the nwell it encloses; GF180 M2.2b (caravel_18100003, the d36 port's deck): a corner pair
  whose partner lies inside the receiver's own merged shape. The doc: "merged semantics applies". KLAYOUT_VS_DOC. KLayout
  0.30.9 reports neither marker (deep or flat): on these scenes it answers as Davinci does.
- ``D_ONLY`` (Davinci-only, IHP NBL.d): the pwell_block region holding the nwell against a separate nBuLay finger; the
  triage found KLayout's `transparent` reports the same pairs (shielding). DOC_SILENT.

- ``K_WIDTH_PARTIAL_EDGES`` (GF180 CO.6a on the deck testcase contact_golden): KLayout's width condition pairs partial
  edges (the doc: without ``whole_edges`` the violating part is returned), Davinci's differ. DAVINCI_VS_DOC.
- GF180 deck testcases (the wafer-space ac7d869 deck the d36 port brings): MIM.1 / MIMTM.1 (a KLayout-only transparent
  pair across one merged metal shape, K_ONLY; KLayout 0.30.9 no longer reports the MIM.1 one) and LPW.3 (a KLayout-only
  box where the two decks spell the enclosure differently, DOC_SILENT).

The NW.b1 / NBL.* functions rebuild the deck's well derivations (CHIP, pwell, nBuLay_gen_nbulay, the nets) for a scene
that holds only the well layers; the GF180 Mn.2b functions are the wafer-space ac7d869 form the d36 port brings.

The doc quotes cite planning/release_1.4.0/kl_diff_tests/KLAYOUT_DOC_CONTRACTS.md (the %DRC% blocks of KLayout 0.30.14, as
quoted when the scenes were cut).

The table per rule (scenes, Davinci / KLayout deep item counts summed over the scenes, the verdicts, the layouts):

<!-- MINED-TABLE-BEGIN -->
| rule | scenes | gate markers covered | side | Davinci items | KLayout deep / flat items | verdicts | layouts |
|---|---|---|---|---|---|---|---|
| CO.6a | 3 | 3 | K:3 | 6 | 6 / 6 | AGREE 3 (decision 349: the scanner's first edge) | contact_golden |
| LPW.3 | 1 | 1 | K:1 | 0 | 1 / 1 | DOC_SILENT 1 | lvpwell_golden |
| M1.e | 279 | 1035 | D:279 | 2236 | 27 / 27 | DAVINCI_VS_DOC 279 | FMD_QNC_01_97_GHZ_LINEAR_TIA, FMD_QNC_03a_DC_to_130_GHz_TIA_Design, FMD_QNC_03b_2nd_Design_3_Stage, FMD_QNC_04_160GHz_LNA, +21 more |
| M1.f | 12 | 18 | D:8 K:4 | 16 | 4 / 4 | DAVINCI_VS_DOC 8, KLAYOUT_VS_DOC 4 | FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, FMD_QNC_10_8way_PA_180G, FMD_QNC_amps_filled |
| M2.2b | 1 | 4 | K:1 | 0 | 0 / 0 | KLAYOUT_VS_DOC 1 | caravel_18100003 |
| M2.e | 170 | 1055 | D:170 | 2129 | 1 / 1 | DAVINCI_VS_DOC 170 | CSA, FMD_QNC_01_97_GHZ_LINEAR_TIA, FMD_QNC_03b_2nd_Design_3_Stage, FMD_QNC_04_160GHz_LNA, +25 more |
| M2.f | 25 | 55 | D:25 | 50 | 0 / 0 | DAVINCI_VS_DOC 25 | FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, FMD_QNC_10_8way_PA_180G, FMD_QNC_60_GHZ_LA |
| M3.e | 105 | 150 | D:105 | 303 | 81 / 81 | DAVINCI_VS_DOC 105 | FMD_QNC_01_97_GHZ_LINEAR_TIA, FMD_QNC_03b_2nd_Design_3_Stage, FMD_QNC_04_160GHz_LNA, FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, +14 more |
| M3.f | 23 | 60 | D:23 | 50 | 0 / 0 | DAVINCI_VS_DOC 23 | FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, FMD_QNC_10_8way_PA_180G, FMD_QNC_60_GHZ_LA, FMD_QNC_mWATTBAT |
| M4.e | 45 | 85 | D:45 | 98 | 0 / 0 | DAVINCI_VS_DOC 45 | FMD_QNC_01_97_GHZ_LINEAR_TIA, FMD_QNC_03b_2nd_Design_3_Stage, FMD_QNC_04_160GHz_LNA, FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, +6 more |
| M4.f | 24 | 55 | D:24 | 48 | 0 / 0 | DAVINCI_VS_DOC 24 | FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, FMD_QNC_10_8way_PA_180G, FMD_QNC_60_GHZ_LA |
| M5.e | 53 | 97 | D:53 | 128 | 0 / 0 | DAVINCI_VS_DOC 53 | FMD_QNC_01_97_GHZ_LINEAR_TIA, FMD_QNC_03b_2nd_Design_3_Stage, FMD_QNC_04_160GHz_LNA, FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, +7 more |
| M5.f | 32 | 63 | D:32 | 74 | 2 / 2 | DAVINCI_VS_DOC 32 | FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz, FMD_QNC_10_8way_PA_180G, FMD_QNC_60_GHZ_LA, FMD_QNC_Cascode_160GHz_LNA, +1 more |
| MIM.1 | 1 | 1 | K:1 | 0 | 0 / 0 | KLAYOUT_VS_DOC 1 | mim_a_golden |
| MIMTM.1 | 1 | 1 | K:1 | 0 | 1 / 1 | KLAYOUT_VS_DOC 1 | mim_b_golden |
| NBL.d | 16 | 32 | D:16 | 32 | 0 / 0 | DOC_SILENT 16 | FMD_QNC_OpenTestChip_R1, FMD_QNC_OpenTestChip_R123 |
| NW.b1 | 2 | 2 | K:2 | 0 | 0 / 0 | KLAYOUT_VS_DOC 2 | FMD_QNC_OpenTestChip_R1, FMD_QNC_OpenTestChip_R123 |
| TM2.bR | 41 | 192 | D:41 | 420 | 0 / 0 | DAVINCI_VS_DOC 41 | FMD_QNC_10_8way_PA_180G, FMD_QNC_10_gps_lns_fill, FMD_QNC_11_SG13G2Top, FMD_QNC_Cascode_Doubler, +8 more |
<!-- MINED-TABLE-END -->
"""

import json
import pathlib

import klayout.db as kdb
import numpy as np
import pytest

import davinci

DATA = pathlib.Path(__file__).parent / "data" / "klayout_differences" / "mined"

# ---------------------------------------------------------------------------------------------------------------------
# The rules: the IHP deck's expressions (davinci_IHP_PDK rule_decks/**, values of rule_decks/sg13g2_tech_default.json),
# one function per rule, taking the scene's davinci.Layout and returning the rule's result layer.
# ---------------------------------------------------------------------------------------------------------------------


def _wide_line_separation(layer, width, value, length):
    """rule_decks/perf_logging.py timed_wide_line_separation: the layer against its own wide part (an opening)."""
    wide = layer.sized(-0.5 * width).sized(0.5 * width)
    return layer.separation(wide, value, projection_limits=davinci.projection_limits(length + 0.001, None))


METALS = {1: (8, 0), 2: (10, 0), 3: (30, 0), 4: (50, 0), 5: (67, 0)}


def _metal_e(n):
    """r5_16_metal1.py M1.e (M1_e 0.22, M1_e_w 0.3, M1_e_cr 1.0); r5_17_metaln.py Mn.e (Mn_e 0.24, Mn_e_w 0.39, Mn_e_cr 1.0)."""
    def rule(layout):
        if n == 1:
            return _wide_line_separation(layout.read_layer(*METALS[1]), 0.3, 0.22, 1.0)
        return _wide_line_separation(layout.read_layer(*METALS[n]), 0.39, 0.24, 1.0)
    return rule


def _metal_f(n):
    """r5_16_metal1.py M1.f (M1_f 0.6, M1_f_w 10.0, M1_f_cr 10.0); r5_17_metaln.py Mn.f (Mn_f 0.6, Mn_f_w 10.0, Mn_f_cr 10.0).

    The deck may open the wide part from the .e rule's wide part when ``openings_nest`` holds; that is the same set.
    """
    def rule(layout):
        return _wide_line_separation(layout.read_layer(*METALS[n]), 10.0, 0.6, 10.0)
    return rule


def tm2_br(layout):
    """r5_25_topmetal2.py TM2.bR (TM2_bR 5.0, TM2_bR_w 5.0, TM2_bR_cr 50.0): TopMetal2 outside the inductor."""
    topmetal2 = layout.read_layer(134, 0)
    wide = (topmetal2 - layout.read_layer(27, 0)).sized(-2.5).sized(2.5)
    return topmetal2.separation(wide, 5.0, projection_limits=davinci.projection_limits(50.0 + 0.001, None))


GF_METALS = {1: 34, 2: 36, 3: 42, 4: 46, 5: 81}


def _gf_metal_2b(n):
    """davinci_gf180 rule_decks/metal<n>.py Mn.2b in the wafer-space ac7d869 form (the d36 port): space to wide metal.

    metal<n> = drawn (datatype 0) joined with dummy (datatype 4); wide = what survives a 5 um shrink and regrow in x,
    then in y, AND the metal; the metal against it at 0.3 um, euclidean, without touching edges.
    """
    def rule(layout):
        metal = layout.read_layer(GF_METALS[n], 0).join(layout.read_layer(GF_METALS[n], 4))
        wide = metal.sized(-5, 0).sized(0, -5).sized(5, 0).sized(0, 5) & metal
        return metal.separation(wide, 0.3, metric=davinci.euclidean, without_touching_edges=True)
    return rule


def _ihp_wells(layout):
    """The IHP deck's well derivations as ihp_sg13g2.py builds them, for a scene holding only the well layers.

    CHIP is the layout's extent over the layers read (the deck reads every layer it defines first); pwell = CHIP less
    pwell_block, NWell and the DigiSub gap; nBuLay_gen_nbulay = NWell opened by 1.495 um and grown back by 0.495 um, less
    nBuLay block and Res, joined with nBuLay; the nets of the deck's connectivity restricted to what a well-only scene
    holds (nBuLay - nBuLay_gen_nbulay - NWell: every other connected layer is empty in the scene).
    """
    nwell, nbulay = layout.read_layer(31, 0), layout.read_layer(32, 0)
    nbulay_block, pwell_block = layout.read_layer(32, 21), layout.read_layer(46, 21)
    res, digisub = layout.read_layer(24, 0), layout.read_layer(60, 0)
    chip = layout.extent.to_polygon_set().sized(0.0)
    digisub_gap = digisub - digisub.sized(-1 / 1000.0)
    pwell = ((chip - pwell_block) - nwell) - digisub_gap
    nbulay_gen = (nwell.sized(-1.495).sized(0.495) - nbulay_block.join(res)).join(nbulay)
    connectivity = layout.connectivity()
    connectivity.connect(nbulay, nbulay_gen)
    connectivity.connect(nbulay_gen, nwell)
    return {"nwell": nwell, "pwell_block": pwell_block, "pwell": pwell, "nbulay_gen": nbulay_gen,
            "connectivity": connectivity}


def nw_b1(layout):
    """r5_1_nwell.py NW.b1 (NW_b1 1.8): PWell width between NWell regions of different nets."""
    w = _ihp_wells(layout)
    nwell_nets = w["connectivity"].nets(w["nwell"])
    l1 = nwell_nets.space(1.8, prop_constraint=davinci.props_ne).polygons()
    l2 = w["pwell_block"].interacting(w["nwell"]).separation(w["nwell"], 1.8, davinci.without_touching_edges).polygons()
    return l1.join(l2) & w["pwell"]


def nbl_c(layout):
    """r5_3_nbulay.py NBL.c (NBL_c 3.2): PWell width between nBuLay regions of different nets."""
    w = _ihp_wells(layout)
    nbl_nets = w["connectivity"].nets(w["nbulay_gen"])
    l1 = nbl_nets.space(3.2, prop_constraint=davinci.props_ne).polygons()
    l2 = w["pwell_block"].interacting(w["nbulay_gen"]).separation(
        w["nbulay_gen"], 3.2, davinci.without_touching_edges, metric=davinci.euclidean).polygons()
    return l1.join(l2) & w["pwell"]


def nbl_d(layout):
    """r5_3_nbulay.py NBL.d (NBL_d 2.2): PWell width between nBuLay and NWell of different nets."""
    w = _ihp_wells(layout)
    nbl_nets = w["connectivity"].nets(w["nbulay_gen"])
    nwell_nets = w["connectivity"].nets(w["nwell"])
    l1 = nbl_nets.separation(nwell_nets, 2.2, prop_constraint=davinci.props_ne).polygons()
    l2 = w["pwell_block"].interacting(w["nwell"]).separation(
        w["nbulay_gen"], 2.2, davinci.without_touching_edges, metric=davinci.euclidean).polygons()
    return l1.join(l2) & w["pwell"]


def gf_co_6a(layout):
    """davinci_gf180 rule_decks/contact.py CO.6a (the d36 port): a contact near a < 0.34 um metal1 line end.

    The condition is metal1's width below 0.34 um + one dbu (0.341 on these 1 nm scenes) over at least 0.24 um on both
    edges; the line ends are metal1's edges up to 0.34 um long touching both condition edges, less those edges; the
    contacts near a line end are checked to be enclosed by it by 0.06 um (projection).
    """
    metal1 = layout.read_layer(34, 0).join(layout.read_layer(34, 4))
    contact = layout.read_layer(33, 0)
    cond = metal1.width(0.34 + 0.001).with_length(0.24, None, both=True)
    edge1, edge2 = cond.first_edges(), cond.second_edges()
    eol = metal1.to_edges().with_length(None, 0.34).interacting(edge1).interacting(edge2) - edge1 - edge2
    near = contact.interacting(eol.extended(0.06, 0.06, 0.06, 0.06))
    return near.to_edges().enclosed(eol, 0.06, metric=davinci.projection)


def _gf_mim_bottom_plate(metal_layer):
    """davinci_gf180 rule_decks/mim_a.py MIM.1 / mim_b.py MIMTM.1: the bottom-plate metal against the MiM virtual bottom
    plate (FuseTop 75/0 grown by 1.06 um AND the metal that touches it), 1.2 um, transparent."""
    def rule(layout):
        metal = layout.read_layer(metal_layer, 0).join(layout.read_layer(metal_layer, 4))
        fusetop = layout.read_layer(75, 0)
        virtual = fusetop.sized(1.06) & metal.interacting(fusetop)
        return metal.separation(virtual, 1.2, transparent=True)
    return rule


def gf_lpw_3(layout):
    """davinci_gf180 rule_decks/lvpwell.py LPW.3 (2.5 um): DNWELL (12/0) encloses LVPWELL (204/0)."""
    lvpwell, dnwell = layout.read_layer(204, 0), layout.read_layer(12, 0)
    enclosure = lvpwell.enclosed(dnwell, 2.5, metric=davinci.euclidean).polygons(0.001)
    return enclosure.join(lvpwell.not_outside(dnwell) - dnwell)


RULES = {f"M{n}.e": _metal_e(n) for n in METALS}
RULES.update({f"M{n}.f": _metal_f(n) for n in METALS})
RULES["TM2.bR"] = tm2_br
RULES.update({f"M{n}.2b": _gf_metal_2b(n) for n in GF_METALS})
RULES.update({"NW.b1": nw_b1, "NBL.c": nbl_c, "NBL.d": nbl_d, "CO.6a": gf_co_6a})
RULES["LPW.3"] = gf_lpw_3
RULES["MIM.1"] = _gf_mim_bottom_plate(36)     # option A: metal2
RULES["MIMTM.1"] = _gf_mim_bottom_plate(46)   # option B, variant C (5LM): the metal under the top metal, metal4


# ---------------------------------------------------------------------------------------------------------------------
# The scenes
# ---------------------------------------------------------------------------------------------------------------------


def scenes():
    return sorted(DATA.glob("*/*/*.json"))


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_scene(path, scene):
    """The scene's polygons as a one-cell GDS (cell MINI, the scene's dbu)."""
    ly = kdb.Layout()
    ly.dbu = scene["dbu"]
    top = ly.create_cell("MINI")
    for spec, polygons in scene["layers"].items():  # loop-ok: fixture
        index = ly.layer(*(int(v) for v in spec.split("/")))
        for points in polygons:  # loop-ok: fixture
            top.shapes(index).insert(kdb.Polygon([kdb.Point(x, y) for x, y in points]))
    ly.write(str(path))
    return str(path)


def items_of(result):
    """A rule's answer as items in dbu: an edge pair [[x1, y1, x2, y2], [x1, y1, x2, y2]]; a polygon its hull's vertices
    [[x, y], ...] in KLayout's normal form (start point and orientation as klayout.db.Polygon gives them)."""
    try:
        arr = result.edge_pair_array
    except TypeError:   # a polygon layer
        out = []
        for k in range(len(result)):  # loop-ok: a handful of markers per scene
            hull = kdb.Polygon([kdb.Point(int(x), int(y)) for x, y in result.vertices_of(k).tolist()])
            out.append([[pt.x, pt.y] for pt in hull.each_point_hull()])
        return sorted(out)
    cols = np.column_stack([np.asarray(getattr(arr, c), dtype=np.int64)
                            for c in ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")])
    return sorted([[row[:4], row[4:]] for row in cols.tolist()])


def unmatched(got, want, tol=1):
    """The items of ``got`` and of ``want`` that have no partner on the other side within ``tol`` dbu (one to one)."""
    flat_want = [np.asarray(sum(w, []), dtype=np.int64) for w in want]
    used = [False] * len(want)
    extra = []
    for g in got:  # loop-ok: a handful of items per scene
        gv = np.asarray(sum(g, []), dtype=np.int64)
        for k, wv in enumerate(flat_want):  # loop-ok: a handful of items per scene
            if not used[k] and gv.shape == wv.shape and np.abs(gv - wv).max() <= tol:
                used[k] = True
                break
        else:
            extra.append(g)
    missing = [w for k, w in enumerate(want) if not used[k]]
    return extra, missing


SCENES = scenes()


@pytest.mark.parametrize("path", SCENES, ids=[p.stem for p in SCENES])
def test_mined_scene(path, tmp_path):
    scene = load(path)
    layout = davinci.Layout(write_scene(tmp_path / "scene.gds", scene))
    got = items_of(RULES[scene["rule"]](layout))
    want = scene["davinci"]["items"]
    extra, missing = unmatched(got, want)
    kl = scene["klayout"]
    assert not extra and not missing and len(got) == len(want), (
        f"{scene['id']} ({scene['rule']}, {scene['source']['layout']} at {scene['source']['marker_um']}): Davinci "
        f"{len(got)} item(s), stored {len(want)}; not stored {extra[:3]}, not found {missing[:3]}. KLayout "
        f"{kl['version']}: deep {kl['deep']['count']}, flat {kl['flat']['count']}. Doc verdict "
        f"{scene['doc']['verdict']}: {scene['doc']['expectation']}")


def test_every_scene_names_a_rule_of_this_module():
    assert SCENES, "no mined scene"
    assert {load(p)["rule"] for p in SCENES} <= set(RULES)
