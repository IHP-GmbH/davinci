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
"""The merge snaps a vertex within half a dbu of a sloped edge onto the edge, as KLayout does (decision 309).

KLayout's merge finds every crossing and every vertex that lies within half a
dbu of an edge BEFORE it merges, and cuts the edges there (its edge processor;
the rule is written out in ``src/kernel/geometry/merge_snap.hpp``). Davinci's
exact union kept such an edge whole. Every scene here is a handful of
polygons in dbu, merged, and compared with KLayout 0.30.14's merged polygons
(``db::EdgeProcessor::merge_p2p``, measured once on 07 Dec 2026) as point
sets.

The scenes are built around the FMD_QNC_10 case of
``test_klayout_differences`` (``d_angle45``): the near-vertical edge
(0,0)-(10,440) of a wide polygon and a box whose corner lies 0.45 dbu INSIDE
that edge, where KLayout cuts the edge at the corner -- because the edge's
end (10,440) lies on the box's side, and the box's corner is the first of the
four ends that the slanted edge holds within half a dbu. The rule is
order-dependent (which edge is the smaller in KLayout's point order), so the
eight symmetries of the scene are pinned: four snap, four keep the edge whole.
"""
import numpy as np
import pytest

import davinci
import _gdsgen

BIG = [(-35, -440), (0, 0), (10, 440), (15010, 440), (15010, -440)]
BOX = [(10, 420), (10, 5420), (15010, 5420), (15010, 420)]
BIG_MERGED = [BIG]
SNAPPED = [[(-35, -440), (0, 0), (10, 420), (10, 5420), (15010, 5420), (15010, -440)]]

SYMMETRIES = {
    "id": lambda x, y: (x, y), "mx": lambda x, y: (-x, y), "my": lambda x, y: (x, -y), "mxy": lambda x, y: (-x, -y),
    "swap": lambda x, y: (y, x), "swap_mx": lambda x, y: (-y, x), "swap_my": lambda x, y: (y, -x),
    "swap_mxy": lambda x, y: (-y, -x),
}
# KLayout 0.30.14 on the eight images of d_angle45: the edge is cut where the slanted edge is the smaller edge
# (its start (0,0) before the box corner in KLayout's y-then-x point order), kept whole where the box side is.
SYMMETRY_SNAPS = {"id": True, "mx": True, "my": False, "mxy": False,
                  "swap": True, "swap_mx": True, "swap_my": False, "swap_mxy": False}

# scene -> (rings, KLayout 0.30.14's merged rings)
SCENES = {
    # the fixture: the corner (10,420) 0.4544 dbu inside the edge; the box side holds the edge's end (10,440)
    "corner_inside": ([BIG, BOX], SNAPPED),
    # the controls of test_klayout_differences
    "corner_on_edge": ([BIG, [(9, 396), (9, 5396), (15010, 5396), (15010, 396)]],
                       [[(-35, -440), (0, 0), (9, 396), (9, 5396), (15010, 5396), (15010, -440)]]),
    "corner_outside": ([BIG, [(9, 420), (9, 5420), (15010, 5420), (15010, 420)]],
                       [[(-35, -440), (0, 0), (10, 420), (9, 420), (9, 5420), (15010, 5420), (15010, -440)]]),
    # the bound: 0.49989 dbu inside snaps, 0.5226 does not
    "corner_inside_0_4999": ([BIG, [(10, 418), (10, 5420), (15010, 5420), (15010, 418)]],
                             [[(-35, -440), (0, 0), (10, 418), (10, 5420), (15010, 5420), (15010, -440)]]),
    "corner_inside_0_52": ([BIG, [(10, 417), (10, 5420), (15010, 5420), (15010, 417)]],
                           [[(-35, -440), (0, 0), (10, 440), (10, 5420), (15010, 5420), (15010, -440)]]),
    # a corner 1.4 dbu off the edge: the exact union
    "corner_clear": ([BIG, [(11, 420), (11, 5420), (15010, 5420), (15010, 420)]],
                     [[(-35, -440), (0, 0), (10, 440), (11, 440), (11, 5420), (15010, 5420), (15010, -440)]]),
    # the box swallowed (its side ends below the edge's end): no cut
    "box_inside": ([BIG, [(10, 420), (10, 430), (15010, 430), (15010, 420)]], BIG_MERGED),
    # the near corner alone is a weak attractor: an exact vertex elsewhere on the edge promotes it ...
    "attractor_promoted_by_vertex": (
        [BIG, [(10, 420), (10, 430), (15010, 430), (15010, 420)], [(5, 220), (-100, 300), (-100, 200)]],
        [[(-35, -440), (0, 0), (5, 220), (-100, 200), (-100, 300), (5, 220), (10, 420), (10, 440), (15010, 440),
          (15010, -440)]]),
    # ... and so does a crossing far from it
    "attractor_promoted_by_crossing": (
        [BIG, [(10, 420), (10, 430), (15010, 430), (15010, 420)], [(-100, 100), (-100, 300), (200, 200)]],
        [[(-35, -440), (0, 0), (3, 134), (-100, 100), (-100, 300), (6, 265), (10, 420), (10, 440), (15010, 440),
          (15010, -440)]]),
    # ... but a crossing on another edge does not
    "attractor_kept_weak": ([BIG, [(10, 420), (16000, 420), (16000, 430)]],
                            [[(-35, -440), (0, 0), (10, 440), (15010, 440), (15010, 429), (16000, 430), (16000, 420),
                              (15010, 420), (15010, -440)]]),
    # two sloped edges, each polygon's vertex near the other's edge: the crossing (10,421) and the promoted corner
    "mutually_near": ([[(0, 0), (10, 440), (15010, 440), (15010, 0)], [(10, 420), (-3000, 10000), (15010, 10000), (15010, 420)]],
                      [[(0, 0), (10, 420), (10, 421), (-3000, 10000), (15010, 10000), (15010, 0)]]),
    # a corner near a 45-degree edge sits at the pixel-corner distance (0.707): never cut; the real crossings are
    "near_45_falling": ([[(0, 0), (1000, 0), (0, 1000)], [(500, 499), (500, 2000), (2000, 2000), (2000, 499)]],
                        [[(0, 0), (0, 1000), (500, 500), (500, 2000), (2000, 2000), (2000, 499), (501, 499), (1000, 0)]]),
    "near_45_rising": ([[(0, 0), (1000, 1000), (1000, 0)], [(501, 500), (-2000, 500), (-2000, 2000), (501, 2000)]],
                       [[(0, 0), (500, 500), (-2000, 500), (-2000, 2000), (501, 2000), (501, 501), (1000, 1000),
                         (1000, 0)]]),
    # a vertex on an axis-parallel edge: exact, nothing moves
    "vertex_on_axis_edge": ([[(0, 0), (1000, 0), (1000, 1000), (0, 1000)], [(500, 1000), (500, 2000), (600, 2000), (600, 1000)]],
                            [[(0, 0), (0, 1000), (500, 1000), (500, 2000), (600, 2000), (600, 1000), (1000, 1000), (1000, 0)]]),
    # the crossing of a box edge with the slanted edge rounds to the nearest grid point, a tie downwards:
    # x = 9.5 at y = 418 -> 9 (the corner itself), x = 9.545 at y = 420 -> 10
    "crossing_tie_rounds_down": ([BIG, [(9, 418), (9, 5420), (15000, 5420), (15000, 418)]],
                                 [[(-35, -440), (0, 0), (9, 418), (9, 5420), (15000, 5420), (15000, 440), (15010, 440),
                                   (15010, -440)]]),
}
for _name, _f in SYMMETRIES.items():
    _rings = [[_f(*p) for p in BIG], [_f(*p) for p in BOX]]
    _want = SNAPPED if SYMMETRY_SNAPS[_name] else [BIG + []]
    SCENES["symmetry_" + _name] = (_rings, [[_f(*p) for p in ring] for ring in _want])
    if not SYMMETRY_SNAPS[_name]:
        SCENES["symmetry_" + _name] = (_rings, [[_f(*p) for p in
                                                 [(-35, -440), (0, 0), (10, 440), (10, 5420), (15010, 5420), (15010, -440)]]])


def transformed(rings, f, dx=0, dy=0):
    """The rings under a point map, then shifted."""
    return [[(f(*p)[0] + dx, f(*p)[1] + dy) for p in ring] for ring in rings]


def write_gds(path, rings):
    """The rings on layer 1/0 of one cell, dbu 1 nm."""
    body = b"".join(_gdsgen.boundary(1, 0, [tuple(p) for p in ring]) for ring in rings)
    with open(path, "wb") as handle:
        handle.write(_gdsgen.library(_gdsgen.structure("TOP", body)))
    return path


def point_sets(layer):
    """A polygon layer's rings as sorted point lists, sorted: the engines start a ring at different points."""
    return sorted(sorted(tuple(int(v) for v in pt) for pt in layer.vertices_of(i).astype(np.int64).tolist())
                  for i in range(layer.size))  # loop-ok: rows


def merged_of(tmp_path, rings, name="scene"):
    layout = davinci.Layout(write_gds(str(tmp_path / f"{name}.gds"), rings))
    return point_sets(layout.read_layer(1, 0).merged())


def as_point_sets(rings):
    return sorted(sorted(tuple(p) for p in ring) for ring in rings)


@pytest.mark.parametrize("name", sorted(SCENES))
def test_merged_as_klayout(tmp_path, name):
    rings, want = SCENES[name]
    assert merged_of(tmp_path, rings, name) == as_point_sets(want)


def test_the_edge_layer_follows(tmp_path):
    """The fixture's rule: the edges of the merged layer end at the box corner, as KLayout's."""
    layout = davinci.Layout(write_gds(str(tmp_path / "edges.gds"), [BIG, BOX]))
    got = layout.read_layer(1, 0).to_edges().without_angle(0, True).without_angle(45, True).without_angle(90, True)
    arr = got.edge_array
    rows = sorted(np.column_stack([np.asarray(getattr(arr, c), dtype=np.int64)
                                   for c in ("x1", "y1", "x2", "y2")]).tolist())
    assert rows == [[-35, -440, 0, 0], [0, 0, 10, 420]]


@pytest.mark.parametrize("shielded", [False, True])
@pytest.mark.parametrize("rings,distance,angle,zero,counts", [
    pytest.param([[(8510, 13407), (8369, 13350), (8193, 13242), (9155, 11273)],
                  [(9044, 11632), (10790, 10835), (10694, 10690)]],
                 500, 90, "touching", (11, 9), id="one-dbu-shield"),
    pytest.param([[(8426, 3847), (8426, 4065), (8630, 4065), (8630, 3847)],
                  [(8789, 4468), (7673, 4265), (7993, 4599)],
                  [(10211, 5231), (10017, 5634), (8051, 5552), (8333, 3987)],
                  [(6762, 4608), (8131, 4234), (7155, 3697)]],
                 60, 135, "never", (13, 13), id="half-dbu-shield-crossing"),
])
def test_shield_at_snapped_crossings(tmp_path, shielded, rings, distance, angle, zero, counts, request):
    """Compare cyclic boundaries and directed width markers in two reductions of seed 31."""
    import klayout.db as db
    from davinci import cpproute

    layout = davinci.Layout(write_gds(str(tmp_path / "crossings.gds"), rings))
    merged = layout.read_layer(1, 0).merged()
    reference = db.Region()
    for ring in rings:
        reference.insert(db.Polygon([db.Point(*p) for p in ring]))
    reference.merge()
    assert merged.size == reference.count() == 1
    # Compare the cyclic walk, including both visits to the touching point.
    # Distinct visits are legal. Consecutive duplicates would add a point edge.
    vertices = list(map(tuple, merged.vertices_of(0).tolist()))
    expected = [(p.x, p.y) for p in next(reference.each()).each_point_hull()]
    start = vertices.index(expected[0])
    assert vertices[start:] + vertices[:start] == expected
    assert all(p != vertices[i - 1] for i, p in enumerate(vertices))

    region = cpproute.region_of(merged)
    budget = 1 << 30 if request.config.getoption("--device") == "gpu" else 0
    cols = region.distance_pairs(None, "material", "material", "intra", distance, False, False,
                                 "square", angle, zero, 0, -1, shielded, False, True,
                                 lane_budget=budget)
    rows = sorted(sorted((row[:4], row[4:])) for row in zip(*cols))
    mode = (db.ZeroDistanceMode.NeverIncludeZeroDistance if zero == "never"
            else db.ZeroDistanceMode.IncludeZeroDistanceWhenTouching)
    pairs = reference.width_check(distance, False, db.Region.Square, angle, None, None, shielded,
                                  zero_distance_mode=mode)
    expected_rows = sorted(sorted((edge.p1.x, edge.p1.y, edge.p2.x, edge.p2.y)
                                  for edge in (pair.first, pair.second)) for pair in pairs.each())
    assert len(expected_rows) == counts[shielded]
    assert rows == expected_rows


FIELD = []
for _k in range(40):
    _f = SYMMETRIES["id"] if _k % 2 == 0 else SYMMETRIES["my"]
    FIELD.extend(transformed([BIG, BOX], _f, dx=_k * 20000))
FIELD_WANT = []
for _k in range(40):
    _f = SYMMETRIES["id"] if _k % 2 == 0 else SYMMETRIES["my"]
    FIELD_WANT.extend(transformed(SNAPPED if _k % 2 == 0 else
                                  [[(-35, -440), (0, 0), (10, 440), (10, 5420), (15010, 5420), (15010, -440)]],
                                  _f, dx=_k * 20000))


@pytest.mark.parametrize("threads", [1, 4])
def test_thread_invariance(tmp_path, threads):
    """Forty copies of the scene, alternately mirrored: the same answer on one thread and on four."""
    before = davinci.settings.threads
    davinci.settings.threads = threads
    try:
        got = merged_of(tmp_path, FIELD, f"field{threads}")
    finally:
        davinci.settings.threads = before
    assert got == as_point_sets(FIELD_WANT)
