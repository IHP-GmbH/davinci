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
"""The C++ distance checks' pair rules against stored KLayout 0.30.9 answers.

``data/pair_rules/klayout_0_30_9.json`` holds scenes -- one or two layers
of small polygons, a check, its value and its options -- and KLayout
0.30.9's edge pairs for each (``Region.<check>_check`` on the merged
polygons). The scenes are

* the twins of the distance specification: gaps at the rule, corners at
  the rule, every zero-distance mode on kissing and abutting shapes, angle
  limits at 44/45/46 degrees, projection windows at their bounds, full and
  partial shields, half-dbu ties on slanted edges, a part starting at the
  partner's line, the E-shaped width, enclosing / enclosed / overlap;
* touching configurations under every zero-distance mode at angle limits 90
  and 180 (a vertex on an edge, on a corner, poking through it, from
  behind; boxes standing on an edge; tip-to-tip triangles; an L);
* a shield meeting both connectors of a marker at one grid point while
  starting on the line of one of them (``A1 ...``): which connector that
  is depends on the marker's quadrilateral being oriented clockwise, and
  KLayout keeps the marker;
* random scenes on a 20-80 dbu grid -- every check, metric, angle limit,
  projection window, zero-distance mode, shielding and ``whole_edges`` --
  where ties and touching are frequent.

Each scene is stored as KLayout's MERGED polygons (holes as keyholes), so
the kernels get exactly the polygons KLayout checked -- this module is about
the pair rules, not the merge. It runs through ``davinci._kernel`` (the
C++ route's kernels, the pair rules among them) and must give KLayout's
pairs exactly, as a multiset; a single-layer pair is compared lesser edge
first. The fixture's ``generator`` field names the script that made it.
"""

import collections
import json
import os

import numpy as np
import pytest

from davinci import _kernel

# The kernels have no device path.
pytestmark = pytest.mark.host

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pair_rules", "klayout_0_30_9.json")

#: check -> (subject faces, partner faces, pool, different polygons)
CHECKS = {"width": ("material", "material", "intra", False),
          "notch": ("empty", "empty", "intra", False),
          "isolated": ("empty", "empty", "self", True),
          "space": ("empty", "empty", "self", False),
          "separation": ("empty", "empty", "two_layer", True),
          "overlap": ("material", "material", "two_layer", True),
          "enclosing": ("material", "empty", "two_layer", True),
          "enclosed": ("empty", "material", "two_layer", True)}


def _cases():
    """The stored scenes.

    Returns
    -------
    list of dict
        ``name``, ``scene`` and KLayout's ``pairs``.
    """
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)["cases"]


def _region(polys, key):
    """A merged flat-engine region of vertex lists, each made clockwise.

    Parameters
    ----------
    polys : list of list
        Polygons as ``[x, y]`` vertex lists, either orientation.
    key : int
        The layer key.

    Returns
    -------
    davinci._kernel.Region
        The merged region.
    """
    rings = []
    for poly in polys:                                     # loop-ok: fixture
        area2 = sum(poly[i][0] * poly[i - 1][1] - poly[i - 1][0] * poly[i][1]
                    for i in range(len(poly)))             # loop-ok: fixture
        rings.append(poly if area2 >= 0 else poly[::-1])
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)        # loop-ok: fixture
    return _kernel.Region.from_rings(key, xs, ys, sizes)


def _multiset(rows, symmetric):
    """Edge pairs as a multiset of 8-tuples.

    Parameters
    ----------
    rows : iterable of sequence
        Pairs as first x1 y1 x2 y2, second x1 y1 x2 y2.
    symmetric : bool
        Write each pair lesser edge first (start y, start x, end y, end x).

    Returns
    -------
    collections.Counter
        The pairs.
    """
    out = collections.Counter()
    for row in rows:                                       # loop-ok: fixture
        first, second = tuple(row[:4]), tuple(row[4:])
        if symmetric and (second[1], second[0], second[3], second[2]) < (first[1], first[0], first[3], first[2]):
            first, second = second, first
        out[first + second] += 1
    return out


def _route_pairs(scene):
    """The C++ kernels' pairs for one scene.

    Parameters
    ----------
    scene : dict
        ``check``, ``a``, ``b``, ``d`` and ``opts`` as stored.

    Returns
    -------
    collections.Counter
        The pairs, as :func:`_multiset` writes them.
    """
    faces_a, faces_b, pool, different = CHECKS[scene["check"]]
    opts = scene["opts"]
    subject = _region(scene["a"], 1 << 16)
    other = _region(scene["b"], 2 << 16) if pool == "two_layer" else None
    high = opts.get("hi")
    cols = subject.distance_pairs(
        other, faces_a, faces_b, pool, scene["d"], False, different, opts.get("metric", "euclidian"),
        float(opts.get("angle", 90.0)), opts.get("zd", "touching"), int(opts.get("lo") or 0),
        int(high) if high is not None else -1, bool(opts.get("shielded", True)), bool(opts.get("whole", False)),
        False)
    return _multiset((cols[:, k].tolist() for k in range(cols.shape[1])),   # loop-ok: fixture
                     pool != "two_layer")


#: KLayout 0.30.9's pairs the kernels do not give. The scene was re-run on
#: KLayout 0.30.9 on 15 Dec 2026 and its pairs regenerated from the output;
#: the difference is recorded, not waived.
DAVINCI_DIFFERS = {
    "random seed 13 scene 18": "KI-U-06 (docs/KNOWN_DIFFERENCES.md): space(25), square metric: KLayout 0.30.9's one-layer space check reads the "
                               "merged polygons' edges through its edge merge, which joins (15,10)-(16,9) and "
                               "(16,9)-(17,7) into one edge (15,10)-(17,7) -- the shared vertex lies 0.28 dbu off "
                               "the joined line -- and gives 6 pairs on it; the kernels keep the polygon's two "
                               "edges and give 8 (isolated_check and raw semantics keep them too, 3 pairs there)",
}


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_the_pairs_are_klayouts(case, request):
    if case["name"] in DAVINCI_DIFFERS:
        request.applymarker(pytest.mark.xfail(strict=True, reason=DAVINCI_DIFFERS[case["name"]]))
    scene = case["scene"]
    want = _multiset(case["pairs"], CHECKS[scene["check"]][2] != "two_layer")
    got = _route_pairs(scene)
    assert got == want, (f"KLayout only {sorted((want - got).elements())}, "
                         f"route only {sorted((got - want).elements())}")


def test_a_shield_starting_on_a_connector_keeps_the_marker():
    # Box (0,0,100,100) and triangle (129,146),(151,117),(243,146), space(59)
    # at angle limit 180. The triangle's edge from (151,117) meets both
    # connectors of the marker (97,100 -> 100,100) | (156,119 -> 151,117) at
    # the grid point (151,117) and starts on the line of the connector that
    # runs from S's end to F's start once the quadrilateral is oriented
    # clockwise -- so it does not hide the marker. Named on the unoriented
    # quadrilateral, the connectors swap and the marker is dropped.
    case = next(c for c in _cases() if c["name"].startswith("A1 "))     # loop-ok: fixture
    marker = (97, 100, 100, 100, 156, 119, 151, 117)
    assert marker in {tuple(p) for p in case["pairs"]}            # loop-ok: fixture
    assert _route_pairs(case["scene"])[marker] == 1


def test_the_fixture_reaches_every_check_and_option():
    cases = _cases()
    seen = {c["scene"]["check"] for c in cases}                          # loop-ok: fixture
    options = collections.Counter(k for c in cases for k in c["scene"]["opts"])  # loop-ok: fixture
    assert seen == set(CHECKS)
    for key in ("metric", "angle", "lo", "hi", "shielded", "whole", "zd"):  # loop-ok: fixed
        assert options[key] >= 10, key
    assert sum(1 for c in cases if c["pairs"]) >= 300                    # loop-ok: fixture
