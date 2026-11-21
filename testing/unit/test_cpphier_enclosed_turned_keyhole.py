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
"""``enclosed`` on the hierarchical pass against a derived layer with holes, in all eight orientations.

The pass takes a derived enclosing layer as the rings of its merged region
in the top cell's frame, each hole joined to its hull by a keyhole cut, and
clips them near every subject shape. B below is a 3000 x 2000 box with two
holes: a long bar (200..2800, 200..400) and a narrow slot (1500..1540,
1500..1800); A is a box 70 dbu above the bar. In the orientations that put
the slot to the right of the bar's top edge in the top cell's frame (the
cell turned by 270 degrees, or mirrored and turned by 90), the slot's cut
runs left onto that edge and lands on it at a vertex. The window around A
holds that landing but not the slot, and the clip kept the landing as a
vertex on a straight edge: the bar's edge was read as two, and the one pair
KLayout reports came back as two overlapping partial pairs. Found on random
scenes of ~900 boxes with a derived layer around them, 2 surplus and 1
missing pair of 4,332, only in those two orientations.

The oracle is KLayout 0.30.9's ``inside_check(B, 90)`` on the layout read
flat and merged, stored per orientation; the flat route is held to the same
answer.
"""

import numpy as np
import pytest

import _gdsgen as g

import davinci
from davinci import _cpphier
from davinci.settings import settings

# THE ROUTE IS THE HOST: the pass and the flat check read here are the C++ route's.
pytestmark = pytest.mark.host

A_BOX = [(300, 470), (2700, 470), (2700, 770), (300, 770)]
# B as KLayout 0.30.9's GDS writer stores it: one ring, each hole cut in
# along its own top row from the hull's left edge
B_RING = [(0, 0), (0, 400), (200, 400), (200, 200), (2800, 200), (2800, 400), (0, 400),
          (0, 1800), (1500, 1800), (1500, 1500), (1540, 1500), (1540, 1800), (0, 1800),
          (0, 2000), (3000, 2000), (3000, 0)]
ORIGIN = (100000, 50000)

# KLayout 0.30.9: A.inside_check(B, 90), A and B read flat from TOP and merged;
# per (angle, reflect) of the placement, its pairs (each two edges, sorted)
KLAYOUT = {
    (0, False): [((102700, 50470, 100300, 50470), (102757, 50400, 100243, 50400))],
    (90, False): [((99530, 52700, 99530, 50300), (99600, 52757, 99600, 50243))],
    (180, False): [((97243, 49600, 99757, 49600), (97300, 49530, 99700, 49530))],
    (270, False): [((100400, 47243, 100400, 49757), (100470, 47300, 100470, 49700))],
    (0, True): [((100243, 49600, 102757, 49600), (100300, 49530, 102700, 49530))],
    (90, True): [((100400, 50243, 100400, 52757), (100470, 50300, 100470, 52700))],
    (180, True): [((99700, 50470, 97300, 50470), (99757, 50400, 97243, 50400))],
    (270, True): [((99530, 49700, 99530, 47300), (99600, 49757, 99600, 47243))],
}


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


def _placed(tmp_path, orientation):
    """Cell C holding A (layer 1) and B (layer 2), placed once in TOP in ``orientation``."""
    angle, reflect = orientation
    cell = g.structure("C", g.boundary(1, 0, A_BOX) + g.boundary(2, 0, B_RING))
    top = g.structure("TOP", g.sref("C", ORIGIN[0], ORIGIN[1], reflect=reflect,
                                    angle=float(angle) if angle else None))
    path = tmp_path / f"slot_and_bar_{angle}_{int(reflect)}.gds"
    path.write_bytes(g.library(cell + top))
    return str(path)


def _pairs(answer):
    """An edge-pair answer as the sorted list of its pairs, each its two edges in sorted order."""
    a = answer.edge_pair_array
    cols = [np.asarray(c).tolist()
            for c in (a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)]  # loop-ok: eight
    return sorted(tuple(sorted((tuple(r[:4]), tuple(r[4:])))) for r in zip(*cols))  # loop-ok: a few pairs


@pytest.mark.parametrize("route", ["hierarchical", "flat"])
@pytest.mark.parametrize("orientation", list(KLAYOUT), ids=lambda o: f"{o[0]}{'m' if o[1] else ''}")
def test_enclosed_is_klayouts_pair_for_pair(tmp_path, cpp, orientation, route):
    """Every orientation, both routes: KLayout's one pair, never split at the slot's cut.

    Both layers are derived (``read - nothing``), so the pass takes B as the
    keyhole rings of its merged region; the hierarchical route's answer is
    the pass's (counted).
    """
    path = _placed(tmp_path, orientation)
    hierarchical = route == "hierarchical"
    was = _cpphier.set_enabled(hierarchical)
    try:
        layout = davinci.Layout(path)
        nothing = layout.read_layer(39, 0)
        a = layout.read_layer(1, 0) - nothing
        b = layout.read_layer(2, 0) - nothing
        before = _cpphier.route_counts()["hier"].get("enclosed", 0)
        got = _pairs(a.enclosed(b, 0.09, metric=davinci.euclidean))
        after = _cpphier.route_counts()["hier"].get("enclosed", 0)
    finally:
        _cpphier.set_enabled(was)
    assert (after == before + 1) == hierarchical, "the route the test names answered"
    assert got == KLAYOUT[orientation]
