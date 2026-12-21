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
"""Growths of rectilinear, star, convex and mixed scenes held to KLayout 0.30.9 exactly (DECISIONS W328).

Random scenes with fixed seeds -- overlapping box clusters (L / T / U shapes),
stars (sloped edges, a concave joint at every inner point), convex polygons and
all of them mixed and overlapping -- sized in three corner modes by three
amounts, each answer compared with klayout.db's ``Region.sized`` vertex for
vertex after merging. Every case is KLayout's: the sloped growths since the
sizer takes the reference's own contours and merges each polygon's on its
own before merging the polygons' answers (W328, 15 Dec 2026; the 36 sloped
cases listed in KNOWN_MISSES until then missed by 1 to 626 dbu^2).
KNOWN_MISSES stays as the mechanism: a case added to it is xfail-strict.
"""

import math
import random

import klayout.db as db
import pytest

import davinci
from davinci.settings import settings
from hiercorpus.compare import kl_snapshot, snapshot

pytestmark = [pytest.mark.host]

#: The engine's corner modes; KLayout's mode number is the index.
MODES = ["diamond_limit", "octagon_limit", "square_limit", "acute_limit", "no_limit"]


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    monkeypatch.setattr(settings, "threads", 1)


def _rect_cluster(rng, x0, y0):
    """Two or three overlapping boxes on a 10 dbu grid: an L, a T, a U or a cross once merged."""
    boxes = []
    for _ in range(rng.randint(2, 3)):  # loop-ok: fixture
        x, y = x0 + 10 * rng.randint(0, 40), y0 + 10 * rng.randint(0, 40)
        boxes.append([(x, y), (x + 10 * rng.randint(5, 40), y), (x + 10 * rng.randint(5, 40), y + 10 * rng.randint(5, 40)),
                      (x, y + 10 * rng.randint(5, 40))])
    return [[(b[0][0], b[0][1]), (b[1][0], b[0][1]), (b[1][0], b[3][1]), (b[0][0], b[3][1])] for b in boxes]


def _star(rng, cx, cy):
    """A star around (cx, cy): 5-9 points, alternating radii -- sloped edges, a concave joint at every inner point."""
    points = rng.randint(5, 9)
    outer, inner = rng.randint(250, 500), rng.randint(80, 200)
    turn = rng.random() * math.tau
    return [[(cx + round((outer if k % 2 == 0 else inner) * math.cos(turn + k * math.pi / points)),
              cy + round((outer if k % 2 == 0 else inner) * math.sin(turn + k * math.pi / points)))
             for k in range(2 * points)]]


def _convex(rng, cx, cy):
    """A convex polygon around (cx, cy): 5-12 points on a circle -- sloped edges, no concave joint."""
    count, radius, turn = rng.randint(5, 12), rng.randint(200, 450), rng.random() * math.tau
    return [[(cx + round(radius * math.cos(turn + k * math.tau / count)),
              cy + round(radius * math.sin(turn + k * math.tau / count))) for k in range(count)]]


def _scene(kind, seed):
    """Polygons of one scene: 12 shapes on a 4 x 3 grid of 700 dbu cells, so neighbours overlap or come close."""
    rng = random.Random(seed)
    makers = {"rect": [_rect_cluster], "star": [_star], "convex": [_convex],
              "mixed": [_rect_cluster, _star, _convex]}[kind]
    shapes = []
    for k in range(12):  # loop-ok: fixture
        cx, cy = 700 * (k % 4), 700 * (k // 4)
        shapes.extend(rng.choice(makers)(rng, cx, cy))
    return shapes


def _write(path, polygons):
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for points in polygons:  # loop-ok: fixture
        top.shapes(layout.layer(1, 0)).insert(db.Polygon([db.Point(x, y) for x, y in points]))
    layout.write(str(path))
    return path


def _reference(path, amount, mode):
    layout = db.Layout()
    layout.read(str(path))
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))
    return region.sized(amount, MODES.index(mode))


#: The cases whose growth misses KLayout 0.30.9 (DECISIONS W328), with the area of the XOR of the merged answers in
#: dbu^2; each is xfail-strict. Empty since 15 Dec 2026: the 36 sloped cases listed here (1.2.0 missed twelve more)
#: are KLayout's exactly now that a sloped growth is sized with the reference's contours (dbPolygon.cc
#: polygon_contour::size, ported in bridge/sizer.cpp) and each polygon is merged on its own first, as the reference's
#: SizingPolygonFilter does. Six mixed cases had left the list on 07 Dec 2026 with the snapping merge (decision 309).
KNOWN_MISSES = {}


def _cases():
    """Every (kind, mode, amount, seed), a known miss marked xfail-strict with its XOR area."""
    out = []
    for kind in ("rect", "star", "convex", "mixed"):  # loop-ok: parameters
        for mode in ("diamond_limit", "octagon_limit", "square_limit"):  # loop-ok: parameters
            for amount in (17, 120, 400):  # loop-ok: parameters
                for seed in (1, 2, 3):  # loop-ok: parameters
                    case = f"{kind}-{mode}-{amount}-{seed}"
                    marks = ()
                    if case in KNOWN_MISSES:
                        marks = pytest.mark.xfail(strict=True, reason=f"sloped growth misses KLayout by "
                                                  f"{KNOWN_MISSES[case]} dbu^2 (W328)")
                    out.append(pytest.param(kind, mode, amount, seed, id=case, marks=marks))
    return out


@pytest.mark.parametrize("kind, mode, amount, seed", _cases())
def test_a_growth_is_klayouts_exactly(tmp_path, kind, mode, amount, seed):
    path = _write(tmp_path / f"{kind}.gds", _scene(kind, seed))
    got = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0).sized(amount / 1000, mode)
    assert snapshot(got, properties=False, merged=True) == kl_snapshot(_reference(path, amount, mode), merged=True)
