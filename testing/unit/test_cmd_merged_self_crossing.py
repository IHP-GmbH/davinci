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
"""Per-source nonzero merge coverage, with explicit hand-computed boundaries.

No geometry reference is executed. Intersections below are integral except
for the original request fixture, whose (187/29,70/29) snaps to (6,2).
"""

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.layer import Layer

import _gdsgen as g


BOW = [(0, 0), (10, 10), (0, 10), (10, 0)]
BOW_PARTS = [[(0, 0), (5, 5), (10, 0)], [(0, 10), (5, 5), (10, 10)]]
UNEQUAL = [(0, 0), (10, 10), (-2, 10), (8, 0)]
UNEQUAL_PARTS = [[(0, 0), (4, 4), (8, 0)], [(-2, 10), (4, 4), (10, 10)]]
LOOP = [(0, 0), (6, 0), (6, 6), (0, 6), (0, 0),
        (2, 0), (8, 0), (8, 6), (2, 6), (2, 0)]
LOOP_PARTS = [[(0, 0), (8, 0), (8, 6), (0, 6)]]
KEYHOLE = [(0, 0), (12, 0), (12, 12), (0, 12), (0, 4),
           (4, 4), (4, 8), (8, 8), (8, 4), (4, 4), (0, 4)]
DONUT_PARTS = [[(0, 0), (12, 0), (12, 12), (0, 12)],
               [(4, 4), (4, 8), (8, 8), (8, 4)]]
TOUCH = [[(0, 0), (4, 0), (4, 4), (0, 4)],
         [(4, 4), (8, 4), (8, 8), (4, 8)]]
LEGAL_TOUCH = [(0, 0), (6, 0), (2, 2), (0, 0), (-2, 2),
               (-6, 0), (0, 0), (0, -6), (2, -2)]
RECT = [(-1, -2), (11, -2), (11, 2), (-1, 2)]
BOW_RECT = [[(-1, -2), (11, -2), (11, 2), (8, 2),
             (5, 5), (2, 2), (-1, 2)], BOW_PARTS[1]]
COMMON = [[(0, 0), (10, 0), (8, 2), (2, 2)]]
OBLIQUE = [(0, 3), (11, 2), (5, 0), (14, 15)]
OBLIQUE_PARTS = [[(0, 3), (6, 2), (14, 15)], [(5, 0), (6, 2), (11, 2)]]
FOUR = [[(6, 9), (5, 12), (1, 9), (9, 1)], OBLIQUE,
        [(7, 14), (5, 7), (1, 4), (2, 0)], [(14, 6), (3, 16), (4, 12)]]
CASES = [([BOW], BOW_PARTS), ([UNEQUAL], UNEQUAL_PARTS),
         ([OBLIQUE, OBLIQUE], OBLIQUE_PARTS), ([LOOP], LOOP_PARTS),
         ([KEYHOLE], DONUT_PARTS), (TOUCH, TOUCH), ([BOW, RECT], BOW_RECT)]


def columns(rings, dtype=np.int32):
    """Flatten fixture literals into the product's ring columns."""
    points = np.asarray([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0].copy(), points[:, 1].copy(), np.asarray(list(map(len, rings)), dtype=np.int64)


def boundary(rings):
    """The literal answer's undirected edges, without choosing row starts."""
    return sorted(tuple(sorted((a, b))) for ring in rings
                  for a, b in zip(ring, ring[1:] + ring[:1]))


def layer_boundary(layer):
    """Read the actual boundary, excluding keyhole cuts."""
    array = layer.to_edges().edge_array
    columns = [np.asarray(getattr(array, name)).tolist()
               for name in ("x1", "y1", "x2", "y2")]
    return sorted(tuple(sorted(((a, b), (c, d)))) for a, b, c, d in zip(*columns))


def row_boundary(layer):
    """Decode actual serialized contours, without consulting a native view."""
    x, y, sizes, _offsets = layer._host_row_vertices()
    rows, start = [], 0
    for count in sizes:
        stop = start + int(count)
        rows.append(list(zip(x[start:stop].tolist(), y[start:stop].tolist())))
        start = stop
    return boundary(rows)


def opened(tmp_path, rings, deep=False):
    """Write only fixture literals, using the independent tiny GDS encoder."""
    body = b"".join(g.boundary(1, 0, ring) for ring in rings)
    cells = g.structure("BODY", body)
    if deep:
        cells += g.structure("TOP", g.sref("BODY", 0, 0) + g.sref("BODY", 1000, 0))
    path = tmp_path / "source.gds"
    path.write_bytes(g.library(cells))
    return davinci.Layout(str(path)).read_layer(1, 0)


@pytest.mark.parametrize("rings,answer", CASES)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("copies", [1, 2])
def test_read_boundaries(tmp_path, rings, answer, reverse, copies):
    """Singletons, duplicates and both orientations retain all material."""
    drawn = [r[::-1] if reverse else r for r in rings] * copies
    got = opened(tmp_path, drawn).merged()
    if answer != DONUT_PARTS:
        assert row_boundary(got) == boundary(answer)
    assert layer_boundary(got) == boundary(answer)


@pytest.mark.parametrize("ring,answer", [(BOW, BOW_PARTS), (UNEQUAL, UNEQUAL_PARTS),
                                         (LOOP, LOOP_PARTS), (KEYHOLE, DONUT_PARTS)])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_generated_and_native(tmp_path, ring, answer, dtype):
    """Generated rows, native path merges and native span merges agree."""
    x, y, sizes = columns([ring], dtype)
    layout = opened(tmp_path, [RECT])._layout
    source = Layer.from_vertices(2, 0, x, y, sizes, layout=layout)
    source._register(layout.store, is_original=False)
    got = source.merged()
    assert layer_boundary(got) == boundary(answer)
    for native in (_kernel.Region.from_rings(1, x, y, sizes, merge=True),
                   _kernel.Region.from_spans(1, x, y, sizes)):
        rows, _ids = native.kernel_edges()
        assert sorted(tuple(sorted(((int(a), int(b)), (int(c), int(d)))))
                      for a, b, c, d in rows) == boundary(answer)


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("copies", [1, 2])
def test_winding_two_counts_one_source(tmp_path, count, copies):
    """A source's self-overlap is not a second source polygon."""
    got = opened(tmp_path, [LOOP] * copies).merged(count)
    assert layer_boundary(got) == boundary(LOOP_PARTS if count <= copies else [])


@pytest.mark.parametrize("count", [1, 2, 3])
def test_bow_rectangle_overlap(tmp_path, count):
    """The lower lobe cannot cancel the rectangle; shared ground counts two."""
    got = opened(tmp_path, [BOW, RECT]).merged(count)
    answer = {1: BOW_RECT, 2: COMMON, 3: []}[count]
    assert layer_boundary(got) == boundary(answer)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_keyhole_overlap(tmp_path, count):
    """A keyhole's return cut adds no coverage and its hole stays empty."""
    got = opened(tmp_path, [KEYHOLE, KEYHOLE]).merged(count)
    assert layer_boundary(got) == boundary(DONUT_PARTS if count < 3 else [])


def test_request_four_ring_witness(tmp_path):
    """The hand-derived lower-lobe witness survives the original four rings.

    On y=3/2 the source's lobe spans x=59/10..19/2. The other
    sources wind zero at x=7. The small triangle below is also strictly
    within that lobe after the crossing snaps to (6,2).
    """
    got = opened(tmp_path, FOUR).merged()
    x, y, sizes = columns([[(6, 1), (7, 1), (7, 2)]])
    witness = Layer.from_vertices(2, 0, x, y, sizes, layout=got._layout)
    witness._register(got._layout.store, is_original=False)
    assert witness.inside(got).size == 1
    assert any((5, 0) in edge for edge in row_boundary(got))


def test_hierarchical_placements(tmp_path):
    """Repeated cell images preserve both lobes, including the singleton path."""
    got = opened(tmp_path, [BOW], deep=True).merged()
    flat = got.flatten()
    projected = Layer.from_rings(got, flat.x, flat.y, flat.sizes)
    want = BOW_PARTS + [[(x + 1000, y) for x, y in ring] for ring in BOW_PARTS]
    assert layer_boundary(projected) == boundary(want)


@pytest.mark.parametrize("rings,answer", CASES)
def test_native_multiple_sources(rings, answer):
    """Native unions cannot cancel opposite lobes from different sources."""
    x, y, sizes = columns(rings + [r[::-1] for r in rings], np.int64)
    for native in (_kernel.Region.from_rings(1, x, y, sizes, merge=True),
                   _kernel.Region.from_spans(1, x, y, sizes)):
        rows, _ids = native.kernel_edges()
        assert sorted(tuple(sorted(((int(a), int(b)), (int(c), int(d)))))
                      for a, b, c, d in rows) == boundary(answer)


@pytest.mark.parametrize("rings", [[RECT], [KEYHOLE], TOUCH, [LEGAL_TOUCH]])
def test_ordinary_sources_need_no_replacement(rings):
    """Legal contours and keyhole holes leave the ordinary merge unchanged."""
    assert _kernel.source_coverage(*columns(rings)) is None


def test_conservative_contact_detector_does_not_rewrite_legal_input():
    """Three legal lobes at one vertex trigger the guard but need no repair."""
    x, y, sizes = columns([LEGAL_TOUCH])
    assert _kernel._ring_crosses_itself(x, y)
    assert _kernel.source_coverage(x, y, sizes) is None
