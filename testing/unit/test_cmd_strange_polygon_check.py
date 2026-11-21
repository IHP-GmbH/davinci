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
"""Raw polygon winding markers, with hand-derived geometry only."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.layer import Layer
from davinci.report import report

import _gdsgen as g
import _oasisgen as oas


BOW = [(0, 0), (10, 10), (0, 10), (10, 0)]
BOW_PARTS = [[(0, 0), (5, 5), (10, 0)], [(0, 10), (5, 5), (10, 10)]]
# The two diagonal edges meet at (4,4): upper area 36, lower area 16.
UNEQUAL = [(0, 0), (10, 10), (-2, 10), (8, 0)]
UNEQUAL_PARTS = [[(0, 0), (4, 4), (8, 0)], [(-2, 10), (4, 4), (10, 10)]]
# Same-direction 6x6 loops, sharing their bottom edge in [2,6].
OVERLAP = [(0, 0), (6, 0), (6, 6), (0, 6), (0, 0),
           (2, 0), (8, 0), (8, 6), (2, 6), (2, 0)]
OVERLAP_PARTS = [[(2, 0), (6, 0), (6, 6), (2, 6)]]
KEYHOLE = [(0, 0), (12, 0), (12, 12), (0, 12), (0, 4),
           (4, 4), (4, 8), (8, 8), (8, 4), (4, 4), (0, 4)]
BOX = [(0, 0), (10, 0), (10, 10), (0, 10)]
ELL = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
OCTAGON = [(3, 0), (7, 0), (10, 3), (10, 7), (7, 10), (3, 10), (0, 7), (0, 3)]
TOUCH = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0),
         (-4, 0), (-4, -4), (0, -4)]
SPIKE = [(0, 0), (10, 0), (10, 10), (5, 10), (5, 15), (5, 10), (0, 10)]
# The missing-lobe ring, scaled by 29 to make its crossing integral:
# AB intersects CD at (187,70), from (187/29,70/29) in the original.
OBLIQUE = [(0, 87), (319, 58), (145, 0), (406, 435)]
OBLIQUE_PARTS = [[(0, 87), (187, 70), (406, 435)],
                 [(145, 0), (187, 70), (319, 58)]]
CASES = [(BOW, BOW_PARTS), (UNEQUAL, UNEQUAL_PARTS),
         (OVERLAP, OVERLAP_PARTS), (KEYHOLE, []), (BOX, []),
         (ELL, []), (OCTAGON, []), (TOUCH, []), (SPIKE, []),
         (OBLIQUE, OBLIQUE_PARTS)]


def canonical(ring):
    """Compare cyclic rings exactly, independent of start and direction."""
    seq = tuple(map(tuple, ring))
    return min(seq[k:] + seq[:k] for seq in (seq, seq[::-1]) for k in range(len(seq)))


def expected(rings):
    """Canonical hand-written marker rings."""
    return sorted(canonical(r) for r in rings)


def rings(layer):
    """Read actual rows without a merge, XOR, or geometry-derived expectation."""
    x, y, sizes, _offsets = layer._host_row_vertices()
    out, start = [], 0
    for count in sizes:
        stop = start + int(count)
        out.append(list(zip(x[start:stop].tolist(), y[start:stop].tolist())))
        start = stop
    return expected(out)


def built(points, dtype=np.int32):
    """A raw generated polygon, keeping even zero-signed-area input intact."""
    xy = np.asarray(points, dtype=dtype).reshape(-1, 2)
    return Layer.from_vertices(1, 0, xy[:, 0].copy(), xy[:, 1].copy(),
                               np.asarray([len(points)], dtype=np.int64))


@pytest.mark.parametrize("points,answer", CASES)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_built_polygon(points, answer, reverse, dtype):
    """Each case is invariant under reversing traversal and coordinate width."""
    layer = built(points[::-1] if reverse else points, dtype)
    got = layer.strange_polygon_check()
    assert got.lay_type == "polygon"
    assert got.coord_dtype == np.dtype(dtype)
    assert rings(got) == expected(answer)


@pytest.mark.parametrize("points,answer", CASES)
@pytest.mark.parametrize("raw", [False, True])
def test_read_polygon(tmp_path, points, answer, raw):
    """The reader retains raw crossings, including the zero-area bow tie."""
    path = tmp_path / "one.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, points))))
    layout = davinci.Layout(str(path))
    source = layout.read_layer(1, 0)
    assert source.size == 1
    got = (source.raw() if raw else source).strange_polygon_check()
    assert rings(got) == expected(answer)


def test_distinct_polygons_never_cancel_or_self_overlap(tmp_path):
    """Two copies of the defective ring each retain both lobes, independently."""
    path = tmp_path / "duplicate.gds"
    body = g.boundary(1, 0, OBLIQUE) * 2 + g.boundary(1, 0, BOX) * 2
    path.write_bytes(g.library(g.structure("TOP", body)))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    # No merged() call: that separate defect drops a negatively wound lobe.
    assert rings(source.strange_polygon_check()) == expected(OBLIQUE_PARTS * 2)


def test_three_turns_are_not_a_parity_check():
    """Winding 3 must flag the whole square, just like winding 2."""
    assert rings(built(BOX * 3).strange_polygon_check()) == expected([BOX])


def test_opposite_winding_vertex_touch():
    """Oppositely wound lobes are non-orientable even at a point touch."""
    points = BOX + [(0, 0), (0, -4), (-4, -4), (-4, 0)]
    answer = [BOX, [(0, 0), (0, -4), (-4, -4), (-4, 0)]]
    assert rings(built(points).strange_polygon_check()) == expected(answer)


def test_native_quick_reject_counters():
    """Rectangles skip sweeps; an octagon sweeps but is legal."""
    _kernel.strange_polygon_stats(True)
    built(BOX).strange_polygon_check()
    built(OCTAGON).strange_polygon_check()
    assert _kernel.strange_polygon_stats() == {"quick_rejected": 1, "swept": 1, "flagged": 0}


def test_empty_and_edge_receivers():
    """Empty polygons answer empty; edge receivers fail by kind."""
    assert built([]).strange_polygon_check().size == 0
    with pytest.raises(TypeError):
        Layer("edge", 1, 0).strange_polygon_check()


@pytest.mark.parametrize("mag", [1, 0.5, 2])
def test_deep_checks_once_in_cell_context(tmp_path, mag):
    """One bad row, many rotated/mirrored placements, only two cell markers."""
    path = tmp_path / "deep.gds"
    bad = g.structure("BAD", g.boundary(1, 0, UNEQUAL))
    top = g.aref("BAD", 0, 0, 20, 10, 100, 100)
    top += g.sref("BAD", 3000, 0, angle=90, mag=mag)
    top += g.sref("BAD", 3000, 3000, reflect=True, angle=270)
    path.write_bytes(g.library(bad + g.structure("TOP", top)))
    layout = davinci.Layout(str(path))
    source = layout.read_layer(1, 0)
    _kernel.strange_polygon_stats(True)
    got = source.strange_polygon_check()
    assert rings(got) == expected(UNEQUAL_PARTS)
    assert _kernel.strange_polygon_stats() == {"quick_rejected": 0, "swept": 1, "flagged": 1}
    assert got._deep_rows and got._in_cells
    cells = layout.cell_trans_columns()["cell"]
    bad_id = list(layout.cells.names).index("BAD")
    assert np.asarray(cells)[got.polygon_array.cell_trans_id].tolist() == [bad_id, bad_id]
    output = tmp_path / "markers.lyrdb"
    rep = report(str(output), layout, description="winding")
    assert rep.add_output(got, category="winding", description="invalid polygon") == 2
    rep.save()
    doc = ET.parse(output)
    assert len(doc.findall(".//items/item")) == 2
    assert {item.findtext("cell") for item in doc.findall(".//items/item")} == {"BAD"}


@pytest.mark.parametrize("points,answer", [(BOW, BOW_PARTS), (KEYHOLE, []),
                                           ([(0, 0), (5, 0), (10, 0)], [])])
def test_zero_signed_area_and_keyhole_in_oasis(tmp_path, points, answer):
    """Both readers keep lobes but still discard genuinely collinear rings."""
    path = tmp_path / "raw.oas"
    path.write_bytes(oas.assemble(oas.cell(name="TOP") + oas.polygon(1, 0, points)))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    assert source.size == (0 if len(points) == 3 else 1)
    assert rings(source.strange_polygon_check()) == expected(answer)


def test_unscaled_merge_defect_ring(tmp_path):
    """The original ring's crossing (187/29,70/29) rounds to (6,2)."""
    path = tmp_path / "original.gds"
    points = [(0, 3), (11, 2), (5, 0), (14, 15)]
    answer = [[(0, 3), (6, 2), (14, 15)], [(5, 0), (6, 2), (11, 2)]]
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, points))))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    assert rings(source.strange_polygon_check()) == expected(answer)


def test_collinear_gds_still_discarded(tmp_path):
    """Preserving cancelling lobes does not keep a ring confined to a line."""
    path = tmp_path / "line.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (5, 0), (10, 0)]))))
    source = davinci.Layout(str(path)).read_layer(1, 0)
    assert source.size == 0
    assert source.strange_polygon_check().size == 0
