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
"""``with_density`` / ``without_density`` on the C++ route: windows measured from the held region.

A route layer -- a boolean's answer, or a read whose merge is held --
measures every window of the scan's grid from its merged region in C++
(``Region.window_areas``) instead of copying its polygons into columns,
as release 1.2.0's Python body did. Two oracles:

- ``Region.window_areas`` window by window: KLayout 0.30.9's twice
  ``(region & window).area()`` exactly on rectilinear and 45-degree scenes;
  with other slopes the exact (rational) doubled area rounded once, and
  KLayout's within a part in 10^4;
- the routed command against release 1.2.0's Python body's answer on a
  deep layout: the same windows, row for row, and the same measurements.
  That body (its ``_density_scan`` called directly) was run once and its
  answers are frozen in ``data/frozen/test_cpproute_density.json`` (see
  ``_frozen``).
"""

from fractions import Fraction

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _kernel
from davinci.cpproute import _ROUTED
from davinci.settings import settings
from _frozen import Frozen

KEY = 8 << 16

pytestmark = pytest.mark.host

FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _rows(seed, sloped):
    """A scatter of overlapping rows: boxes, bars of a mesh, and (``sloped``) octagons and slanted bars.

    A third of the rings are written clockwise; a frame (a box with a box
    hole) makes the merged region hold holes.
    """
    rnd = np.random.default_rng(seed)
    rings = [_rect(-200, 2000, 9000, 2300), _rect(4000, -300, 4300, 9500)]
    for _ in range(300):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(-500, 9000, 2))
        kind = rnd.random() if sloped else 0.0
        if kind < 0.7:
            rings.append(_rect(x, y, x + int(rnd.integers(20, 500)), y + int(rnd.integers(20, 500))))
        elif kind < 0.85:
            r, c = int(rnd.integers(60, 200)), 40
            rings.append([(x - r + c, y - r), (x + r - c, y - r), (x + r, y - r + c), (x + r, y + r - c),
                          (x + r - c, y + r), (x - r + c, y + r), (x - r, y + r - c), (x - r, y - r + c)])
        else:
            rings.append([(x, y), (x + 120, y), (x + 520, y + 290), (x + 400, y + 290)])
    return [ring[::-1] if k % 3 == 0 else ring for k, ring in enumerate(rings)]  # loop-ok: fixture


def _frame():
    """A frame polygon (outer box, box hole) as KLayout holds it."""
    poly = kdb.Polygon([kdb.Point(x, y) for x, y in _rect(1000, 1000, 7000, 7000)])
    poly.insert_hole([kdb.Point(x, y) for x, y in _rect(1600, 1600, 6400, 6400)])
    return poly


def _kl_merged(rings, with_frame=True):
    """The rows (and the frame) as one merged KLayout region."""
    region = kdb.Region()
    for ring in rings:  # loop-ok: fixture
        region.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    if with_frame:
        region.insert(_frame())
    return region.merged()


def _region_of(kl):
    """A merged flat-engine region over KLayout's merged polygons (one keyhole ring each)."""
    xs, ys, sizes = [], [], []
    for poly in kl.each():  # loop-ok: fixture
        pts = list(poly.to_simple_polygon().each_point())
        xs += [p.x for p in pts]
        ys += [p.y for p in pts]
        sizes.append(len(pts))
    return _kernel.Region.from_rings(KEY, np.array(xs, np.int64), np.array(ys, np.int64),
                                     np.array(sizes, np.int64), merge=True)


def _kl_windows(kl, origin, count, size, step):
    """KLayout's doubled area of ``region & window`` per window (``area2``, unfloored), shape (nx, ny)."""
    out = np.zeros(count, dtype=np.int64)
    for i in range(count[0]):  # loop-ok: test oracle
        for j in range(count[1]):  # loop-ok: test oracle
            x0, y0 = origin[0] + i * step[0], origin[1] + j * step[1]
            box = kdb.Region(kdb.Box(x0, y0, x0 + size[0], y0 + size[1]))
            out[i, j] = sum(p.area2() for p in (kl & box).each())
    return out


def _clip_twice_area(ring, x0, y0, x1, y1):
    """Twice the exact area of a simple ring clipped to a box, as a Fraction (absolute)."""
    pts = [(Fraction(x), Fraction(y)) for x, y in ring]
    for axis, bound, keep_above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):  # loop-ok: four
        out = []
        for k, cur in enumerate(pts):  # loop-ok: test oracle
            prev = pts[k - 1]
            cur_in = cur[axis] >= bound if keep_above else cur[axis] <= bound
            prev_in = prev[axis] >= bound if keep_above else prev[axis] <= bound
            if cur_in != prev_in:
                f = (bound - prev[axis]) / (cur[axis] - prev[axis])
                out.append(tuple(prev[i] + f * (cur[i] - prev[i]) for i in (0, 1)))  # loop-ok: two
            if cur_in:
                out.append(cur)
        pts = out
        if not pts:
            return Fraction(0)
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])))


def _exact_windows(kl, origin, count, size, step):
    """Twice the exact area of merged ``kl`` per window (hull clipped less holes clipped), as Fractions."""
    polys = [([(p.x, p.y) for p in poly.each_point_hull()],
              [[(p.x, p.y) for p in poly.each_point_hole(h)] for h in range(poly.holes())])  # loop-ok: oracle
             for poly in kl.each()]
    out = np.zeros(count, dtype=object)
    for i in range(count[0]):  # loop-ok: test oracle
        for j in range(count[1]):  # loop-ok: test oracle
            box = (origin[0] + i * step[0], origin[1] + j * step[1])
            box = box + (box[0] + size[0], box[1] + size[1])
            out[i, j] = sum((_clip_twice_area(hull, *box) - sum((_clip_twice_area(h, *box) for h in holes),
                                                                Fraction(0))
                             for hull, holes in polys), Fraction(0))
    return out


#: (origin, count, size, step) in dbu: tiling, the decks' half step with
#: awkward sizes hanging off every side, a step of one dbu less than the
#: size, and a grid clear of the geometry.
GRIDS = [
    ((-400, -500), (5, 5), (2000, 2100), (2000, 2100)),
    ((-777, -333), (9, 8), (1999, 2501), (999, 1250)),
    ((100, 0), (4, 3), (3001, 3001), (3000, 3000)),
    ((50000, 50000), (2, 2), (1000, 1000), (500, 500)),
]


class TestTheWindowAreas:
    """``Region.window_areas`` window by window against KLayout 0.30.9."""

    @pytest.mark.parametrize("grid", GRIDS)
    def test_rectilinear_exactly_klayouts(self, grid):
        kl = _kl_merged(_rows(5, sloped=False))
        got = _region_of(kl).window_areas(*grid)
        assert got.shape == grid[1] and got.dtype == np.int64
        assert np.array_equal(got, _kl_windows(kl, *grid))

    @pytest.mark.parametrize("grid", GRIDS)
    def test_sloped_the_exact_area_rounded(self, grid):
        """Sloped rows: each window the exact doubled area, rounded once.

        The oracle clips every merged polygon to the window in rational
        arithmetic. KLayout lands each crossing with a window side on the
        grid, which moves a window's doubled area by up to 128 square dbu
        on this scene (2,000-dbu windows, slanted bars at 290:400) -- under
        a part in 10^4 of the window's doubled area, the density's
        denominator.
        """
        kl = _kl_merged(_rows(7, sloped=True))
        got = _region_of(kl).window_areas(*grid)
        exact = _exact_windows(kl, *grid)
        for value, truth in zip(got.ravel().tolist(), exact.ravel().tolist()):  # loop-ok: oracle
            assert abs(value - truth) <= Fraction(1, 2)
        klayout = _kl_windows(kl, *grid)
        assert np.abs(got - klayout).max() <= 2 * grid[2][0] * grid[2][1] // 10000

    def test_45_degree_edges_exactly_klayouts(self):
        rings = [[(0, 0), (900, 0), (900, 500), (400, 1000), (0, 1000)],
                 [(1500, 300), (2300, 1100), (1500, 1900), (700, 1100)]]
        kl = _kl_merged(rings, with_frame=False)
        grid = ((-50, -50), (7, 7), (401, 333), (300, 300))
        assert np.array_equal(_region_of(kl).window_areas(*grid), _kl_windows(kl, *grid))

    def test_the_whole_window_and_the_empty_region(self):
        kl = _kl_merged(_rows(5, sloped=False))
        region = _region_of(kl)
        box = kl.bbox()
        whole = region.window_areas((box.left - 10, box.bottom - 10), (1, 1),
                                    (box.width() + 20, box.height() + 20), (box.width() + 20, box.height() + 20))
        assert int(whole[0, 0]) == 2 * kl.area()
        empty = _kernel.Region.empty(KEY).window_areas((0, 0), (3, 2), (10, 10), (5, 5))
        assert empty.shape == (3, 2) and not empty.any()

    def test_a_malformed_grid_answers_none(self):
        region = _region_of(_kl_merged(_rows(5, sloped=False)))
        assert region.window_areas((0, 0), (2, 2), (10, 10), (11, 5)) is None
        assert region.window_areas((0, 0), (0, 2), (10, 10), (5, 5)) is None
        assert region.window_areas((0, 0), (1 << 15, 1 << 14), (10, 10), (5, 5)) is None


def _write_layout(path, sloped):
    """A deep layout: the rows in a cell placed upright and mirrored (8/0), the frame and a box at top (8/29)."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, res = layout.layer(8, 0), layout.layer(8, 29)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    for ring in _rows(13, sloped=sloped):  # loop-ok: fixture
        cell.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 9000)))
    top.shapes(res).insert(_frame())
    top.shapes(res).insert(kdb.Box(8000, -400, 8800, 400))
    layout.write(str(path))


@pytest.fixture(name="routed")
def _routed(monkeypatch):
    """The C++ route, deep, on the CPU."""
    before = settings.mode, settings.device
    settings.mode, settings.device = "deep", "cpu"
    yield monkeypatch
    settings.mode, settings.device = before


#: The deck's scans in microns: (bounds, options). An explicit origin and
#: count, the deck's form, at the half step; the default grid from the
#: layer's box, with a boundary; a count of one column (the deck's backup
#: scans); and the inverse.
SCANS = [
    ((0.2, 0.6), dict(tile_size=(2.0, 2.0), tile_step=(1.0, 1.0), tile_origin=(-0.5, -0.5),
                      tile_count=(9, 9), padding="zero")),
    ((None, 0.35), dict(tile_size=(1.7, 2.3), tile_step=(0.85, 1.15))),
    ((0.1, None), dict(tile_size=(3.0, 3.0), tile_step=(1.5, 1.5), tile_origin=(0.0, 0.0),
                       tile_count=(1, 5))),
]


def _answer(out):
    """A scan's answer: its rows in order and every measurement beside them."""
    rows = tuple(np.asarray(c).astype(np.int64).tolist() for c in (out.x, out.y, out.sizes))
    props = {name: np.asarray(out._props.column(name)).tolist() for name in out._props.names()}
    return rows, props


def _scan_routed(gds, inverse=False):
    """Each scan of ``SCANS`` over three route layers, on the route."""
    layout = davinci.Layout(str(gds))
    drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
    receivers = [drw | res, drw - res, drw & res]
    name = "without_density" if inverse else "with_density"
    before = _ROUTED[name]
    native_before = _kernel.port_p6_stats()[0]
    got = []
    for receiver in receivers:  # loop-ok: three layers
        for bounds, options in SCANS:  # loop-ok: three scans
            if "tile_origin" not in options:
                options = dict(options, tile_boundary=res)
            got.append(_answer(getattr(receiver, name)(*bounds, **options)))
    assert _kernel.port_p6_stats()[0] - native_before == len(SCANS) * 3
    return got, _ROUTED[name] - before


class TestTheRoutedScan:
    """The routed command against release 1.2.0's frozen answer on a deep layout."""

    @pytest.mark.parametrize("inverse", [False, True])
    def test_rectilinear_the_1_2_0_answer(self, request, routed, tmp_path, inverse):
        gds = tmp_path / "density.gds"
        _write_layout(gds, sloped=False)
        cpp, cpp_calls = _scan_routed(gds, inverse)
        assert cpp_calls == len(SCANS) * 3
        assert _matches(request, cpp)
        assert any(rows[2] for rows, _ in cpp), "some window passes"

    def test_sloped_the_1_2_0_exact_answer(self, request, routed, tmp_path):
        """The native scan preserves the 1.2.0 body's integer crossing rules."""
        gds = tmp_path / "density.gds"
        _write_layout(gds, sloped=True)
        cpp, _ = _scan_routed(gds)
        assert _matches(request, cpp)

    def test_a_raw_receiver_counts_its_rows_natively(self, request, routed, tmp_path):
        """Raw reference rows agree with the body on an owning copy of those rows."""
        gds = tmp_path / "density.gds"
        _write_layout(gds, sloped=False)
        bounds, options = SCANS[0]
        layout = davinci.Layout(str(gds))
        raw = (layout.read_layer(8, 0) - layout.read_layer(8, 29)).raw()
        before = _kernel.port_p6_stats()[0]
        got = _answer(raw.with_density(*bounds, **options))
        assert _kernel.port_p6_stats()[0] == before + 1
        # the frozen answer is the body's scan of an owning copy of the rows
        assert _matches(request, got)
