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
"""Native density parity and execution proofs on small generated layouts."""

import math
from fractions import Fraction

import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _kernel
from davinci.cpproute import CppLayer
import _numpy_density_oracle as old


@pytest.fixture(params=[False, True], ids=["flat", "deep"])
def layout_path(request, tmp_path):
    """Write a small three-level layout using only the engine test encoder."""
    frame = [(0, 0), (0, 8000), (8000, 8000), (8000, 0), (0, 0),
             (2000, 2000), (6000, 2000), (6000, 6000), (2000, 6000),
             (2000, 2000), (0, 0)]
    circle = [(12000 + round(1100 * math.cos(k * math.pi / 16)),
               4000 + round(1100 * math.sin(k * math.pi / 16))) for k in range(32)]
    leaf = (g.boundary(1, 0, frame) + g.boundary(1, 0, circle)
            + g.boundary(1, 0, [(7001, 321), (10003, 714), (8237, 5931)])
            + g.boundary(1, 0, [(8000, 0), (9000, 0), (9000, 1000), (8000, 1000)]))
    boundary = g.boundary(
        2, 0, [(-5000, -5000), (60000, -5000), (60000, 60000), (-5000, 60000)])
    if request.param:
        mid = b"".join(g.sref(
            "LEAF", 17000 * (k % 2), 17000 * (k // 2), reflect=mirror, angle=angle)
                       for k, (mirror, angle) in enumerate(
                           (m, a) for m in (False, True) for a in (0, 90, 180, 270)))
        cells = (g.structure("LEAF", leaf) + g.structure("MID", mid)
                 + g.structure("NEST", g.sref("MID", 0, 0))
                 + g.structure("TOP", g.aref("NEST", 0, 0, 2, 1,
                                             12000, 0) + boundary))
    else:
        cells = g.structure("TOP", leaf + boundary)
    path = tmp_path / "density.gds"
    path.write_bytes(g.library(cells))
    return str(path)


class _Oracle(old.DensityMixin):
    """Keep the preserved scan's helper dispatch on its own class."""

    def __init__(self, layer):
        self.layer = layer

    def __getattr__(self, name):
        return getattr(self.layer, name)


def answer(layer):
    """Rows in report order, and measurement columns in that same order."""
    x, y, sizes, _ = layer.row_vertices()
    rows, off = [], 0
    for n in sizes:
        n = int(n)
        ring = list(zip(np.asarray(x[off:off+n]).tolist(), np.asarray(y[off:off+n]).tolist()))
        start = min(range(n), key=ring.__getitem__)
        rows.append(ring[start:] + ring[:start])
        off += n
    return rows, {n: layer._props.column(n).tolist() for n in layer._props.names()}


def _scan_options(boundary, ignore, explicit):
    """The scan's tile options for one case."""
    options = dict(tile_size=(12.001, 10.003), tile_step=(7, 6),
                   tile_boundary=boundary, padding="ignore" if ignore else "zero")
    if explicit:
        options.update(tile_origin=(-5.001, -5.002), tile_count=(7, 6))
    return options


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("bounds", [(0.1, 0.83), (None, None), (0.1234567, 0.9999999)])
def test_scan_matches_preserved_body(request, layout_path, monkeypatch, inverse, ignore, explicit, bounds):
    """Every selected window and every measurement equals the old body.

    The old body's scan (release 1.2.0's ``_density_scan``) is frozen
    in ``data/frozen/test_port_p6_density.json`` (see ``_frozen``).
    """
    from _frozen import Frozen

    layout = davinci.Layout(layout_path)
    native = layout.read_layer(1, 0)
    options = _scan_options(layout.read_layer(2, 0), ignore, explicit)
    before = _kernel.port_p6_stats()[0]
    monkeypatch.setattr(old.DensityMixin, "_density_scan", _forbidden)
    got = (native.without_density if inverse else native.with_density)(*bounds, **options)
    assert _kernel.port_p6_stats()[0] == before + 1
    got, want = Frozen(__file__).expect(request, answer(got))
    assert got == want


def _forbidden(*args, **kwargs):
    raise AssertionError("preserved density execution reached")


def _mixed_path(tmp_path, deep):
    """Apart from each other: a frame with a hole, a box, and a 45-degree triangle with a hole."""
    frame = [(0, 0), (0, 8000), (8000, 8000), (8000, 0), (0, 0),
             (2000, 2000), (6000, 2000), (6000, 6000), (2000, 6000),
             (2000, 2000), (0, 0)]
    triangle = [(10000, 0), (10000, 6000), (16000, 0), (10000, 0),
                (11000, 1000), (13000, 1000), (11000, 3000), (11000, 1000), (10000, 0)]
    leaf = (g.boundary(1, 0, frame) + g.boundary(1, 0, triangle)
            + g.boundary(1, 0, [(20000, 0), (23000, 0), (23000, 3000), (20000, 3000)]))
    if deep:
        cells = g.structure("LEAF", leaf) + g.structure(
            "TOP", g.sref("LEAF", 0, 0) + g.sref("LEAF", 0, 30000, angle=90))
    else:
        cells = g.structure("TOP", leaf)
    path = tmp_path / "mixed.gds"
    path.write_bytes(g.library(cells))
    return str(path)


def _klayout_twice_areas(path, windows):
    """KLayout's doubled area of the merged layer inside each window (its rows' boxes)."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    region = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0))).merged()
    return [2 * (region & kdb.Region(kdb.Box(*w))).area() for w in windows]


@pytest.mark.parametrize("deep", [False, True])
def test_mixed_layer_sums_rectilinear_windows_in_place(tmp_path, deep):
    """A layer of rectilinear and sloped polygons scans without copying its rectilinear ones.

    The frame and the box are rectilinear, the triangle is sloped (its 45-degree
    edges cross every window side on the grid, so each window's area is exact):
    the rectilinear windows are summed on the layer itself with the sloped
    polygon and its hole skipped, so no copy of the rectilinear polygons is made
    -- it was nearly the whole merged layer on a chip with a few sloped shapes.
    Every window's measurement equals KLayout's.
    """
    path = _mixed_path(tmp_path, deep)
    layer = davinci.Layout(path).read_layer(1, 0)
    scans, copies = _kernel.port_p6_stats()
    got = layer.with_density(tile_size=(5, 5), tile_step=(2.5, 2.5))
    assert _kernel.port_p6_stats() == [scans + 1, copies]
    rows, columns = answer(got)
    windows = [(min(x for x, _ in r), min(y for _, y in r), max(x for x, _ in r), max(y for _, y in r))
               for r in rows]
    assert len(windows) > 20
    assert columns["density_num2"] == _klayout_twice_areas(path, windows)
    assert any(0 < n < 2 * 5000 * 5000 for n in columns["density_num2"])


def test_empty_explicit_and_single_tile(layout_path, monkeypatch):
    layout = davinci.Layout(layout_path)
    empty = layout.read_layer(19, 0)
    monkeypatch.setattr(old.DensityMixin, "_density_scan", _forbidden)
    one = empty.with_density(tile_size=1, tile_origin=(0, 0), tile_count=(1, 1))
    many = empty.with_density(tile_size=1, tile_origin=(0, 0), tile_count=(2, 3))
    assert empty.with_density(tile_size=1).size == 0
    assert one.size == 0
    assert many.size == 6
    assert many._props.column("density_num2").tolist() == [0] * 6


def test_marker_and_keyword_forms(layout_path):
    layer = davinci.Layout(layout_path).read_layer(1, 0)
    marked = layer.with_density((0, 1), davinci.tile_size(8, 7),
                                davinci.tile_step(4, 3), davinci.tile_origin(-1, -2),
                                davinci.tile_count(5, 6), davinci.padding_zero)
    keyed = layer.with_density(0, 1, tile_size=(8, 7), tile_step=(4, 3),
                               tile_origin=(-1, -2), tile_count=(5, 6))
    assert answer(marked) == answer(keyed)


def test_raw_rows_count_overlaps(layout_path, monkeypatch):
    like = davinci.Layout(layout_path).read_layer(1, 0)
    xs = np.array([0, 2000, 2000, 0] * 2, np.int64)
    ys = np.array([0, 0, 2000, 2000] * 2, np.int64)
    region = _kernel.Region.from_rings(1 << 16, xs, ys, np.array([4, 4]), merge=False)
    layer = CppLayer.born("polygon", like, region, merged=False)
    layer._raw = True
    monkeypatch.setattr(old.DensityMixin, "_density_scan", _forbidden)
    before = _kernel.port_p6_stats()[0]
    got = layer.with_density(1.5, 3, tile_size=2, tile_count=(2, 1), tile_origin=(0, 0))
    assert _kernel.port_p6_stats()[0] == before + 1
    assert got.size == 1
    assert got._props.column("density_num2").tolist() == [16000000]
    assert got._props.column("density_den2").tolist() == [8000000]


def test_int32_extremes_and_width_refusal(layout_path):
    like = davinci.Layout(layout_path).read_layer(1, 0)
    corner = 2147483000
    xs = np.array([corner, corner+100, corner+100, corner], np.int64)
    ys = np.array([corner, corner, corner+100, corner+100], np.int64)
    layer = CppLayer.born("polygon", like, _kernel.Region.from_rings(
        1 << 16, xs, ys, np.array([4]), merge=False))
    got = layer.with_density(tile_size=0.1, tile_count=(2, 1),
                             tile_origin=(corner/1000, corner/1000))
    assert got._props.column("density_num2").tolist() == [20000, 0]
    with pytest.raises(OverflowError, match="coordinate width"):
        layer.with_density(tile_size=1, tile_count=(2, 1),
                           tile_origin=(corner/1000, corner/1000))


def test_exact_fraction_bounds_in_range_pair(layout_path):
    layer = davinci.Layout(layout_path).read_layer(1, 0)
    options = dict(tile_size=8, tile_step=4, tile_origin=(0, 0), tile_count=(4, 4))
    rational = layer.with_density((Fraction(1, 4), Fraction(3, 4)), **options)
    decimal = layer.with_density(0.25, 0.75, **options)
    assert answer(rational) == answer(decimal)
