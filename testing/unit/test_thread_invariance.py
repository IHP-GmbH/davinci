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
"""The thread count does not change the geometry of an answer.

THE RULE: an answer's GEOMETRY is the same at every thread count. The
order of the polygons and how many there are may differ; the region they
cover may not. Each case below is computed at 1, 4 and 12 threads and
the merged answers compared ring for ring (a merged region has one
canonical set of rings, so equal rings is equal geometry).

The cases are the places where the work is split by thread:

* a GROWTH THAT FUSES MORE THAN 1,024 SLOPED SHAPES into one polygon --
  that merge is cut into vertical bands, one per thread, and each band
  rounds the crossings of its sloped edges before the bands are joined;
  the band count came from the thread count (and one thread did not band
  at all), so the rounding, and with it the outline, moved by a unit
  with the thread count;
* DENSITY over sloped shapes in many windows -- per-window sums from
  several threads;
* a HIERARCHICAL MERGE of many placements -- constellations resolved in
  parallel and replayed in completion order.
"""
import json
import os

import pytest

import davinci
from davinci import _kernel

import _gdsgen as g
import _layoutgen

THREADS = (1, 4, 12)

#: An octagon whose sides have irregular slopes (29/24, 3/24 ...), so the
#: crossing of two grown neighbours lands off the grid.
OCTAGON = [(37, 11), (13, 40), (-11, 37), (-40, 13), (-37, -11), (-13, -40),
           (11, -37), (40, -13)]
PITCH = 90
SIDE = 34          # 34 x 34 = 1,156 octagons, more than one band's 1,024


def _octagons(offset_x=0, offset_y=0):
    """SIDE x SIDE octagons on PITCH, as GDS boundaries on 1/0."""
    return b"".join(
        g.boundary(1, 0, [(offset_x + i * PITCH + x, offset_y + j * PITCH + y)
                          for x, y in OCTAGON])
        for i in range(SIDE) for j in range(SIDE))       # loop-ok: args


def _flat_layout(root):
    return _layoutgen.write(os.path.join(root, "octagons.gds"),
                            g.library(g.structure("TOP", _octagons())))


def _hier_layout(root):
    """One cell of 4 x 4 octagons and a bar joining them, placed 12 x 12
    times so neighbouring placements touch: one constellation per row."""
    leaf = b"".join(
        g.boundary(2, 0, [(i * PITCH + x, j * PITCH + y) for x, y in OCTAGON])
        for i in range(4) for j in range(4))             # loop-ok: args
    leaf += g.boundary(2, 0, [(-5, -3), (4 * PITCH - 40, -3),
                              (4 * PITCH - 40, 3), (-5, 3)])
    top = g.aref("LEAF", 0, 0, 12, 12, 4 * PITCH - 45, 4 * PITCH - 7)
    return _layoutgen.write(os.path.join(root, "hier.gds"),
                            g.library(g.structure("LEAF", leaf)
                                      + g.structure("TOP", top)))


def _canonical(layer):
    """The layer's merged rings, each started at its least vertex, as a
    sorted list -- equal exactly when the merged regions are equal."""
    merged = layer.merged()
    rings = []
    for i in range(merged.size):                          # loop-ok: args
        pts = [(int(p[0]), int(p[1])) for p in merged.vertices_of(i)]
        k = min(range(len(pts)), key=lambda m: pts[m])
        rings.append(pts[k:] + pts[:k])
    return sorted(rings, key=json.dumps)


def _at_each_thread_count(compute):
    """compute() at every count in THREADS, the setting restored after."""
    before = _kernel.max_threads()
    out = {}
    try:
        for threads in THREADS:                           # loop-ok: args
            _kernel.set_threads(threads)
            out[threads] = compute()
    finally:
        _kernel.set_threads(before)
    return out


def _assert_same(answers):
    first = answers[THREADS[0]]
    assert first, "the case answered nothing -- it would prove nothing"
    for threads in THREADS[1:]:                           # loop-ok: args
        assert answers[threads] == first, \
            f"{threads} threads give other geometry than {THREADS[0]}"


def test_sloped_density_windows(tmp_path):
    path = _flat_layout(str(tmp_path))
    answers = _at_each_thread_count(
        lambda: _canonical(davinci.Layout(path).read_layer(1, 0).merged()
                           .with_density(0.3, 1.0, tile_size=0.2,
                                         tile_step=0.1)))
    _assert_same(answers)


def test_a_hierarchical_merge(tmp_path):
    path = _hier_layout(str(tmp_path))
    answers = _at_each_thread_count(
        lambda: _canonical(davinci.Layout(path).read_layer(2, 0)))
    _assert_same(answers)


@pytest.mark.parametrize("grow_um", [0.012, 0.0257])
def test_a_fused_sloped_growth_at_two_amounts(tmp_path, grow_um):
    """The growth again at two amounts, so the bands' seams cross the
    sloped edges at other places."""
    path = _flat_layout(str(tmp_path))
    answers = _at_each_thread_count(
        lambda: _canonical(davinci.Layout(path).read_layer(1, 0)
                           .sized(grow_um)))
    _assert_same(answers)
