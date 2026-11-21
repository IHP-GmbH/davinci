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
"""The per-component totals by the C++ sweep answer what each component's merge answers.

The antenna's per-net totals -- each component's union area and boundary
length -- were read from one exact merge of every component (in bands of
its own) or, for a large one, strip by strip. ``_kernel.component_totals``
sweeps the Manhattan rings instead, without building a polygon.

What is pinned:

* hand-computed scenes -- overlapping boxes, a hole as a keyhole, a box
  abutting another for 1 dbu (the merge's rings walk that edge twice; the
  boundary is 42, not 44), boxes touching at a corner or along an edge,
  rings wound either way, a ring of zero area, numerically overlapping
  components that must not merge;
* the refusals: a sloped edge, and a ring crossing itself (the merge fills
  such a ring by itself; a figure eight's -1 lobe covered by another ring
  summed to 0 and read uncovered) -- the caller then merges;
* random Manhattan scenes (boxes, L shapes, frames, duplicates, many
  components laid over one another): area and perimeter per component
  equal to the per-component merge's (``_kernel.port_p5_net_geometry``),
  component for component, at 1 and 8 threads, through the route's
  per-component totals (``_port_p5_cmds.component_totals``: the sweep
  first, the merge where it declines) and the merge alone, and with every
  component swept in bands across it (the seams' runs counted once); and
  a scene built on the seams themselves.
"""

import numpy as np
import pytest

from davinci import _kernel
from davinci import _port_p5_cmds as P5


def _stream(rings):
    """(x, y, sizes) int64 columns of a list of rings."""
    x = np.array([p[0] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(r) for r in rings], dtype=np.int64)       # loop-ok: fixture
    return x, y, sizes


def _box(x0, y0, x1, y1, clockwise=False):
    """A box ring, counter-clockwise unless ``clockwise``."""
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return ring[::-1] if clockwise else ring


def _totals(rings, comp, n_comp, threads=0, band_vertices=0):
    """The sweep's (area, boundary) lists, or its refusal."""
    got = _kernel.component_totals(*_stream(rings), np.array(comp, dtype=np.int64), n_comp, True, threads,
                                   band_vertices)
    return got if isinstance(got, str) else (got[0].tolist(), got[1].tolist())


def test_overlapping_boxes():
    assert _totals([_box(0, 0, 10, 10), _box(5, 5, 15, 15)], [0, 0], 1) == ([175], [60])


def test_a_keyhole_ring_is_a_frame():
    # a 10x10 box with a 4x4 hole stitched in by a zero-width cut
    keyhole = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 3), (3, 3), (3, 7), (7, 7), (7, 3), (0, 3)]
    assert _totals([keyhole], [0], 1) == ([100 - 16], [40 + 16])


def test_a_one_dbu_abutment_is_walked_once():
    assert _totals([_box(0, 0, 10, 10), _box(10, 8, 11, 9)], [0, 0], 1) == ([101], [42])


def test_corner_and_edge_touches():
    corner = [_box(0, 0, 10, 10), _box(10, 10, 20, 20)]
    edge = [_box(0, 0, 10, 10), _box(10, 0, 20, 10, clockwise=True)]
    assert _totals(corner, [0, 0], 1) == ([200], [80])
    assert _totals(edge, [0, 0], 1) == ([200], [60])


def test_zero_area_rings_add_nothing():
    flat = [(0, 0), (10, 0), (10, 0), (0, 0)]
    spike = [(20, 0), (30, 0), (20, 0)]
    assert _totals([_box(0, 0, 5, 5), flat, spike], [0, 0, 1], 2) == ([25, 0], [20, 0])


def test_components_laid_over_one_another_stay_apart():
    rings = [_box(0, 0, 10, 10), _box(0, 0, 10, 10), _box(5, 0, 15, 10)]
    assert _totals(rings, [0, 1, 1], 3) == ([100, 150, 0], [40, 50, 0])


def test_refusals():
    assert _totals([[(0, 0), (10, 0), (0, 10)]], [0], 1) == "sloped edge"
    # one path: [0,10]^2 counter-clockwise, then [10,15]^2 clockwise from the
    # shared corner -- positive as a whole (100 - 25), so the small lobe
    # winds -1, which the merge fills and the sweep cannot read
    eight = [(0, 0), (10, 0), (10, 10), (10, 15), (15, 15), (15, 10), (10, 10), (0, 10)]
    assert _totals([eight], [0], 1) == "ring crosses itself"
    # and when the lobes cancel (both 10x10), the ring is not turned: the
    # same refusal, never a zero area
    even = [(0, 0), (10, 0), (10, 10), (10, 20), (20, 20), (20, 10), (10, 10), (0, 10)]
    assert _totals([even], [0], 1) == "ring crosses itself"


def test_a_self_crossing_ring_under_another_ring_is_answered_by_the_merge():
    """A figure eight whose -1 lobe another ring of the component covers: the merge fills the eight by itself
    (area 5, boundary 12 -- KLayout's answer too); the summed winding is 0 on that lobe, which the sweep would read
    as uncovered (4 / 8). The sweep refuses the self-crossing ring, so the totals are the merge's."""
    eight = [(0, 1), (3, 1), (3, 0), (2, 0), (2, 3), (0, 3)]
    rings = [eight, _box(2, 0, 3, 1)]
    assert _totals(rings, [0, 0], 1) == "ring crosses itself"
    assert _cpp_totals(rings, [0, 0], 1, sweep=True) == ([5], [12])
    assert _cpp_totals(rings, [0, 0], 1, sweep=False) == ([5], [12])


@pytest.mark.parametrize("reverse_eight", [False, True])
def test_a_covered_figure_eight_whose_cover_also_overlaps_its_positive_lobe(reverse_eight):
    """A figure eight (lobes 20x20 and 10x10 crossing at (20, 10)) under a box that covers its -1 lobe AND overlaps its
    +1 lobe: KLayout 0.30.9's merge answers area 775, perimeter 140 (the eight filled by itself, then the union). The
    summed winding is 0 on the covered lobe, which read uncovered gives 675 / 180."""
    eight = [(0, 10), (30, 10), (30, 0), (20, 0), (20, 30), (0, 30)]
    rings = [eight[::-1] if reverse_eight else eight, _box(15, -5, 35, 15)]
    assert _totals(rings, [0, 0], 1) == "ring crosses itself"
    assert _cpp_totals(rings, [0, 0], 1, sweep=True) == ([775], [140])
    assert _cpp_totals(rings, [0, 0], 1, sweep=False) == ([775], [140])


def _random_scene(rng, n_comp, count, size):
    """Random Manhattan copies: boxes, L shapes, frames as keyholes, duplicates; components over one another."""
    rings, comp = [], []
    for _ in range(count):                                # loop-ok: fixture
        c = int(rng.integers(n_comp))
        x, y = (int(v) for v in rng.integers(0, size, 2))
        w, h = (int(v) for v in rng.integers(1, size // 8 + 2, 2))
        kind = int(rng.integers(4))
        cw = bool(rng.integers(2))
        if kind == 0:
            ring = _box(x, y, x + w, y + h)
        elif kind == 1:
            ring = [(x, y), (x + 2 * w, y), (x + 2 * w, y + h), (x + w, y + h), (x + w, y + 2 * h), (x, y + 2 * h)]
        elif kind == 2:
            ring = [(x, y), (x + 3 * w, y), (x + 3 * w, y + 3 * h), (x, y + 3 * h), (x, y + h),
                    (x + w, y + h), (x + w, y + 2 * h), (x + 2 * w, y + 2 * h), (x + 2 * w, y + h), (x, y + h)]
        else:
            ring = rings[-1] if rings else _box(x, y, x + w, y + h)
            c = comp[-1] if comp else c
        rings.append(ring[::-1] if cw else ring)
        comp.append(c)
    return rings, comp


def _cpp_totals(rings, comp, n_comp, sweep):
    """The route's per-component totals (sweep on), or the per-component merge alone (sweep off).

    Returns
    -------
    tuple of list
        Area and boundary length per component.
    """
    x, y, sizes = _stream(rings)
    labels = np.array(comp, dtype=np.int64)
    if sweep:
        copies = {"cbounds": [0, len(rings)], "streams": [(x, y, sizes)], "comp": labels}
        got = P5.component_totals(copies, 0, n_comp, labels, perimeter=True)
    else:
        got = _kernel.port_p5_net_geometry(x, y, sizes, labels, n_comp, True, geometry=False)[2:]
    return np.asarray(got[0]).tolist(), np.asarray(got[1]).tolist()


@pytest.mark.parametrize("seed", range(12))
def test_random_scenes_answer_what_the_merge_answers(seed):
    rng = np.random.default_rng(seed)
    n_comp = int(rng.integers(1, 40))
    rings, comp = _random_scene(rng, n_comp, int(rng.integers(20, 600)), int(rng.choice([50, 400, 5000])))
    merged = _cpp_totals(rings, comp, n_comp, sweep=False)
    assert _cpp_totals(rings, comp, n_comp, sweep=True) == merged
    threads_before = _kernel.max_threads()
    try:
        for threads in (1, 8):                            # loop-ok: two thread counts
            _kernel.set_threads(threads)
            assert _totals(rings, comp, n_comp) == merged, f"{threads} threads"
            # every component of more than 8 vertices swept in bands (up to
            # one per thread): the seams' corrections must give the same sums
            assert _totals(rings, comp, n_comp, band_vertices=8) == merged, f"{threads} threads, banded"
    finally:
        _kernel.set_threads(threads_before)


def test_a_run_across_a_seam_is_one_run():
    """A box spanning several bands, a box ending on a seam's coordinate, and two boxes meeting on it."""
    rings = [_box(0, 0, 100, 100), _box(200, 0, 300, 50), _box(200, 50, 300, 100), _box(400, 0, 410, 7)]
    expected = ([100 * 100 + 100 * 100 + 70], [400 + 400 + 34])
    for band_vertices in (0, 1, 2, 4):                    # loop-ok: band sizes
        threads_before = _kernel.max_threads()
        try:
            _kernel.set_threads(8)
            assert _totals(rings, [0, 0, 0, 0], 1, band_vertices=band_vertices) == expected, band_vertices
        finally:
            _kernel.set_threads(threads_before)
