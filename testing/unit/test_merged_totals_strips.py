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
"""An oversized Manhattan component's totals are merged strip by strip, and equal its whole merge exactly.

The antenna's per-net totals fall to the C++ merge when the sweep declines (a ring crossing itself). Merged whole, a
component's merge grows with all its vertices: on IHP FMD_QNC_LNA_2_45 the antenna's metal1 holds one component of
780,836 Manhattan copies (7.8 M vertices) and the check rose from 158 to 2,070 MiB. Release 1.2.0 cut such a
component into horizontal strips (hier/component_merge.py `_add_oversized_totals` / `_stripwise_totals` at
7e98fa4d); ``component_merged_totals`` now does, one strip at a time, for a component above the batch whose every
edge is horizontal or vertical (a component with a sloped edge is merged whole, so no cut crosses a sloped edge).
The counter (``merged_totals_strips``) shows the strips; the area and the boundary length equal the whole merge's.
"""

import numpy as np
import pytest

from davinci import _kernel
from davinci import _port_p5_cmds as P5

pytestmark = pytest.mark.host


def _box(x0, y0, x1, y1):
    return [x0, x1, x1, x0], [y0, y0, y1, y1]


def _scene(seed, sloped=False, self_crossing=True):
    """One large Manhattan component (component 0) of overlapping boxes and frames (holes) in a band, a few small
    components, optionally a self-crossing Manhattan ring and a sloped diamond in component 0."""
    rng = np.random.default_rng(seed)
    rings, comps = [], []
    for _ in range(300):  # loop-ok: fixture
        x0, y0 = int(rng.integers(0, 400)), int(rng.integers(0, 2000))
        w, h = int(rng.integers(5, 60)), int(rng.integers(5, 60))
        rings.append(_box(x0, y0, x0 + w, y0 + h))
        comps.append(0)
    for k in range(20):  # loop-ok: fixture -- frames: four boxes around a hole
        x0, y0 = 500 + 60 * (k % 4), 100 * k
        for b in ((0, 0, 40, 8), (0, 32, 40, 40), (0, 0, 8, 40), (32, 0, 40, 40)):  # loop-ok: fixture
            rings.append(_box(x0 + b[0], y0 + b[1], x0 + b[2], y0 + b[3]))
            comps.append(0)
    if self_crossing:  # crosses itself at (10, 1000): an edge up from y=990 meets the edge along y=1000
        rings.append(([0, 20, 20, 10, 10, 0], [1000, 1000, 1020, 1020, 990, 990]))
        comps.append(0)
    if sloped:  # a diamond across the band, where cuts fall
        rings.append(([200, 260, 200, 140], [900, 1000, 1100, 1000]))
        comps.append(0)
    for c in (1, 2, 3):  # loop-ok: fixture
        rings.append(_box(1000 * c, 0, 1000 * c + 30, 30))
        comps.append(c)
    x = np.array([v for r in rings for v in r[0]], dtype=np.int64)
    y = np.array([v for r in rings for v in r[1]], dtype=np.int64)
    sizes = np.array([len(r[0]) for r in rings], dtype=np.int64)
    return x, y, sizes, np.array(comps, dtype=np.int64)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("width", [np.int64, np.int32])
def test_strips_equal_the_whole_merge(seed, width):
    x, y, sizes, comp = _scene(seed)
    x, y = x.astype(width), y.astype(width)
    whole = _kernel.component_merged_totals(x, y, sizes, comp, 4, True, batch_vertices=0)
    before = _kernel.merged_totals_strips()
    cut = _kernel.component_merged_totals(x, y, sizes, comp, 4, True, batch_vertices=200)
    after = _kernel.merged_totals_strips()
    assert after[0] - before[0] == 1                         # component 0 alone is above the batch
    assert after[1] - before[1] >= 5                         # ~1,500 vertices at 200 a strip
    assert after[2] < int(sizes[comp == 0].sum())            # a strip holds part of the component
    np.testing.assert_array_equal(cut[0], whole[0])
    np.testing.assert_array_equal(cut[1], whole[1])
    assert int(whole[0][0]) > 0 and int(whole[1][0]) > 0


def test_a_component_with_a_sloped_edge_is_merged_whole():
    x, y, sizes, comp = _scene(7, sloped=True)
    whole = _kernel.component_merged_totals(x, y, sizes, comp, 4, True, batch_vertices=0)
    before = _kernel.merged_totals_strips()
    cut = _kernel.component_merged_totals(x, y, sizes, comp, 4, True, batch_vertices=200)
    assert _kernel.merged_totals_strips()[0] - before[0] == 0
    np.testing.assert_array_equal(cut[0], whole[0])
    np.testing.assert_array_equal(cut[1], whole[1])


@pytest.mark.parametrize("seed", range(3))
def test_the_split_with_declined_sweeps_equals_the_whole_merge(seed, monkeypatch):
    """The native split (M - S + B u S) with a sloped ring (B) and a self-crossing Manhattan ring: both sweeps
    decline, M and S go to the merge -- M by strips -- and the totals equal the whole layer's per-net merge (the
    answer the caller took before)."""
    x, y, sizes, comp = _scene(seed, sloped=True)
    monkeypatch.setattr(P5, "totals_batch_vertices", lambda vertices: 200)
    before = _kernel.merged_totals_strips()
    got = P5.split_totals((x, y, sizes), comp, 4, True)
    assert got is not None
    assert _kernel.merged_totals_strips()[0] - before[0] >= 1    # M's component 0 by strips
    whole = _kernel.port_p5_net_geometry(x, y, sizes, comp, 4, True, geometry=False)[2:]
    np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(whole[0]))
    np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(whole[1]))
