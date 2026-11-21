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
"""A deep ``|`` on a CPU run: resolved and merged per frame in C++, the frozen polygons.

The route's deep union (``_cppcmds._deep_union``) answers two deep operands in
their cells; on a CPU run ``_host_deep_union`` does it: both operands' rows
resolved at halo zero in C++, each frame merged by the geometry core. Held
here on deep-generated operands (two deep ``sized`` answers) over turned,
mirrored and abutting placements: the flat polygons (box and area of each)
equal the frozen 1.2.0 answer.
"""

import numpy as np
import pytest

import _gdsgen as G

import davinci
from davinci.settings import settings

pytestmark = pytest.mark.host


def _box(layer, x0, y0, x1, y1):
    return G.boundary(layer, 0, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


@pytest.fixture()
def placed(tmp_path):
    cell = (_box(1, 0, 0, 3000, 1000) + _box(1, 2000, 0, 3000, 2500)
            + _box(2, 2900, 900, 4000, 1100) + _box(2, 100, 1500, 900, 1900))
    top = (G.sref("A", 0, 0) + G.sref("A", 20000, 0, angle=90.0) + G.sref("A", 0, 20000, reflect=True)
           + G.sref("A", 4000, 0) + _box(2, 3990, 400, 4010, 600))
    path = str(tmp_path / "union.gds")
    with open(path, "wb") as fh:
        fh.write(G.library(G.structure("A", cell) + G.structure("TOP", top)))
    return path


def _polygons(layer):
    flat = layer.flatten()
    x, y, sizes, _off = flat.row_vertices()
    x, y, sizes = (np.asarray(c).astype(np.int64) for c in (x, y, sizes))  # loop-ok: three
    out, at = [], 0
    for n in sizes.tolist():                          # loop-ok: test
        px, py = x[at:at + n], y[at:at + n]
        twice = int(np.dot(px, np.roll(py, -1)) - np.dot(py, np.roll(px, -1)))
        out.append((int(px.min()), int(py.min()), int(px.max()), int(py.max()), abs(twice)))
        at += n
    return sorted(out)


def _union(path):
    before = (settings.device, settings.flat_ratio_force_flattening)
    try:
        settings.device = "cpu"
        settings.flat_ratio_force_flattening = 0.999999
        layout = davinci.Layout(path)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        return _polygons((a.sized(0.05) | b.sized(0.05)).merged())
    finally:
        settings.device, settings.flat_ratio_force_flattening = before


def test_the_host_deep_union_is_the_1_2_0_answer(request, placed):
    # the 1.2.0 union on the same layout is frozen in
    # data/frozen/test_deep_union_host.json (see _frozen); it was not empty
    from _frozen import Frozen

    got = _union(placed)
    assert got
    got, ref = Frozen(__file__).expect(request, got)
    assert got == ref
