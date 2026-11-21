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
"""``_kernel.extend_edges``: edges extruded into quadrilaterals, release 1.2.0's integers.

Held to release 1.2.0's ``extend_rings`` corner for corner -- axis-parallel and sloped edges,
point edges, distances of both signs, both coordinate widths. Command extrusion also checks the independent
integer reference (KLayout) where combined-offset rounding corrects 1.2.0's sloped answer. The 1.2.0
kernel's corners and the 1.2.0 commands' quadrilaterals are frozen in ``data/frozen/test_edge_extend.json``.
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _kernel
from davinci.settings import settings
from _frozen import Frozen

pytestmark = pytest.mark.host

FROZEN = Frozen(__file__)


def _edges(seed, n, dtype):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(-100000, 100000, size=n)
    y1 = rng.integers(-100000, 100000, size=n)
    dx = rng.integers(-3000, 3000, size=n)
    dy = rng.integers(-3000, 3000, size=n)
    kind = rng.integers(0, 4, size=n)
    dx = np.where(kind == 0, 0, dx)          # vertical
    dy = np.where(kind == 1, 0, dy)          # horizontal
    dx = np.where(kind == 2, dy, dx)         # 45 degrees
    point = rng.random(n) < 0.05
    dx, dy = np.where(point, 0, dx), np.where(point, 0, dy)
    return tuple(c.astype(dtype) for c in (x1, y1, x1 + dx, y1 + dy))


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("values", [(0, 0, 0, 7), (0, 0, 13, 0), (5, 9, 2, 11), (-3, 4, 0, -6), (0, 0, 0, 0)])
def test_the_corners_are_the_1_2_0_kernels(request, seed, dtype, values):
    cols = _edges(seed, 3000, dtype)
    got = _kernel.extend_edges(*cols, *values)
    assert got is not None
    assert got[0].dtype == np.dtype(dtype)
    mine, want = FROZEN.expect(request, [got[0].tolist(), got[1].tolist()])
    assert mine == want


def test_a_corner_past_the_width_is_refused():
    top = np.iinfo(np.int32).max
    cols = tuple(np.array([v], dtype=np.int32) for v in (top - 5, 0, top - 5, 100))
    # a vertical edge running UP: its inside (to the right) is +x, past the width
    assert _kernel.extend_edges(*cols, 0, 0, 0, 10) is None


def _write(path):
    def box(x0, y0, x1, y1):
        return g.boundary(1, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])

    cell = (box(0, 0, 1000, 400) + box(1200, 0, 1500, 900)
            + g.boundary(1, 0, [(2000, 0), (2600, 900), (3100, 0)]))
    return _layoutgen.write(path, g.library(g.structure("TOP", cell)))


@pytest.mark.parametrize("call", [lambda e: e.extended_in(0.05), lambda e: e.extended_out(0.03),
                                  lambda e: e.extended(0.01, 0.02, 0.03, 0.04),
                                  lambda e: e.centers(0, 0.95).extended_in(0.01)],
                         ids=["in", "out", "four", "centers"])
@pytest.mark.parametrize("route", ["cpp"])
def test_the_command_on_a_cpu_run_matches_reference(tmp_path, route, call, request):
    # "four": the C++ route against KLayout; the others: against release
    # 1.2.0's frozen quadrilaterals
    four = "four" in request.node.callspec.id.split("-")
    path = _write(str(tmp_path / "e.gds"))
    before = settings.device
    try:
        settings.device = "cpu"
        got = call(davinci.Layout(path).read_layer(1, 0).to_edges())
        x, y, sizes, _off = got.row_vertices()
        x, y, sizes = np.asarray(x), np.asarray(y), np.asarray(sizes)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        # AS A SET of quadrilaterals: the two routes listed a layer's edges
        # in different orders before `extended` saw them
        rows = sorted(tuple(zip(x[s:s + n].tolist(), y[s:s + n].tolist()))  # loop-ok: rows
                      for s, n in zip(starts.tolist(), sizes.tolist()))
    finally:
        settings.device = before
    assert rows, "the case must make quadrilaterals"
    if four:
        import klayout.db as db
        from hiercorpus.compare import snapshot, kl_snapshot

        reference = db.Layout()
        reference.read(path)
        want = db.Region(reference.top_cell().begin_shapes_rec(reference.layer(1, 0))).edges()
        answer = call(davinci.Layout(path).read_layer(1, 0).to_edges())
        assert snapshot(answer, properties=False, merged=True) == kl_snapshot(
            want.extended(10, 20, 30, 40, False), merged=True)
    else:
        # release 1.2.0's quadrilaterals, frozen
        mine, want = FROZEN.expect(request, rows, route=route)
        assert mine == want
