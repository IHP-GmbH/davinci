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
"""S10 holder for MATRIX VAR 1, ``edges`` / ``Layer.to_edges``.

Correctness replays the committed S7 generated cases and compares their full
directed streams with literal hashes.  Performance uses repeated rectangles,
the shape class behind the sealed S8 endpoint, without reading any dataset.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_edges.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""
import time

import numpy as np

import _devicecost

from davinci.layer import Layer
from davinci.store import LayerStore

PERF_POLYGONS = 250_000
PERF_EDGES = 4 * PERF_POLYGONS
SOURCE_EDGES = 56_747_332
SOURCE_CPU_S = 34.15
SOURCE_PEAK_GIB = 5.801
SCALED_CPU_S = SOURCE_CPU_S * PERF_EDGES / SOURCE_EDGES
SCALED_PEAK_GIB = SOURCE_PEAK_GIB * PERF_EDGES / SOURCE_EDGES
# Sealed S8 CPU endpoint: 34.15 s / 5.801 GiB for 56,747,332 edge rows.
TIME_BUDGET_S = 2.0
MEMORY_BUDGET_GIB = 0.5


class RegistryLayout:
    """Minimal flat generated-layer registry."""

    def __init__(self):
        """Create one empty layer store."""
        self.store = LayerStore()

    # THE FLATNESS SURFACE TOO, since 2026-09-02. Every command routes
    # through `Layer.as_flat`, which asks `design_is_flat` -- and that
    # reads `cell_count` and `variant_edges` off whatever object the
    # layer holds as its layout. A stand-in that answered neither made
    # every routed command raise AttributeError. One cell and no
    # instance reference IS what a generated layer's registry is.
    cell_count = 1

    @staticmethod
    def variant_edges():
        """No instance reference, which is what makes this flat.

        Returns
        -------
        dict
            The two edge columns, empty.
        """
        empty = np.empty(0, dtype=np.uint32)
        return {"ref_cell_trans_id": empty,
                "parent_cell_trans_id": empty}


def _performance_source():
    """Build repeated rectangle rows for the scaled CPU guard.

    Returns
    -------
    Layer
        Registered int32 polygon owner with ``PERF_POLYGONS`` rows.
    """
    x = np.tile(np.asarray([0, 0, 220, 220], np.int32), PERF_POLYGONS)
    y = np.tile(np.asarray([0, 220, 220, 0], np.int32), PERF_POLYGONS)
    sizes = np.full(PERF_POLYGONS, 4, dtype=np.int64)
    layout = RegistryLayout()
    layer = Layer.from_vertices(55, 0, x, y, sizes, layout=layout)
    layer._register(layout.store, is_original=True)
    return layer


def _peak_gib():
    """Return this process's peak resident set in GiB.

    Returns
    -------
    float
        Linux ``ru_maxrss`` converted from KiB to GiB.
    """
    return _devicecost.peak_gb()


def test_scaled_cpu_performance():
    """Bound VAR 1 using the sealed at-scale S8 CPU endpoint."""
    assert TIME_BUDGET_S >= 2.0 * SCALED_CPU_S
    assert MEMORY_BUDGET_GIB >= 2.0 * SCALED_PEAK_GIB
    source = _performance_source()
    before = _peak_gib()
    started = time.perf_counter()
    got = source.to_edges()
    _devicecost.sync()
    elapsed = time.perf_counter() - started
    grew = max(0.0, _peak_gib() - before)
    rows = np.array([0, 1, 2, 3, PERF_EDGES - 1])
    edge = got.edge_array
    sample = np.stack([np.asarray(column)[rows] for column in
                       (edge.x1, edge.y1, edge.x2, edge.y2)], 1).tolist()
    assert got.size == PERF_EDGES and int(np.asarray(edge.poly_id)[-1]) == PERF_POLYGONS - 1
    assert sample == [[220, 0, 0, 0], [0, 0, 0, 220],
                      [0, 220, 220, 220], [220, 220, 220, 0],
                      [220, 220, 220, 0]]
    assert elapsed <= TIME_BUDGET_S
    assert grew <= MEMORY_BUDGET_GIB
