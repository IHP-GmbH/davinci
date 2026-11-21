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

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_edges.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import hashlib
import json
import os

import numpy as np
import pytest

from davinci.layer import Layer
from davinci.store import LayerStore


# The committed oracle is the unit suite's own, beside these
# tests: two dirnames up is ``davinci/testing``.
TESTING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORACLE_PATH = os.path.join(
    TESTING, "unit", "data", "edges", "klayout_0_30_9.json")
with open(ORACLE_PATH, encoding="utf-8") as _fixture:
    CASES = json.load(_fixture)["cases"]

EXPECTED = {
    "case": (65_572, np.int32,
             "1ed7affbb08c78a565d8b2a7055aa38596cf6e668f542b8aebccfb240b36b595",
             "7b8b37fc394ec151a26524497ea3bfff762fc113d3b7468e55e5bfb9987a2ba6"),
    "int64": (8, np.int64,
              "95f6d4a555b91fcd9d4b9ad6e3f3460f9d26b9ef1af72dacd376a398f826c5f2",
              "2d74f019f510adccd8c4dbe5a802287a93b7176213acf4373de35c4e5a508242"),
    "empty": (0, np.int32,
              "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
              "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"),
}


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


def _ring(record):
    """Expand one committed literal or closed-form ring.

    Parameters
    ----------
    record : dict
        Ring record from the committed S7 fixture.

    Returns
    -------
    tuple of tuple
        Integer ``(x, y)`` vertices.
    """
    if "points" in record:
        return tuple(tuple(point) for point in record["points"])
    spec = record["generator"]
    assert spec["kind"] == "x_monotone_zigzag"
    x0, y0, count = spec["x0"], spec["y0"], spec["sloped_edges"]
    middle = tuple((x0 + i, y0 + (i & 1)) for i in range(1, count + 1))
    return ((x0, 0), (x0, y0), *middle, (x0 + count, 0))


def _source(rings, dtype):
    """Build and register one owning polygon layer.

    Parameters
    ----------
    rings : sequence
        Polygon vertex sequences.
    dtype : numpy dtype
        Dynamic coordinate width.

    Returns
    -------
    Layer
        Registered owning polygon layer.
    """
    points = tuple(point for ring in rings for point in ring)
    x = np.asarray([point[0] for point in points], dtype=dtype)
    y = np.asarray([point[1] for point in points], dtype=dtype)
    sizes = np.asarray([len(ring) for ring in rings], dtype=np.int64)
    layout = RegistryLayout()
    layer = Layer.from_vertices(55, 0, x, y, sizes, layout=layout)
    layer._register(layout.store, is_original=True)
    return layer


def _digest(array, provenance=False):
    """Hash an edge array in the S7 row convention.

    Parameters
    ----------
    array : davinci.arrays.EdgeArray
        Generated owning edge payload.
    provenance : bool, optional
        Append the ultimate polygon id to every endpoint row.

    Returns
    -------
    str
        SHA-256 of compact JSON rows.
    """
    columns = [array.x1, array.y1, array.x2, array.y2]
    if provenance:
        columns.append(array.poly_id)
    rows = np.column_stack(columns).tolist() if array.size else []
    raw = json.dumps(rows, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["stem"])
def test_committed_s7_stream(case):
    """Reassert all 65,580 sealed rows and generated-owner facts."""
    rings = tuple(_ring(record) for record in case["rings"])
    source = _source(rings, getattr(np, case["coord_dtype"]))
    got = source.raw().to_edges()           # the sealed stream is as drawn
    count, dtype, edge_hash, owner_hash = EXPECTED[case["stem"]]
    assert got.lay_type == "edge" and not got.is_ref
    assert got.lay_id != source.lay_id and got.size == count
    assert got.edge_array.x1.dtype == np.dtype(dtype)
    assert got.edge_array.poly_id.dtype == np.dtype(np.int64)
    assert got.layout.store.base(got.lay_id).edge_array is got.edge_array
    assert _digest(got.edge_array) == edge_hash
    assert _digest(got.edge_array, provenance=True) == owner_hash
