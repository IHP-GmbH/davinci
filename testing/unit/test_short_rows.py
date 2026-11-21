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
"""A row of fewer than three vertices BEFORE ordinary rows: the rows after it keep their own values.

The polygon relation's groups skip a path of fewer than three vertices, so its group numbers and the layer's
rows part after such a row. Every reader of the relation that indexes a per-row column -- the joined properties
of a merge at any count, the net column of a merge, the counted ``interacting`` -- read the NEXT row's value
there. A layout read drops such rows; ``Layer.from_vertices`` keeps them, so the command surface reaches it.
Answers from klayout.db 0.30.9 (``data/short_rows``), which takes no part in the short row either.
"""
import json
import os

import numpy as np
import pytest

from davinci import _kernel
from davinci.layer import Layer
from davinci.props import Props
from davinci.store import LayerStore

ORACLE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "short_rows",
                                     "klayout_0_30_9.json")))


class _FlatRegistry:
    """A generated layer's registry: one store, one cell, no instance reference (flat)."""

    cell_count = 1

    def __init__(self):
        self.store = LayerStore()

    @staticmethod
    def variant_edges():
        empty = np.empty(0, dtype=np.uint32)
        return {"ref_cell_trans_id": empty, "parent_cell_trans_id": empty}


def _layer(rings, registry=None, number=1):
    """The rows as a registered flat layer, the short row kept."""
    registry = registry or _FlatRegistry()
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int32)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int32)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    layer = Layer.from_vertices(number, 0, x, y, sizes, layout=registry)
    layer._register(registry.store, is_original=True)
    return layer


def _rows(layer, with_w):
    """Per result row: its bbox, its area (dbu^2) and, with `with_w`, its w; sorted by bbox."""
    flat = layer.as_flat()
    out = []
    for row in range(int(flat.size)):                       # loop-ok: rows of a five-row fixture
        v = np.asarray(flat.vertices_of(row), dtype=np.int64)
        x, y = v[:, 0], v[:, 1]
        area = abs(int(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) // 2
        got = {"bbox": [int(x.min()), int(y.min()), int(x.max()), int(y.max())], "area": area}
        if with_w:
            got["w"] = float(flat.props["w"][row])
        out.append(got)
    return sorted(out, key=lambda r: r["bbox"])


@pytest.fixture(autouse=True)
def _cpp_route():
    yield


@pytest.mark.parametrize("count", [1, 2])
def test_merged_props_joins_the_rows_after_a_short_row(count):
    """``merged_props(count)``: the joined w of each merged polygon is klayout.db's (the short row's 100 joins
    nothing)."""
    layer = _layer(ORACLE["merge_rows"])
    layer._props = Props(layer.size)
    layer._props.put("w", np.array(ORACLE["merge_w"]))
    assert _rows(layer.merged_props(count), True) == ORACLE[f"merged_{count}"]


@pytest.mark.parametrize("name, counts", [("interacting_1_1", (1, 1)), ("interacting_2_up", (2,))])
def test_counted_interacting_counts_the_rows_after_a_short_row(name, counts):
    """``interacting(other, lo[, hi])`` on a subject whose first row is short: klayout.db's selection."""
    registry = _FlatRegistry()
    subject, argument = _layer(ORACLE["subject"], registry, 1), _layer(ORACLE["argument"], registry, 2)
    got = [r["bbox"] for r in _rows(subject.interacting(argument, *counts), False)]
    assert got == ORACLE[name]


def test_the_merge_members_name_the_rows_after_a_short_row():
    """The net column's rows (the lowest contributing row of each merged polygon) at a count of two: the layer's
    own rows 1 and 3 (the boxes' owners), not the next ones."""
    rings = ORACLE["merge_rows"]
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    source = _kernel.Region.from_rings(0, x, y, sizes, merge=False)
    merged = _kernel.port_p2_merge(source, 2)
    assert _kernel.port_p2_merge_members(source, merged).tolist() == [1, 3]
    start, rows = _kernel.port_p2_contributors(source, merged).columns()
    assert start.tolist() == [0, 2, 4] and rows.tolist() == [1, 2, 3, 4]
