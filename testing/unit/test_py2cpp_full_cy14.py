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
"""Compare placement exports, box propagation and projection admission with small hierarchy models."""

import gc

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core

pytestmark = pytest.mark.host
TRIANGLE = [(0, 1), (0, 4), (3, 1)]


def _open(tmp_path, prune=False, count=1, skew=False):
    shape = gds.boundary(1, 0, TRIANGLE)
    leaves = b"".join(gds.structure(f"L{i}", shape) for i in range(count))
    singles = b"".join(gds.sref(f"L{i}", 10, 2, reflect=True, mag=i + 2 if skew else 1)
                       for i in range(count))
    top = gds.structure("TOP", shape + singles * 2 + gds.aref("L0", 30, 4, 2, 1, 5, 4))
    dead = gds.structure("DEAD", gds.sref("TOP", 0, 0) + gds.aref("L0", 1, 1, 3, 1, 4, 4))
    path = tmp_path / f"graph-{count}-{prune}-{skew}.gds"
    path.write_bytes(gds.library(leaves + top + (dead if prune else b"")))
    db = _core.Layout(str(path))
    db.read_layer(1)
    return db, _core.PlacementTree(db, list(db.cells.names).index("TOP"))


def _graph(db, top):
    cell = db.cell_trans_columns()["cell"].astype(np.int64)
    edges = db.variant_edges()
    p, c = (cell[edges[key]] for key in ("parent_cell_trans_id", "ref_cell_trans_id"))
    reached = {top}
    while True:
        grew = reached | {child for parent, child in zip(p, c) if parent in reached}
        if reached == grew:
            break
        reached = grew
    live = np.isin(p, list(reached))
    rows = tuple(np.flatnonzero(np.isin(cell[table["parent_cell_trans_id"]], list(reached)))
                 for table in (db.instance_columns(), db.array_instance_columns()))
    return (p[live], c[live]), None if len(reached) == db.cell_count else rows


def _carry(edges, content):
    flags = np.array(content, dtype=np.uint8).astype(bool)
    while True:
        before = flags.copy()
        for parent, child in zip(*edges):
            flags[parent] |= flags[child]
        if np.array_equal(flags, before):
            return flags


def _equal(got, want):
    assert type(got) is type(want)
    if isinstance(want, tuple):
        assert len(got) == len(want)
        for a, b in zip(got, want):
            _equal(a, b)
    elif isinstance(want, np.ndarray):
        np.testing.assert_array_equal(got, want)
        assert got.dtype == want.dtype and got.flags.writeable
    else:
        assert got == want


def test_top_without_placements(tmp_path):
    path = tmp_path / "single.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, TRIANGLE))))
    db = _core.Layout(str(path))
    db.read_layer(1)
    tree = _core.PlacementTree(db)
    edges, rows = _graph(db, tree.top)
    _equal(tree.live_edges(), edges)
    _equal(tree.live_rows(), rows)
    for value in (0, 255):
        _equal(tree.carries([value]), _carry(edges, [value]))


@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("skew", [False, True])
def test_graph_exports_and_carries(tmp_path, prune, skew):
    db, tree = _open(tmp_path, prune, skew=skew)
    edges, rows = _graph(db, tree.top)
    for _ in range(2):
        got = tree.live_edges()
        _equal(got, edges)
        got[1].fill(-1)
        got = tree.live_rows()
        _equal(got, rows)
        if rows is not None:
            got[0].fill(-1)
    for cell in range(db.cell_count):
        flags = np.zeros(2 * db.cell_count, np.uint8)[::2]
        flags[cell] = 253
        _equal(tree.carries(flags), _carry(edges, flags))
    parts = tree.nonorthogonal_parts()
    ref = [(0., 2., True)] if skew else []
    for k, (name, dtype) in enumerate([("angle", float), ("mag", float), ("mirror", bool)]):
        _equal(parts[name], np.array([p[k] for p in ref], dtype))
    with pytest.raises(ValueError) as err:
        tree.carries(np.empty((0, 3)))
    assert str(err.value) == "carries: one flag per cell expected"


def _box_inputs(db, dtype):
    ct = db.cell_trans_columns()
    cell = ct["cell"].astype(np.int64)
    ident = np.full(db.cell_count, -1, np.int64)
    identity = (ct["angle"] == 0) & (ct["mag"] == 1) & ~ct["mirror"]
    ident[cell[identity]] = np.flatnonzero(identity)
    matrix = [v.astype(dtype) for v in (ct["mag"], np.zeros(len(cell)), np.zeros(len(cell)),
                                        np.where(ct["mirror"], -ct["mag"], ct["mag"]))]
    local = np.zeros((4, len(cell)), dtype)
    has = np.zeros(len(cell), np.uint8)
    leaf = ident[list(db.cells.names).index("L0")]
    local[:, leaf] = (-3, 1, 3, 4)
    has[leaf] = 1
    return local, has, matrix, ident, cell


@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("unaligned", [False, True])
def test_variant_boxes_in_place(tmp_path, dtype, unaligned):
    db, tree = _open(tmp_path, skew=True)
    box, has, matrix, ident, cell = _box_inputs(db, dtype)
    if unaligned:
        buffers = []
        for column in (box, *matrix):
            view = np.ndarray(column.shape, dtype, buffer=bytearray(column.nbytes + 1), offset=1)
            view[...] = column
            buffers.append(view)
        box, *matrix = buffers
    want, present = box.copy(), has.copy()
    leaf = list(db.cells.names).index("L0")
    for v in np.flatnonzero(cell == leaf):
        a, _, _, d = [col[v] for col in matrix]
        points = [(a * x, d * y) for x in (-3, 3) for y in (1, 4)]
        xs, ys = zip(*points)
        want[:, v] = min(xs), min(ys), max(xs), max(ys)
        present[v] = 1
    # Enumerate the two mirrored, doubled singles and the two identity lattice sites.
    points = [(dx + mag * x, dy + sy * mag * y)
              for dx, dy, mag, sy in [(10, 2, 2, -1)] * 2 + [(30, 4, 1, 1), (35, 4, 1, 1)]
              for x in (-3, 3) for y in (1, 4)]
    xs, ys = zip((0, 0), *points)
    want[:, ident[tree.top]] = min(xs), min(ys), max(xs), max(ys)
    present[ident[tree.top]] = 1
    assert tree.variant_boxes(box, has, matrix, ident, cell) is None
    _equal(box, want)
    _equal(has, present)
    assert tree.variant_boxes([], np.empty(0, np.uint8), [], ident, cell[:0]) is None
    for owners, ids, msg in [(cell + db.cell_count, ident + 100,
                              f"variant_boxes: variant 0 names cell {cell[0] + db.cell_count}, "
                              f"outside the layout's {db.cell_count}"),
                             (cell, ident[:0], "variant_boxes: columns shorter than the variant count")]:
        with pytest.raises(ValueError) as err:
            tree.variant_boxes(box, has, matrix, ids, owners)
        assert str(err.value) == msg


@pytest.mark.parametrize("method", ["expand", "project"])
def test_public_projection_and_error_order(tmp_path, method):
    db, tree = _open(tmp_path, prune=True)
    _, _, _, ident, _ = _box_inputs(db, np.int64)
    x, y = (np.asarray(c, np.int32) for c in zip(*TRIANGLE))
    rows = (x, y.astype(np.int64), [0], [3], [ident[tree.top]])
    call = getattr(tree, method)
    _equal(call(*rows), (np.array([3], np.int64), x, y))
    empty = (np.empty(0, np.int64), x[:0], y[:0])
    _equal(call(x[:0], y[:0], [], [], [], budget=0), empty)
    _equal(call(x, y, [0], [3], [ident[list(db.cells.names).index("DEAD")]]), empty)
    for args, opts, cls, msg in [
        ((x, y[:1], [], [3], []), {}, ValueError, f"{method}: start, size and owner need one entry per ring"),
        ((x, y[:1], [0], [3], [0]), {}, ValueError, f"{method}: x and y hold 3 and 1 vertices"),
        ((x.astype(float), y, [0], [3], [0]), {}, TypeError,
         f"{method}: coordinates must be int32 or int64, not float64"),
        ((x, y, [0], [4], [2**32 - 1]), {"budget": 0}, ValueError, "flatten: ring 0's vertices lie outside x / y"),
        (rows, {"budget": 31}, MemoryError, "flatten: the flat projection takes 32 bytes, over the budget of 31"),
    ]:
        with pytest.raises(cls) as err:
            call(*args, **opts)
        assert type(err.value) is cls and str(err.value) == msg
    del err, db
    gc.collect()
    with pytest.raises(RuntimeError) as err:
        call(None, None, None, None, None)
    assert str(err.value) == "placement tree: its layout has been closed"
