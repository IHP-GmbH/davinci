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
"""Expand stored rings at both coordinate widths and compare every placed row with explicit images."""

from math import ceil, floor

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core

pytestmark = pytest.mark.host
HULL = [(0, 0), (6, 0), (6, 6), (0, 6)]
HOLE = [(1, 1), (1, 3), (3, 3), (3, 1)]
EDGE = [(0, 1), (3, 4)]
# (cell, dx, dy, magnification, reflected). The array expands in column order.
IMAGES = [("TOP", 0, 0, 1, False), ("LEAF", 10, 0, 2, True), ("LEAF", 10, 0, 2, True),
          ("LEAF", 40, 12, 1, False), ("LEAF", 60, 12, 1, False)]


def _open(tmp_path, dtype):
    shape = gds.boundary(1, 0, HULL)
    top = shape + 2 * gds.sref("LEAF", 10, 0, mag=2., reflect=True) + gds.aref("LEAF", 40, 12, 2, 1, 20, 20)
    if dtype == np.int64:
        top += gds.path(99, 0, [(2_000_000_000, 0), (2_000_000_000, 10)], 2_000_000_000)
    path = tmp_path / "width.gds"
    path.write_bytes(gds.library(gds.structure("LEAF", shape) + gds.structure("TOP", top)))
    db = _core.Layout(str(path))
    if dtype == np.int64:
        db.read_layer(99)
    layer = db.read_layer(1)
    assert db.coord_width == np.dtype(dtype).name
    ct = db.cell_trans_columns()
    ids = {db.cells.names[int(cell)]: i for i, (cell, mag, flip) in
           enumerate(zip(ct["cell"], ct["mag"], ct["mirror"])) if mag == 1 and not flip}
    return db, _core.PlacementTree(db), ids, layer


def _columns(rows, ids, dtype):
    points = np.asarray([p for _, ring in rows for p in ring], dtype).reshape(-1, 2)
    sizes = np.array([len(ring) for _, ring in rows], np.int64)
    return (points[:, 0], points[:, 1], np.cumsum(np.r_[0, sizes], dtype=np.int64)[:-1], sizes,
            np.array([ids[c] for c, _ in rows], np.uint32))


def _away(value):
    return floor(value + .5) if value >= 0 else ceil(value - .5)


def _hits(points, windows):
    if windows is None:
        return True
    if not points:
        return False
    xs, ys = zip(*points)
    return any(a <= c and b <= d and a <= max(xs) and min(xs) <= c and b <= max(ys) and min(ys) <= d
               for a, b, c, d in windows)


def _model(rows, dtype, *, holes=(), windows=None, movement=(0, 0), source=False, project=False):
    points, counts, indices = [], [], []
    total = 0
    for name, dx, dy, mag, flip in IMAGES:
        sy = -mag if flip else mag
        shift = (_away(movement[0] / mag), _away(movement[1] / sy))
        keep_hull = None
        for i, (owner, ring) in enumerate(rows):
            if owner != name:
                continue
            image = [(mag * (x + shift[0]) + dx, sy * (y + shift[1]) + dy) for x, y in ring]
            hole = bool(holes and holes[i])
            area = sum(x * b - y * a for (x, y), (a, b) in zip(image, image[1:] + image[:1]))
            if (flip if len(image) == 2 else area < 0 if hole else area > 0):
                image.reverse()
            total += 1
            if not hole or keep_hull is None:
                keep_hull = _hits(image, windows)
            if keep_hull:
                indices.append(i)
                counts.append(len(image))
                points.extend(image)
    xy = np.asarray(points, dtype).reshape(-1, 2)
    out = np.array(counts, np.int64), xy[:, 0], xy[:, 1]
    if source:
        return *out, np.array(indices, np.int64)
    return (*out, total) if project and windows is not None else out


def _compare(actual, expected):
    assert type(actual) is tuple and len(actual) == len(expected)
    for value, want in zip(actual, expected):
        if type(want) is int:
            assert type(value) is int and value == want
        else:
            assert type(value) is np.ndarray and value.dtype == want.dtype
            assert value.flags.writeable
            np.testing.assert_array_equal(value, want)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("rows", [[], [("TOP", [])], [("TOP", HULL)],
                                  [("LEAF", HULL), ("LEAF", HOLE), ("TOP", EDGE), ("LEAF", HULL)]])
def test_fill_and_windows(tmp_path, dtype, rows):
    db, tree, ids, layer = _open(tmp_path, dtype)
    columns = _columns(rows, ids, dtype)
    holes = [int(ring == HOLE) for _, ring in rows]
    saved = []
    for windows in (None, [], [(10, 0, 10, 0)], [(5, 5, 0, 0)], [(10, 0, 10, 0), (40, 12, 40, 12)]):
        got = tree.project(*columns, hole=holes, windows=windows, threads=2, budget=2**170)
        want = _model(rows, dtype, holes=holes, windows=windows, project=True)
        _compare(got, want)
        if windows is None:
            saved.append((got, want))
        if windows is None or len(windows) == 1:
            win = None if windows is None else windows[0]
            got = tree.expand(*columns, window=win, with_source=True, threads=2)
            _compare(got, _model(rows, dtype, windows=windows, source=True))
    del layer, tree, db
    for got, want in saved:
        _compare(got, want)
        got[0].fill(0)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_move_edges_and_budget(tmp_path, dtype):
    db, tree, ids, _ = _open(tmp_path, dtype)
    rows = [("LEAF", EDGE), ("TOP", EDGE)]
    columns = _columns(rows, ids, dtype)
    expected = _model(rows, dtype, movement=(1, 3), source=True)
    needed = sum(col.nbytes for col in expected)
    args = dict(move=("1", 3), with_source=True, edge_rows=True)
    _compare(tree.expand(*columns, budget=needed, **args), expected)
    with pytest.raises(MemoryError) as err:
        tree.expand(*columns, budget=needed - 1, **args)
    assert str(err.value) == f"flatten: the flat projection takes {needed} bytes, over the budget of {needed - 1}"
    with pytest.raises(ValueError) as err:
        tree.expand(*columns, window=(0, 0, 0, 0), budget=0, **args)
    assert str(err.value) == "move_each_image: a moved projection takes no window"


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_width_limits_and_first_error(tmp_path, dtype):
    db, tree, ids, _ = _open(tmp_path, dtype)
    limit = 2**31 - 1 if dtype == np.int32 else 2**60
    # At int64 the relative margin is over a million dbu.
    safe = limit - (8 if dtype == np.int32 else 2**22)
    rows = [("TOP", [(safe, 0)])]
    columns = _columns(rows, ids, dtype)
    _compare(tree.project(*columns), _model(rows, dtype, project=True))
    x, y, start, size, owners = columns
    cases = [
        (tree.expand, (x, y, [-1], size, [2**32 - 1]), dict(edge_rows=True, move=()),
         ValueError, "edge expansion needs two endpoints per row"),
        (tree.expand, (x, y, [-1], size, [2**32 - 1]), dict(move=(), budget=0),
         ValueError, "flatten: ring 0's vertices lie outside x / y"),
        (tree.project, (x, y, start, size, [2**32 - 1]), dict(windows=[], budget=0),
         RuntimeError, f"flatten: a ring names variant {2**32 - 1}, past the layout's {len(db.cell_trans_columns()['cell'])}"),
        (tree.project, (x.astype(float), y, start, size, owners), dict(hole=[], windows=[1]),
         ValueError, "project: one hole mark per ring"),
        (tree.expand, columns, dict(move=(), budget=0), IndexError, "tuple index out of range"),
    ]
    for call, args, opts, cls, msg in cases:
        with pytest.raises(cls) as err:
            call(*args, **opts)
        assert type(err.value) is cls and str(err.value) == msg
    extent = float(limit) + 1
    with pytest.raises(OverflowError) as err:
        tree.project(np.array([limit], dtype), y, start, size, owners, budget=0)
    if dtype == np.int32:
        assert str(err.value) == (f"flatten: the flat projection may reach |coordinate| {extent:.6f}, "
                                  f"past the run width's {limit:.6f}")
    else:
        assert str(err.value) == (f"project: the flat projection may reach |coordinate| {extent:.6g}, "
                                  f"past the run width's {float(limit):.6g}")


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_native_columns_and_release(tmp_path, dtype):
    db, tree, ids, layer = _open(tmp_path, dtype)
    x, y, sizes = (db._column_token(1, 0, key) for key in ("x", "y", "sizes"))
    starts = np.cumsum(np.r_[0, layer.sizes], dtype=np.int64)[:-1]
    owners = layer.polygon_array.cell_trans_id
    names = {index: name for name, index in ids.items()}
    rows = [(names[int(owner)], list(zip(layer.x[start:start + int(n)].tolist(),
                                         layer.y[start:start + int(n)].tolist())))
            for start, n, owner in zip(starts, layer.sizes, owners)]
    args = x, y, starts, sizes, owners
    expected = _model(rows, dtype, source=True)
    exported = tree.expand(*args, with_source=True)
    _compare(exported, expected)
    _compare(tree.project(*args, windows=[]), _model(rows, dtype, windows=[], project=True))
    assert db._forget(1, 0, "polygon")
    with pytest.raises(RuntimeError) as err:
        tree.project(*args, hole=[], windows=[1], budget="bad")
    assert str(err.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                              "that is now released. Read it again to get a live layer.")
    _compare(exported, expected)
