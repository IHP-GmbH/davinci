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
"""Compare placement-tree checks, own-frame resolution and scalar reductions to explicit images."""

from collections import Counter
from math import ceil, cos, floor, gcd, hypot, radians, sin, sqrt

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, placement

pytestmark = pytest.mark.host

BOX = [(0, 0), (0, 4), (4, 4), (4, 0)]
TRI = [(0, 0), (3, 0), (3, 4)]
HOLE = [(1, 1), (3, 1), (3, 3), (1, 3)]
KEYHOLE = BOX + [BOX[0]] + HOLE + [HOLE[0], BOX[0]]
OPS = ("bbox", "is_empty", "area", "perimeter")


def _setup(tmp_path, width, bend=45):
    refs = [("BENT", 0, 0, bend), ("REG", 0, 0, 0), ("BENT", 100, 0, 0), ("AXIS", 1000, 0, 90)]
    names = ("BENT", "REG", "AXIS", "TOP")
    geom = gds.boundary(1, 0, BOX)
    top = geom + b"".join(gds.sref(cell, dx, dy, angle=angle) for cell, dx, dy, angle in refs)
    if width == np.int64:
        top += gds.path(99, 0, [(2_000_000_000, 0), (2_000_000_000, 10)], 2_000_000_000)
    path = tmp_path / "frames.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(c, top if c == "TOP" else geom) for c in names)))
    db = _core.Layout(str(path))
    if width == np.int64:
        db.read_layer(99)
    db.read_layer(1)
    assert db.coord_width == np.dtype(width).name
    variants = db.cell_trans_columns()
    owners = {db.cells.names[c]: i for i, (c, a, m, flip) in enumerate(
        zip(variants["cell"], variants["angle"], variants["mag"], variants["mirror"]))
        if a == 0 and m == 1 and not flip}
    return db, _core.PlacementTree(db), owners, [("TOP", 0, 0, 0), *refs]


def _columns(rows, width, owners):
    xy = np.array([point for _, ring in rows for point in ring], width).reshape(-1, 2)
    sizes = np.array([len(ring) for _, ring in rows], np.int64)
    starts = np.cumsum(np.r_[0, sizes], dtype=np.int64)[:-1]
    return xy[:, 0], xy[:, 1], starts, sizes, np.array([owners[c] for c, _ in rows], np.uint32)


def _error(fn, cls, msg):
    with pytest.raises(cls) as raised:
        fn()
    assert type(raised.value) is cls and str(raised.value) == msg


def _area2(points):
    return sum(x * b - y * a for (x, y), (a, b) in zip(points, points[1:] + points[:1]))


def _round(value):
    return floor(value + .5) if value >= 0 else ceil(value - .5)


def _placed(points, dx, dy, angle):
    # quarter turns use the exact signed permutation, including wide coordinates.
    if angle % 90 == 0:
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][angle // 90 % 4]
        return [(c * x - s * y + dx, s * x + c * y + dy) for x, y in points]
    c, s = cos(radians(angle)), sin(radians(angle))
    return [(_round(c * x - s * y + dx), _round(s * x + c * y + dy)) for x, y in points]


def _images(rows, refs):
    out = []
    for name, dx, dy, angle in refs:
        for index, (owner, ring) in enumerate(rows):
            if name == owner:
                image = _placed(ring, dx, dy, angle)
                out.append((index, image[::-1] if _area2(image) > 0 else image))
    return out


def _box(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _hit(first, second, reach):
    x, y, a, b = _box(first)
    i, j, k, l_ = _box(second)
    return x <= k + reach and i <= a + reach and y <= l_ + reach and j <= b + reach


def _partition(first, second, refs, width, distance, square):
    bent = {cell for cell, _, _, angle in refs if angle % 90}
    selected = [{i for i, (c, _) in enumerate(rows) if c in bent} for rows in (first, second)]
    generated = any(selected)
    images = [_images(rows, refs) for rows in (first, second)]
    reach = (ceil(sqrt(2) * distance) if square else distance) + 2
    while True:
        kept = [ring for side, rows in enumerate(images) for i, ring in rows if i in selected[side] and ring]
        new = [s | {i for i, ring in rows if ring and any(_hit(ring, k, reach) for k in kept)}
               for rows, s in zip(images, selected)]
        if new == selected:
            break
        selected = new
    answer = []
    for side, rows in enumerate((first, second)):
        remaining = [i for i in range(len(rows)) if generated and i not in selected[side]]
        rings = [ring for i, ring in images[side] if i in selected[side]]
        xy = np.array([p for ring in rings for p in ring], width).reshape(-1, 2)
        answer.append(dict(generated=generated, positions=np.array(remaining, np.int64),
                           x=xy[:, 0], y=xy[:, 1], sizes=np.array([len(r) for r in rings], np.int64)))
    return tuple(answer)


def _compare(actual, expected):
    assert type(actual) is tuple and len(actual) == 2
    for got, want in zip(actual, expected):
        assert tuple(got) == tuple(want)
        assert type(got["generated"]) is bool and got["generated"] == want["generated"]
        for name in ("positions", "sizes", "x", "y"):
            assert got[name].dtype == want[name].dtype
            np.testing.assert_array_equal(got[name], want[name])
            got[name].fill(0)


def _shift(ring, x):
    return [(px + x, py) for px, py in ring]


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("square", [True, False])
@pytest.mark.parametrize("case", ["empty", "regular", "one", "both"])
def test_partition_and_patch_columns(tmp_path, width, square, case):
    db, tree, owners, refs = _setup(tmp_path, width)
    first = {"empty": [], "regular": [("REG", TRI)], "one": [("BENT", BOX)],
             "both": [("TOP", _shift(BOX, 17)), ("BENT", BOX), ("AXIS", BOX), ("BENT", BOX)]}[case]
    second = [("REG", _shift(BOX, 8)), ("TOP", _shift(TRI, 13)), ("AXIS", KEYHOLE)] if case == "both" else []
    a, b = _columns(first, width, owners), _columns(second, width, owners) if second else None
    expected = _partition(first, second, refs, width, 2, square)
    for _ in range(2):
        _compare(tree.check_partition(a, b, 2, square), expected)
    assert db.cells.names


def _own(rows, refs, names):
    selected = np.zeros(len(names), bool)
    for owner, ring in rows:
        angles = [a for name, _, _, a in refs if owner == name]
        sloped = any(x != a and y != b for (x, y), (a, b) in zip(ring, ring[1:] + ring[:1]))
        if owner != "TOP" and angles and all(a % 90 == 0 for a in angles) and sloped:
            selected[names.index(owner)] = True
    return selected


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("rows", [
    [], [("REG", TRI)], [("AXIS", TRI), ("REG", KEYHOLE), ("REG", TRI),
                         ("AXIS", TRI), ("TOP", TRI), ("BENT", TRI)],
])
def test_own_frame_cells(tmp_path, width, rows):
    db, tree, owners, refs = _setup(tmp_path, width)
    cols = _columns(rows, width, owners)
    expected = _own(rows, refs, db.cells.names)
    for _ in range(2):
        got = tree.own_frame_cells(*cols)
        assert got.dtype == np.bool_
        np.testing.assert_array_equal(got, expected)
        got.fill(False)


def _perimeter(ring):
    # Opposite traversals cancel even if only one was split by a bridge vertex.
    count = Counter()
    for a, b in zip(ring, ring[1:] + ring[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        steps = gcd(dx, dy)
        if steps:
            dx, dy = dx // steps, dy // steps
            for i in range(steps):
                p = (a[0] + i * dx, a[1] + i * dy)
                q = (p[0] + dx, p[1] + dy)
                count[min(p, q), max(p, q)] += 1 if p < q else -1
    return _round(sum(hypot(b[0] - a[0], b[1] - a[1]) for (a, b), n in count.items() if n))


def _scalar(rows, refs, operation):
    rings = [ring for _, ring in _images(rows, refs)]
    if operation == "is_empty":
        return not rings
    if operation == "bbox":
        points = [p for ring in rings for p in ring]
        return _box(points) if points else None
    if operation == "area":
        return sum(abs(_area2(r)) // 2 for r in rings)
    return sum(_perimeter(r) for r in rings)


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("bend", [0, 45])
@pytest.mark.parametrize("rows", [[], [("REG", [])], [("BENT", TRI)], [("TOP", KEYHOLE),
                                  ("BENT", TRI), ("AXIS", TRI), ("BENT", TRI), ("REG", BOX)]])
def test_native_scalar_results(tmp_path, width, bend, rows):
    db, tree, owners, refs = _setup(tmp_path, width, bend)
    cols = _columns(rows, width, owners)
    for op in OPS:
        want = _scalar(rows, refs, op)
        got = tree.scalar_reduce(*cols, op)
        assert type(got) is type(want) and got == want
    assert db.cells.names


def _fractional_values(ring, mag, copies):
    # With quarter-turn angles and fractional weights, the tree measures stored
    # rows first. The bbox rounds transformed limits outward at the top.
    x0, y0, x1, y1 = _box(ring)
    return {"bbox": (floor(x0 * mag), floor(y0 * mag), ceil(x1 * mag), ceil(y1 * mag)),
            "is_empty": False,
            "area": round((abs(_area2(ring)) // 2) * (copies * mag**2)),
            "perimeter": round(_perimeter(ring) * (copies * mag))}


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("mag,copies,ring", [
    (1.2, 2, [(1, 0), (2, 0), (2, 1), (1, 1)]),
    (1.2, 2, [(-1, 0), (0, 0), (-1, 1)]),
    (0.5, 1, [(0, 0), (2, 0), (0, 2)]),  # half-unit area, perimeter 3.5
    (0.5, 1, [(0, 0), (1, 0), (1, 2)]),  # perimeter 2.5
    (1.2, 2, [(3 * x, 3 * y) for x, y in KEYHOLE[:-1]] + [(1, 1), (0, 0)]),
])
def test_fractional_placement_scalars(tmp_path, width, mag, copies, ring):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, ring))
    top = gds.sref("LEAF", 0, 0, mag=mag) * copies
    if width == np.int64:
        top += gds.path(99, 0, [(2_000_000_000, 0), (2_000_000_000, 10)], 2_000_000_000)
    path = tmp_path / "fractional.gds"
    path.write_bytes(gds.library(leaf + gds.structure("TOP", top)))
    db = _core.Layout(str(path))
    if width == np.int64:
        db.read_layer(99)
    layer = db.read_layer(1)
    assert db.coord_width == np.dtype(width).name
    tree = _core.PlacementTree(db)
    variant = int(layer.polygon_array.cell_trans_id[0])
    columns = _columns([("LEAF", ring)], width, {"LEAF": variant})
    for op, expected in _fractional_values(ring, mag, copies).items():
        actual = tree.scalar_reduce(*columns, op)
        assert type(actual) is type(expected) and actual == expected


@pytest.mark.parametrize("width,origin", [(np.int32, 2**31 - 9), (np.int64, 2**54 + 1)])
def test_exact_scalar_coordinates_and_width_order(tmp_path, width, origin):
    db, tree, owners, refs = _setup(tmp_path, width, 0)
    rows = [("TOP", _shift(BOX, origin))]
    cols = _columns(rows, width, owners)
    for op in OPS:
        assert tree.scalar_reduce(*cols, op) == _scalar(rows, refs, op)
    other = np.int64 if width == np.int32 else np.int32
    bad = np.zeros(1, other), np.zeros(1, other), [2**62], [2**62], [2**32 - 1]
    _error(lambda: tree.scalar_reduce(*bad, "bbox"), RuntimeError,
           "deep scalar: coordinate width no longer matches the tree")
    assert db.cells.names


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_partition_identity_admission_and_native_error_order(tmp_path, width, monkeypatch):
    db, tree, owners, _ = _setup(tmp_path, width)
    cols = _columns([("BENT", TRI)], width, owners)
    turned = int(np.flatnonzero(db.cell_trans_columns()["angle"] == 45)[0])
    invalid = 2**32 - 1
    wrong_variant = (*cols[:4], [invalid])
    nonidentity = (*cols[:4], [turned])
    window = (*cols[:2], [2**62], [2**62], cols[-1])
    # False on the first side short-circuits identity lookup on the second.
    assert tree.check_partition(nonidentity, wrong_variant, -1) is None
    _error(lambda: tree.check_partition(wrong_variant, nonidentity, -1), IndexError,
           "placement tree: invalid row variant")
    _error(lambda: tree.check_partition(window, wrong_variant, -1), IndexError,
           "placement tree: invalid row variant")
    _error(lambda: tree.check_partition(window, None, -1), ValueError,
           "flatten: ring 0's vertices lie outside x / y")
    _error(lambda: tree.check_partition(cols, None, 2**30 + 1), ValueError,
           "check reach exceeds geometry range")
    other = np.int64 if width == np.int32 else np.int32
    mixed = (cols[0].astype(other), *cols[1:])
    _error(lambda: tree.check_partition(wrong_variant, mixed, -1), TypeError,
           "check_partition: operands need one coordinate width")
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 0)
    _error(lambda: tree.check_partition(window, None, -1), MemoryError, "std::bad_alloc")
    assert tree.check_partition(nonidentity, None, -1) is None


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_own_and_scalar_error_priority(tmp_path, width):
    db, tree, owners, _ = _setup(tmp_path, width)
    x, y, _, _, _ = _columns([("REG", BOX)], width, owners)
    turned = int(np.flatnonzero(db.cell_trans_columns()["angle"] == 45)[0])
    nv = len(db.cell_trans_columns()["angle"])
    invalid = 2**32 - 1
    _error(lambda: tree.own_frame_cells(x, y, [5], [1], [invalid]), ValueError,
           "own frame: ring 0's vertices lie outside x / y")
    _error(lambda: tree.own_frame_cells(x, y, [0, 5], [4, 1], [invalid, 0]), RuntimeError,
           f"own frame: a ring names variant {invalid}, past the layout's {nv}")
    _error(lambda: tree.scalar_reduce(x, y, [5], [1], [invalid], "area"), ValueError,
           "deep scalar: ring window outside vertex columns")
    _error(lambda: tree.scalar_reduce(x, y, [0, 5], [4, 1], [invalid, 0], "area"), IndexError,
           "placement tree: invalid row variant")
    _error(lambda: tree.scalar_reduce(x, y, [0, 5], [4, 1], [turned, invalid], "area"), ValueError,
           "deep scalar: rows must have identity owner variants")
    _error(lambda: tree.own_frame_cells(x.astype(float), y, [0], [4], [invalid]), TypeError,
           "own_frame_cells: coordinates must be int32 or int64, not float64")
    _error(lambda: tree.scalar_reduce(x.astype(float), y, [0], [4], [invalid], "bogus"), ValueError,
           "scalar_reduce: unknown operation")
    _error(lambda: tree.scalar_reduce(x.astype(float), y, [0], [4], [invalid], "area"), TypeError,
           "scalar_reduce: coordinates must be int32 or int64")
    _error(lambda: tree.scalar_reduce(x, y[:-1], [], [4], [invalid], "bogus"), ValueError,
           "scalar_reduce: start, size and owner need one entry per ring")


def test_closed_tree_precedes_column_admission(tmp_path):
    path = tmp_path / "closed.gds"
    path.write_bytes(gds.library(gds.structure("TOP", b"")))
    db = _core.Layout(str(path))
    tree = _core.PlacementTree(db)
    del db
    invalid = (None,) * 5
    closed = "placement tree: its layout has been closed"
    _error(lambda: tree.check_partition(invalid, invalid, -1), RuntimeError, closed)
    _error(lambda: tree.own_frame_cells(*invalid), RuntimeError, closed)
    _error(lambda: tree.scalar_reduce(*invalid, "bogus"), RuntimeError, closed)


def test_live_read_columns_feed_each_tree_command(tmp_path):
    shapes = [BOX, TRI, KEYHOLE]
    path = tmp_path / "pins.gds"
    path.write_bytes(gds.library(gds.structure("TOP", b"".join(gds.boundary(6, 1, s) for s in shapes))))
    db = _core.Layout(str(path))
    layer = db.read_layer(6, 1)
    tree = _core.PlacementTree(db)
    cols = (db._column_token(6, 1, "x"), db._column_token(6, 1, "y"),
            np.cumsum(np.r_[0, layer.sizes], dtype=np.int64)[:-1],
            db._column_token(6, 1, "sizes"), layer.polygon_array.cell_trans_id)
    rows = [("TOP", shape) for shape in shapes]
    refs = [("TOP", 0, 0, 0)]
    _compare(tree.check_partition(cols, None, 2), _partition(rows, [], refs, np.int32, 2, False))
    np.testing.assert_array_equal(tree.own_frame_cells(*cols), _own(rows, refs, ["TOP"]))
    for op in OPS:
        assert tree.scalar_reduce(*cols, op) == _scalar(rows, refs, op)
