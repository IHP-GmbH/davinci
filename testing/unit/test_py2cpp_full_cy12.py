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
"""Compare hierarchy frame columns, measurement windows and admissions on the CPU."""

from collections import Counter
from fractions import Fraction
from functools import reduce
from math import gcd, hypot
from operator import or_

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core
from davinci.settings import settings


pytestmark = pytest.mark.host

RECT = [(0, 0), (0, 4), (8, 4), (8, 0)]
HOLE = [(2, 1), (6, 1), (6, 3), (2, 3)]
KEYHOLE = RECT + [RECT[0]] + HOLE + [HOLE[0], RECT[0]]
IMAGES = {"TOP": [(1, 0)], "LEAF": [(1, 0), (2, 100)]}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _layout(tmp_path, wide=False):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, RECT))
    turn = gds.structure("TURN", gds.boundary(1, 0, RECT))
    dead = gds.structure("DEAD", gds.boundary(1, 0, RECT))
    edges = (gds.sref("LEAF", 0, 0) + gds.sref("LEAF", 100, 0, mag=2)
             + gds.sref("TURN", 300, 0, angle=90) + gds.boundary(1, 0, RECT))
    if wide:
        edges += gds.path(99, 0, [(2_000_000_000, 0), (2_000_000_000, 10)], 2_000_000_000)
    path = tmp_path / "frame-columns.gds"
    path.write_bytes(gds.library(leaf + turn + dead + gds.structure("TOP", edges)))
    db = _core.Layout(str(path))
    db.read_layer(1)
    if wide:
        db.read_layer(99)
    assert db.coord_width == ("int64" if wide else "int32")
    names = db.cells.names
    tree = _core.PlacementTree(db, names.index("TOP"))
    table = db.cell_trans_columns()
    ids = {names[c]: i for i, c in enumerate(table["cell"]) if table["mag"][i] == 1
           and table["angle"][i] == 0 and not table["mirror"][i]}
    return db, tree, table, ids


def _col(actual, expected):
    assert type(actual) is np.ndarray and actual.dtype == expected.dtype
    assert actual.shape == expected.shape and actual.flags.writeable
    np.testing.assert_array_equal(actual, expected)


def _error(call, kind, message):
    with pytest.raises(kind) as exc:
        call()
    assert type(exc.value) is kind and str(exc.value) == message


def _bits(mag, angle, mirror):
    if mag != 1 or angle % 90:
        return 4
    return 2 if angle % 360 or mirror else 1


def test_repetition_and_variant_frames(tmp_path):
    db, tree, table, ids = _layout(tmp_path)
    visits = {"TOP": [(0, 1)], "LEAF": [(1, 1), (1, 4)], "TURN": [(1, 2)], "DEAD": []}
    ordered = [visits[name] for name in db.cells.names]
    counts = np.array([len(cells) for cells in ordered], np.int64)
    levels = np.array([max((v[0] for v in cells), default=0) for cells in ordered], np.int64)
    bits = np.array([reduce(or_, (v[1] for v in cells), 0)
                     for cells in ordered], np.uint8)
    got = tree.multiplicity_columns()
    assert list(got) == ["multiplicity", "overflow", "level", "depth"]
    assert got["depth"] == int(max(levels)) and got["overflow"] is False
    _col(got["multiplicity"], counts)
    _col(got["level"], levels)
    _col(tree.cell_frames(), bits)
    all_ids = np.arange(len(table["cell"]), dtype=np.uint32)
    for rows in ([], [ids["LEAF"]], all_ids, all_ids[::-2], np.repeat(all_ids, 2)):
        result = 0
        for i in rows:
            if bits[table["cell"][i]]:
                result |= int(bits[table["cell"][i]]) | _bits(table["mag"][i], table["angle"][i], table["mirror"][i])
        assert tree.frames_of_variants(rows) == result
    got["level"][:] = 99
    got["multiplicity"][:] = -1
    tree.cell_frames()[:] = 77
    _col(tree.multiplicity_columns()["level"], levels)
    _col(tree.multiplicity_columns()["multiplicity"], counts)
    _col(tree.cell_frames(), bits)
    _error(lambda: tree.frames_of_variants([0, (1 << 32) - 1]), IndexError,
           "placement tree: variant 4294967295 is not in the registry")


def _signed_area2(row):
    return sum(a * d - c * b for (a, b), (c, d) in zip(row, row[1:] + row[:1]))


def _perimeter(row):
    edges = Counter()
    for (a, b), (c, d) in zip(row, row[1:] + row[:1]):
        n = gcd(abs(c - a), abs(d - b))
        if n:
            dx, dy = (c - a) // n, (d - b) // n
            for k in range(n):
                p, q = (a + k * dx, b + k * dy), (a + (k + 1) * dx, b + (k + 1) * dy)
                edges[min(p, q), max(p, q)] += 1 if p < q else -1
    return round(sum(hypot(q[0] - p[0], q[1] - p[1]) for (p, q), count in edges.items() if count))


def _measure(row, name):
    x, y = zip(*row) if row else ([0], [0])
    w, h = max(x) - min(x), max(y) - min(y)
    a = abs(_signed_area2(row))
    if name == "perimeter":
        return _perimeter(row)
    return {"area": a // 2, "bbox_width": w, "bbox_height": h, "bbox_min": min(w, h),
            "bbox_max": max(w, h), "relative_height": Fraction(h, w) if w else 0,
            "aspect": Fraction(max(w, h), min(w, h)) if min(w, h) else 0,
            "area_ratio": Fraction(2 * w * h, a) if a else 0}[name]


def _filter_reference(rows, dtype, ids, measure, window):
    lo, hi, inclusive, negate = window
    positions, emitted, torn = [], [], []
    for r, (owner, points) in enumerate(rows):
        images = []
        for scale, offset in IMAGES[owner]:
            image = [(x * scale + offset, y * scale) for x, y in points]
            value = _measure(image, measure)
            matches = (lo is None or lo <= value) and (hi is None or (value <= hi if inclusive else value < hi))
            images.append((matches != negate, image))
        if all(keep for keep, _ in images):
            positions.append(r)
            emitted.append((ids[owner], points))
        elif any(keep for keep, _ in images):
            torn.append(images)
    generated = bool(torn)
    if generated:
        for k in range(len(IMAGES["LEAF"])):
            for images in torn:
                keep, points = images[k]
                if keep:
                    emitted.append((ids["TOP"], points[::-1] if _signed_area2(points) > 0 else points))
    else:
        emitted = []
    return {"pruned": True, "generated": generated, "positions": np.array(positions, np.int64),
            "x": np.array([x for _, ps in emitted for x, _ in ps], dtype),
            "y": np.array([y for _, ps in emitted for _, y in ps], dtype),
            "sizes": np.array([len(ps) for _, ps in emitted], np.int64),
            "owners": np.array([owner for owner, _ in emitted], np.uint32)}


def _columns(rows, dtype, ids):
    points = [(99, 99)] if rows else []
    starts, sizes, owners = [], [], []
    for owner, ring in rows:
        starts.append(len(points))
        sizes.append(len(ring))
        owners.append(ids[owner])
        points.extend(ring)
    return (np.array([p[0] for p in points], dtype), np.array([p[1] for p in points], np.int64),
            np.array(starts, np.int64), np.array(sizes, np.int32), np.array(owners, np.uint32))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_class_verdicts_and_export_order(tmp_path, dtype):
    db, tree, _, ids = _layout(tmp_path, dtype == np.int64)
    cases = [(name, (lo, hi, inclusive, negate))
             for name, lo, hi in (
                 ("area", 24, 96), ("perimeter", 35, 72), ("bbox_width", 8, 16), ("bbox_height", 4, 8),
                 ("bbox_min", 4, 8), ("bbox_max", 8, 16), ("area_ratio", Fraction(4, 3), Fraction(4, 3)),
                 ("aspect", 2, 3), ("relative_height", Fraction(1, 2), Fraction(1, 2)))
             for inclusive, negate in ((True, False), (False, True))]
    cases += [("area", (None, None, False, False)), ("area", (32, 96, True, False))]
    for rows in ([], [("TOP", RECT)], [("LEAF", KEYHOLE), ("TOP", RECT), ("LEAF", KEYHOLE)]):
        columns = _columns(rows, dtype, ids)
        for name, win in cases:
            expected = _filter_reference(rows, dtype, ids, name, win)
            got = tree.frame_filter(*columns, name, win, ids["TOP"])
            assert list(got) == list(expected)
            assert got["pruned"] is expected["pruned"] and got["generated"] is expected["generated"]
            for key in ("positions", "x", "y", "sizes", "owners"):
                _col(got[key], expected[key])
    del db
    _col(got["positions"], expected["positions"])


def test_filter_admission_order(tmp_path):
    db, tree, table, ids = _layout(tmp_path)
    x, y, a, n, o = _columns([("LEAF", RECT)], np.int32, ids)
    win, top = (None, None, True, False), ids["TOP"]
    bad = len(table["cell"])
    nonidentity = int(np.flatnonzero(table["mag"] > 1)[0])
    call = tree.frame_filter
    _error(lambda: call(x, y[:-1], [], n, o, "missing", (), top), ValueError,
           "frame_filter: start, size and owner need one entry per ring")
    _error(lambda: call(x, y[:-1], a, n, o, "missing", (), top), ValueError,
           f"frame_filter: x and y hold {len(x)} and {len(y) - 1} vertices")
    _error(lambda: call(x.astype(float), y, a, n, o, "missing", (), top), KeyError, "'missing'")
    _error(lambda: call(x.astype(float), y, a, n, o, "area", win, top), TypeError,
           "frame_filter: coordinates must be int32 or int64")
    _error(lambda: call(x, y, [2**62], n, [bad], "area", win, top), IndexError,
           "placement tree: invalid row variant")
    assert call(x, y, [2**62], n, [nonidentity], "area", win, top) is None
    _error(lambda: call(x, y, [2**62], n, o, "area", win, top), ValueError,
           "flatten: ring 0's vertices lie outside x / y")
    for invalid_top in (ids["LEAF"], bad):
        _error(lambda: call(x, y, a, n, o, "area", win, invalid_top), ValueError,
               "frame filter: top variant belongs to another cell")
    _error(lambda: call(x, y, [2**62], n, o, "area", win, bad), ValueError,
           "flatten: ring 0's vertices lie outside x / y")
    assert db.coord_width == "int32"


def test_partition_admits_both_operands_before_width(tmp_path):
    db, tree, _, ids = _layout(tmp_path)
    x, y, start, size, owner = _columns([("TOP", RECT)], np.int32, ids)
    a = x, y, start, size, owner
    wide = x.astype(np.int64), y.astype(np.int64), start, size, owner
    _error(lambda: tree.check_partition(a, (wide[0], [], [], size, owner), 0), ValueError,
           "check_partition: start, size and owner need one entry per ring")
    _error(lambda: tree.check_partition(a, wide, -1), TypeError,
           "check_partition: operands need one coordinate width")
    _error(lambda: tree.check_partition((x.astype(float), *a[1:]), None, -1), TypeError,
           "check_partition: coordinates must be int32 or int64")
    _error(lambda: tree.check_partition((x[:, None], *a[1:]), None, -1), ValueError,
           "Buffer has wrong number of dimensions (expected 1, got 2)")
    for other in (None, iter(a)):
        for patch in tree.check_partition(iter(a), other, 0):
            assert list(patch) == ["generated", "positions", "x", "y", "sizes"]
            assert patch["generated"] is False
            for key in ("positions", "x", "y", "sizes"):
                _col(patch[key], np.empty(0, np.int32 if key in ("x", "y") else np.int64))
    assert db.coord_width == "int32"


def test_wraps_repeated_lattice_counts(tmp_path):
    structures = [gds.structure("C0", gds.boundary(1, 0, RECT))]
    for depth in range(1, 7):
        structures.append(gds.structure(f"C{depth}", gds.aref(f"C{depth - 1}", 0, 0, 256, 256, 1, 1)))
    path = tmp_path / "large-count.gds"
    path.write_bytes(gds.library(b"".join(structures)))
    db = _core.Layout(path)
    tree = _core.PlacementTree(db, db.cells.names.index("C6"))
    facts = tree.multiplicity_columns()
    exact = [256 ** (2 * (6 - int(name[1:]))) for name in db.cells.names]
    wrapped = [(n + 2**63) % 2**64 - 2**63 for n in exact]
    _col(facts["multiplicity"], np.array(wrapped, np.int64))
    assert facts["overflow"] is any(n >= 2**63 for n in exact)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_extreme_translations_and_unaligned_input(tmp_path, dtype):
    db, tree, _, ids = _layout(tmp_path, dtype == np.int64)
    origin = 2**31 - 30 if dtype == np.int32 else 2**31 + 30
    pts = [(origin + x, -origin + y) for x, y in RECT]
    rows = [("TOP", pts)]
    x, y, st, sz, owner = _columns(rows, dtype, ids)
    raw = np.ndarray(x.shape, x.dtype, buffer=bytearray(x.nbytes + 1), offset=1)
    raw[:] = x
    assert not raw.flags.aligned
    got = tree.frame_filter(raw, y, st, sz, owner, "area", (32, 32, True, False), ids["TOP"])
    want = _filter_reference(rows, dtype, ids, "area", (32, 32, True, False))
    for key in ("positions", "x", "y", "sizes", "owners"):
        _col(got[key], want[key])
    assert db.coord_width == np.dtype(dtype).name


def test_pinned_columns_and_stale_precedence(tmp_path):
    db, tree, _, ids = _layout(tmp_path)
    x, y, n = (db._column_token(1, 0, name) for name in ("x", "y", "sizes"))
    sizes = np.asarray(n.export(), dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    owners = np.full(len(sizes), ids["TOP"], np.uint32)
    win = (None, None, False, False)
    actual = tree.frame_filter(x, y, starts, n, owners, "area", win, ids["TOP"])
    _col(actual["positions"], np.arange(len(sizes), dtype=np.int64))
    assert db._forget(1, 0, "polygon")
    stale = ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
             "that is now released. Read it again to get a live layer.")
    _error(lambda: tree.frame_filter(x, [], [], [], [], "bad", (), 0), RuntimeError, stale)
    _error(lambda: tree.frames_of_variants(n), RuntimeError, stale)
    _col(actual["positions"], np.arange(len(sizes), dtype=np.int64))


def test_subclass_column_exports_keep_dispatch(tmp_path):
    db, _, _, _ = _layout(tmp_path)
    seen = []
    counts, levels = object(), object()

    class CustomTree(_core.PlacementTree):
        def multiplicity(self):
            seen.append("counts")
            return counts

        def levels(self):
            seen.append("levels")
            return levels

    tree = CustomTree(db, db.cells.names.index("TOP"))
    got = tree.multiplicity_columns()
    assert seen == ["counts", "levels"]
    assert got["multiplicity"] is counts and got["level"] is levels
