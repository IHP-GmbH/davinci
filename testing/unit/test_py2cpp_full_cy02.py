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
"""Probe exports and placed-point spans against the records written to GDS."""

from collections import Counter, defaultdict

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core
from davinci.layout import Layout

pytestmark = pytest.mark.host


def rectangle(x, y):
    return [(x, y), (x + 6, y), (x + 6, y + 9), (x, y + 9)]


def records():
    a = rectangle(-(2**31), 3)
    b = rectangle(2**31 - 7, -12)
    hole = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
            (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]
    return [([], [], []), ([], [7, 7], []),
            ([(3, a), (1, b), (3, a), (2, [(1, 0), (2, 0), (3, 0)])], [], []),
            ([(3, b), (1, hole)], [], [1, 2, 2, 2])]


def layout_file(tmp_path, cells):
    blocks = []
    for i, (shapes, labels, refs) in enumerate(cells):
        block = b"".join(gds.boundary(key, 1, ring) for key, ring in shapes)
        block += b"".join(gds.text(key, 2, 0, 0, "T") for key in labels)
        block += b"".join(gds.sref(f"C{child}", 0, 0) for child in refs)
        blocks.append(gds.structure(f"C{i}", block))
    file = tmp_path / "probe.gds"
    file.write_bytes(gds.library(b"".join(blocks)))
    return file


def reference(cells):
    out = defaultdict(list)
    out["cell_offsets"] = [0]
    out["label_offsets"] = [0]
    for shapes, labels, placements in cells:
        by_key = defaultdict(list)
        for layer, ring in shapes:
            kept = by_key[(layer << 16) | 1]
            area2 = sum(x * v - y * u for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1]))
            if area2:
                kept.append(np.array(ring, np.int64))
        for key, rings in sorted(by_key.items()):
            points = np.concatenate(rings) if rings else np.empty((0, 2), np.int64)
            out["keys"].append(key)
            out["polygons"].append(len(rings))
            out["points"].append(len(points))
            out["estimated_points"].append(0)
            out["box"].append([*points.min(axis=0), *points.max(axis=0)] if rings else [1, 1, 0, 0])
            out["shape_box_area"].append(sum(np.prod(np.ptp(r, axis=0)) for r in rings))
        for key, count in sorted(Counter(labels).items()):
            out["label_keys"].append(key << 16 | 2)
            out["texts"].append(count)
        out["cell_offsets"].append(len(out["keys"]))
        out["label_offsets"].append(len(out["texts"]))
        out["placements"].append(len(placements))
        out["sites"].append(len(placements))
    keys = ("cell_offsets", "keys", "polygons", "points", "estimated_points", "label_offsets",
            "label_keys", "texts", "placements", "sites", "box", "shape_box_area")
    dtypes = {"box": np.int64, "shape_box_area": float, "keys": np.uint32, "label_keys": np.uint32}
    result = {k: np.array(out[k], dtype=dtypes.get(k, np.uint64)) for k in keys}
    result["box"] = result["box"].reshape(-1, 4)
    return result


def weighted(counts, multiplicity):
    keys = sorted(set(counts["keys"]))
    rows = defaultdict(lambda: [0] * 7)
    for c, (lo, hi) in enumerate(zip(counts["cell_offsets"], counts["cell_offsets"][1:])):
        for i in range(lo, hi):
            m = int(multiplicity[c])
            p, v = int(counts["polygons"][i]), int(counts["points"][i])
            parts = [p, v, p * m, v * m, int(counts["estimated_points"][i]) * m, p * (m == 1), 1]
            row = rows[counts["keys"][i]]
            row[:] = [a + b for a, b in zip(row, parts)]
    result = {"keys": np.array(keys, np.uint32)}
    names = ("stored_polygons", "stored_points", "flat_polygons", "flat_points",
             "estimated_flat_points", "single_flat_polygons", "cells")
    for i, name in enumerate(names):
        result[name] = np.array([rows[key][i] % 2**64 for key in keys], dtype=np.uint64)
    result["overflow"] = any(v >= 2**63 for row in rows.values() for v in row)
    return result


def compare(actual, expected):
    assert list(actual) == list(expected)
    for key, value in expected.items():
        if key == "overflow":
            assert actual[key] is value
        else:
            assert actual[key].dtype == value.dtype
            np.testing.assert_array_equal(actual[key], value)


@pytest.mark.parametrize("cells", [[([], [], [])], [([(3, rectangle(0, 0))], [], [])], records()])
def test_counts_and_detached_exports(tmp_path, cells):
    db = _core.Layout(layout_file(tmp_path, cells))
    shapes = [ring for entries, _, _ in cells for _, ring in entries]
    assert db.totals() == (len(shapes), sum(len(r) + 1 for r in shapes))
    counts = reference(cells)
    got = db.probe_counts()
    compare(got, counts)
    got["points"][:] = 0
    compare(db.probe_counts(), counts)
    pins = db._probe_point_columns()
    del db
    for k, pin in pins.items():
        np.testing.assert_array_equal(pin.export(), counts[k])


@pytest.mark.parametrize("dtype,m", [(np.int32, [0, 0, 32, 1]), (np.float64, [1, 1, 3.9, 1]),
                                     (np.uint64, [0, 0, 2**64 - 1, 1]), (">i8", [2, 1, 1, 0])])
def test_weighted_totals(tmp_path, dtype, m):
    cells = records()
    db = _core.Layout(layout_file(tmp_path, cells))
    m = np.array(m, dtype=dtype)
    expected = weighted(reference(cells), m.astype(np.uint64))
    got = db.layer_totals(m)
    compare(got, expected)
    got["cells"][:] = 9
    compare(db.layer_totals(m), expected)


def test_placed_points_and_native_multiplicity(tmp_path):
    cells = records()
    design = Layout(layout_file(tmp_path, cells), top_cell="C3")
    from davinci.placement import layout_tree

    counts = reference(cells)
    pin = _core._probe_multiplicity(layout_tree(design.core))["multiplicity"]
    expected = weighted(counts, [0, 1, 3, 1])
    compare(design.core.layer_totals(pin), expected)
    assert design.placed_points() == sum(map(int, expected["flat_points"]))


@pytest.mark.parametrize("bad,text", [([-1], "multiplicity must be one non-negative count per cell"),
                                      (np.array([[-1]]), "multiplicity must be one non-negative count per cell"),
                                      ([], "0 multiplicities for 4 cells")])
def test_multiplicity_refusal_order(tmp_path, bad, text):
    db = _core.Layout(layout_file(tmp_path, records()))
    with pytest.raises(ValueError) as got:
        db.layer_totals(bad)
    assert str(got.value) == f"layer totals: {text}"


def test_unsigned_and_stale_count_handles(tmp_path):
    from davinci import _kernel

    db = _core.Layout(layout_file(tmp_path, records()))
    m = np.array([0, 0, 2**64 - 1, 1], dtype=np.uint64)
    pin = _kernel.facade_column(m, "uint64", _native=True)
    compare(db.layer_totals(pin), weighted(reference(records()), m))
    db.read_layer(3, 1)
    x = db._column_token(3, 1, "x")
    db._forget(3, 1, "polygon")
    with pytest.raises(RuntimeError) as got:
        db.layer_totals(x)
    assert str(got.value) == ("layer 3/1 has been forgotten -- its arrays viewed engine memory "
                              "that is now released. Read it again to get a live layer.")
