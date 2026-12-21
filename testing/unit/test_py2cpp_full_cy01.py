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
"""Differential tests for the layout owner, read scope and layer classifier."""

import gzip
import os
from pathlib import Path

import numpy as np
import pytest

import _gdsgen as gds
from _layoutgen import to_oasis
from davinci import _core

pytestmark = pytest.mark.host

COUNTS = ("stored_polygons", "stored_points", "flat_polygons", "flat_points",
          "single_flat_polygons")
DEFAULT = dict(r_min=0., r_hier=0., r_strong=0., f_small_points=0,
               f_small_polygons=0, m_flat_bytes=0, top_share_eps=0.,
               reuse_on_polygons=False, bytes_per_point=8., bytes_per_polygon=24.)
RULES = dict(r_min=2., r_hier=4., r_strong=8., f_small_points=4, f_small_polygons=2,
             m_flat_bytes=200, top_share_eps=.25)
ROWS = [(1, 4, 0, 0, 0), (1, 4, 2, 4, 0), (1, 4, 1, 30, 0), (4, 10, 5, 11, 0),
        (1, 4, 4, 16, 3), (1, 4, 8, 32, 0), (1, 4, 4, 16, 0), (1, 4, 3, 12, 0),
        (0, 0, 2, 12, 0), (1, 4, 2**31 + 1, 2**33 + 4, 0)]
TRIANGLE = [(-5, 0), (3, 11), (9, 0)]
KEYHOLE = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
           (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]
LIMIT = (1 << 31) - 1
WIDE = [(LIMIT - 10, -5), (LIMIT - 5, 10), (LIMIT, -5)]
DESIGN = [("LEAF", [TRIANGLE, TRIANGLE, KEYHOLE], ["one", "one"]),
          ("EMPTY", [], []), ("OTHER", [WIDE], ["two"])]


def _image_reference(path, budget):
    if budget < 0:
        raise ValueError("choose_image_mode: free_bytes must be >= 0")
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    return "map" if compressed or size <= budget else "stream"


def _same_error(reference, candidate):
    with pytest.raises(Exception) as expected:
        reference()
    with pytest.raises(type(expected.value)) as actual:
        candidate()
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("data", [b"", b"\x1f", b"abc", b"\x1f\x8b", gzip.compress(b"hello", mtime=0)])
def test_choose_image_mode(tmp_path, data):
    path = tmp_path / "layout.gz"
    path.write_bytes(data)
    for budget in {0, max(len(data) - 1, 0), len(data), 2**40}:
        assert _core.choose_image_mode(path, budget) == _image_reference(path, budget)
    path.unlink()
    for budget in (-1, 0):
        _same_error(lambda: _image_reference(path, budget),
                    lambda: _core.choose_image_mode(path, budget))


def _classify_row(row, t, usable):
    sp, sv, fp, fv, single = row
    stored, flat = (sp, fp) if t["reuse_on_polygons"] else (sv, fv)
    reuse = float(flat) / float(stored) if stored else 0.
    share = float(single) / float(fp) if fp else 0.
    size = t["bytes_per_point"] * float(fv) + t["bytes_per_polygon"] * float(fp)
    if not usable:
        decision = "flat", "preconditions"
    elif not fp:
        decision = "flat", "empty"
    elif (0 < t["f_small_points"] and fv <= t["f_small_points"]
          or 0 < t["f_small_polygons"] and fp < t["f_small_polygons"]):
        decision = "flat", "small flat"
    elif reuse < t["r_min"]:
        decision = "flat", "low reuse"
    elif t["top_share_eps"] > 0 and share >= 1. - t["top_share_eps"]:
        decision = "flat", "top cell"
    elif reuse >= t["r_strong"]:
        decision = "hier", "strong reuse"
    elif reuse >= t["r_hier"] and size > t["m_flat_bytes"]:
        decision = "hier", "reuse and size"
    else:
        decision = "undetermined", "between"
    return (*decision, reuse, share, size)


def _classify_reference(totals, thresholds, usable):
    unknown = set(thresholds) - set(DEFAULT)
    if unknown:
        raise ValueError(f"classify_layers: unknown thresholds {sorted(unknown)}")
    t = {k: type(v)(thresholds.get(k, v)) for k, v in DEFAULT.items()}
    keys = np.asarray(totals["keys"], dtype=np.uint32)
    columns = [np.asarray(totals[k], dtype=np.uint64) for k in COUNTS]
    n = keys.shape[0]
    if any(col.shape[0] != n for col in columns):
        raise ValueError("classify_layers: totals columns differ in length")
    rows = [tuple(int(x) for x in row) for row in zip(*columns)]
    usable = bool(usable)
    decisions = [_classify_row(row, t, usable) for row in rows]
    return {"keys": keys.copy(),
            "form": [d[0] for d in decisions], "reason": [d[1] for d in decisions],
            **{k: np.asarray([d[i] for d in decisions], dtype=np.float64)
               for i, k in enumerate(("reuse", "top_share", "flat_bytes"), 2)}}


def _totals(n):
    indices = np.arange(n - 1, -1, -1) % len(ROWS)
    table = np.asarray(ROWS, dtype=np.uint64)[indices]
    return {"keys": np.arange(n, dtype=np.uint32)[::-1] % 3,
            **dict(zip(COUNTS, table.T))}


@pytest.mark.parametrize("n", [0, 1, len(ROWS)])
@pytest.mark.parametrize("thresholds,usable", [
    ({}, True), (RULES, True), (RULES, False), ({**RULES, "reuse_on_polygons": True}, True),
])
def test_classify_layers(n, thresholds, usable):
    totals = _totals(n)
    expected = _classify_reference(totals, thresholds, usable)
    actual = _core.classify_layers(totals, thresholds, usable)
    assert list(actual) == list(expected)
    assert actual["form"] == expected["form"] and actual["reason"] == expected["reason"]
    for name in ("keys", "reuse", "top_share", "flat_bytes"):
        assert actual[name].dtype == expected[name].dtype
        np.testing.assert_array_equal(actual[name], expected[name])
    assert not np.shares_memory(actual["keys"], totals["keys"])


def test_higher_rank_classifier_columns():
    totals = _totals(2)
    totals["keys"] = np.array([[3, 2], [5, 2]], dtype=np.uint32)
    totals["flat_points"] = totals["flat_points"].reshape(2, 1)
    try:
        reference = _classify_reference(totals, {}, True)
    except TypeError:
        # NumPy versions differ on converting a length-one array to an int.
        _same_error(lambda: _classify_reference(totals, {}, True),
                    lambda: _core.classify_layers(totals, {}))
    else:
        actual = _core.classify_layers(totals, {})
        for key in reference:
            np.testing.assert_array_equal(actual[key], reference[key])


def test_classifier_truth_conversion_after_rows():
    class Refused:
        def __bool__(self):
            raise LookupError("hierarchy flag")

    for n in (0, 3):
        totals = _totals(n)
        _same_error(lambda: _classify_reference(totals, {}, Refused()),
                    lambda: _core.classify_layers(totals, {}, Refused()))
    totals["stored_points"] = [0, 0]
    _same_error(lambda: _classify_reference(totals, {}, Refused()),
                lambda: _core.classify_layers(totals, {}, Refused()))


@pytest.mark.parametrize("thresholds,mods", [
    ({"z": 1, "a": 1, "r_min": "bad"}, {"keys": None}),
    ({"r_min": "bad"}, {"keys": None}),
    ({}, {"stored_polygons": [1], "flat_points": None}),
    ({}, {"stored_polygons": [1], "flat_points": [[1, 2], [3, 4]]}),
    ({}, {"stored_polygons": [[1, 2], [3, 4]], "flat_points": [[5, 6], [7, 8]]}),
    ({}, {"keys": np.asarray(3)}),
])
def test_classifier_first_error(thresholds, mods):
    totals = {**_totals(2), **mods}
    _same_error(lambda: _classify_reference(totals, thresholds, True),
                lambda: _core.classify_layers(totals, thresholds))


def _design_file(tmp_path):
    body = []
    for name, rings, labels in DESIGN:
        geometry = b"".join(gds.boundary(8, 2, ring) for ring in rings)
        texts = b"".join(gds.text(8, 2, i, -i, label) for i, label in enumerate(labels))
        body.append(gds.structure(name, geometry + texts))
    path = tmp_path / "scope.gds"
    path.write_bytes(gds.library(b"".join(body)))
    return path


@pytest.mark.parametrize("format,suffix", [("gds", ".OAS"), ("oas", ".sf.gz")])
def test_open_uses_magic(tmp_path, format, suffix):
    path = tmp_path / "original.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(3, 0, TRIANGLE))))
    if format == "oas":
        path = to_oasis(str(path), str(tmp_path / "original.oas"))
    data = Path(path).read_bytes()
    renamed = tmp_path / ("renamed" + suffix)
    renamed.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
    db = _core.Layout(renamed)
    assert (db.path, db.dbu, db.cell_count, db.top_cell) == (str(renamed), 1000, 1, "TOP")
    assert db.chosen_top_cells is None and db._tree_cache is None
    assert db.memory is not None and db.store is not None


@pytest.mark.parametrize("name,claim", [("garbage", ""), ("x.GDS2", "GDS"), ("x.OAS.gz", "OASIS")])
def test_unrecognised_layout(tmp_path, name, claim):
    path = tmp_path / name
    path.write_bytes(b"bad")
    message = (f"{path}: not a layout this reader recognises -- its first bytes are neither "
               "a GDS HEADER record nor the OASIS magic")
    with pytest.raises(RuntimeError) as exc:
        _core.Layout(path)
    assert type(exc.value) is RuntimeError
    assert str(exc.value) == message + (f", and the name claims {claim}" if claim else "")
    path.unlink()
    with pytest.raises(RuntimeError) as exc:
        _core.Layout(path)
    assert type(exc.value) is RuntimeError and str(exc.value) == f"cannot open layout: {path}"


def _chosen_reference(values, count):
    if values is None:
        return None
    ids = [int(v) for v in values]
    for cid in ids:
        if not 0 <= cid < count:
            raise ValueError(f"chosen top cell id {cid} is not a cell of this layout ({count} cells)")
    return ids


def test_chosen_top_cells(tmp_path):
    db = _core.Layout(_design_file(tmp_path))
    for ids in ([], ["2", np.int64(1), 2.9, True], None, [2, 0, 2]):
        db._tree_cache = object()
        db.chosen_top_cells = iter(ids) if ids is not None else None
        assert db.chosen_top_cells == _chosen_reference(ids, len(DESIGN))
        assert db._tree_cache is None
    alias = db.chosen_top_cells
    alias[:] = [1, 2, 1]

    class Stopped:
        def __int__(self):
            raise StopIteration("ID conversion")

    for invalid in ([-1, "bad"], [3, 10**100, -1], [-(1 << 80)], [1 << 80], [-1, Stopped()]):
        db._tree_cache = object()
        _same_error(lambda: _chosen_reference(invalid, len(DESIGN)),
                    lambda: setattr(db, "chosen_top_cells", invalid))
        assert db.chosen_top_cells is alias and db.chosen_top_cells == [1, 2, 1]
        assert db._tree_cache is None


def test_cell_exports_and_owner(tmp_path):
    db = _core.Layout(_design_file(tmp_path))
    names = [d[0] for d in DESIGN]
    polygons = [len(rings) for _, rings, _ in DESIGN]
    vertices = [sum(len(ring) + 1 for ring in rings) for _, rings, _ in DESIGN]
    cells = db.cells
    assert cells.names == names and [cells.name(i) for i in range(len(cells))] == names
    for column, expected in [(cells.local_polygons, polygons), (cells.local_vertices, vertices)]:
        assert column.dtype == np.uint64
        np.testing.assert_array_equal(column, expected)
    cells.names[:] = ["changed"]
    cells.local_polygons[:] = 0
    assert db.cells.names == names
    np.testing.assert_array_equal(db.cells.local_polygons, polygons)
    kept = db.read_layer(8, 2).x
    copy = kept.copy()
    assert db._forget(8, 2, "polygon")
    del db, cells
    assert kept.dtype == np.int64 and kept.max() == LIMIT
    np.testing.assert_array_equal(kept, copy)


def test_cells_reports_first_undecodable_name(tmp_path):
    path = tmp_path / "names.gds"
    raw = gds.library(gds.structure("OK", b"") + gds.structure("BAD_1", b"")
                      + gds.structure("BAD_2", b""))
    first = b"A\xff___"
    path.write_bytes(raw.replace(b"BAD_1", first).replace(b"BAD_2", b"Q_\xfe__"))
    db = _core.Layout(path)
    _same_error(lambda: first.decode("utf-8"), lambda: db.cells)


def test_read_scope_copies_input(tmp_path):
    db = _core.Layout(_design_file(tmp_path))
    flags = np.array([False, True, False])
    db.set_read_scope(flags)
    flags[:] = True
    db.read_layer(8, 2)
    assert db.cells.with_geometry(8, 2) == 0


def _scope_reference(reach, n):
    if reach is None:
        return [True] * n
    flags = np.ascontiguousarray(reach, dtype=bool)
    if flags.ndim != 1 or len(flags) != n:
        raise ValueError(f"read scope: {flags.size} flags for {n} cells")
    return flags.tolist()


@pytest.mark.parametrize("reach", [None, [0, 0, 0], [1, 0, 0],
                                   np.array([1, 8, 0, 9, 0, 9])[::-2]])
def test_scoped_content_counts(tmp_path, reach):
    db = _core.Layout(_design_file(tmp_path))
    cells = db.cells
    flags = _scope_reference(reach, len(DESIGN))
    db.set_read_scope(reach)
    for invalid in ([], [[1, 0, 1]], [1, 1, 1, 1]):
        _same_error(lambda: _scope_reference(invalid, len(DESIGN)), lambda: db.set_read_scope(invalid))
    assert cells.with_geometry(8, 2) == cells.with_labels(8, 2) == 0
    db.read_layer(8, 2)
    expected = sum(on and bool(rings) for on, (_, rings, _) in zip(flags, DESIGN))
    assert cells.with_geometry(8, 2) == cells.with_geometry(8 + 65536, 2 - 65536) == expected
    assert cells.with_geometry(7, 2) == cells.with_labels(8, 2) == 0
    db.set_read_scope(None)
    assert cells.with_geometry(8, 2) == expected
    db.set_read_scope([False] * len(flags))
    db.read_labels(8, 2)
    assert cells.with_labels(8, 2) == sum(bool(labels) for _, _, labels in DESIGN)
    assert db._forget(8, 2, "text") and cells.with_labels(8, 2) == 0
    assert db._forget(8, 2, "polygon") and cells.with_geometry(8, 2) == 0
    db.set_read_scope(None)
    db.read_layer(8, 2)
    assert cells.with_geometry(8, 2) == sum(bool(rings) for _, rings, _ in DESIGN)
