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
"""Compiled cover reductions and cell cuts, with stored-placement command coverage."""

import gc
import itertools

import numpy as np
import pytest

from davinci import _cpphier, _cpphier_cover as cover, _kernel
from test_port_p7_rows import _fail

pytestmark = pytest.mark.host


def _boxes(boxes, cells=None, dtype=np.int64):
    """Small attributed stored-row tables at either coordinate width."""
    x, y, sizes = _kernel.p7_box_rings(np.asarray(boxes, dtype=np.int64).reshape(-1, 4))
    n = len(sizes)
    cells = np.zeros(n, dtype=np.int64) if cells is None else np.asarray(cells, dtype=np.int64)
    return cover._table(x.astype(dtype), y.astype(dtype), sizes, cells, cells+10)


def _rows(table):
    """Comparable rings retaining winding and first vertex exactly."""
    return [tuple(zip(table["x"][s:s+n], table["y"][s:s+n]))
            for s, n in zip(table["starts"], table["sizes"])]


def test_relation_reduction_preserves_bits_and_empty_columns(monkeypatch):
    """All legal image-bit combinations match the conservative union truth table."""
    combinations = np.array(list(itertools.product(range(8), repeat=3)), dtype=np.uint8)
    expected = [0 if not any(row) else 1 if 1 in row else
                2 if all((int(b) | 2) == 2 for b in row) else 4 for row in combinations]
    monkeypatch.setattr(np, "logical_or", _fail)
    monkeypatch.setattr(np, "logical_and", _fail)
    got = _kernel.p7_relation_union(combinations.T)
    assert got.dtype == np.uint8
    assert got.tolist() == expected
    assert _kernel.p7_relation_union([[], []]).tolist() == []
    assert _kernel.p7_byte_column(3, 4).tolist() == [4, 4, 4]
    assert _kernel.p7_bit_rows(got, 4).tolist() == [i for i, b in enumerate(expected) if b == 4]
    with pytest.raises(ValueError, match="needs columns"):
        _kernel.p7_relation_union([])
    with pytest.raises(ValueError, match="counts differ"):
        _kernel.p7_relation_union([[1], []])
    with pytest.raises(ValueError, match="negative count"):
        _kernel.p7_byte_column(-1, 4)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_cell_cut_gather_and_verification_are_native(dtype, monkeypatch):
    """Sorted cells, stable rows, split pieces and absent partners keep the former ordering."""
    table = _boxes([[0, 0, 20, 10], [0, 0, 10, 10], [0, 0, 20, 10], [0, 0, 10, 10]],
                   [2, 0, 1, 3], dtype)
    partner = _boxes([[5, -5, 15, 15], [-5, -5, 15, 15], [5, -5, 15, 15]], [2, 0, 1], dtype)
    monkeypatch.setattr(cover, "_cell_rings", _fail)
    monkeypatch.setattr(cover, "_piece_rows", _fail)
    monkeypatch.setattr(np, "argsort", _fail)
    monkeypatch.setattr(np, "unique", _fail)
    cuts = _kernel.P7CellCuts(0, table, [0, 1, 2, 3], partner, "not")
    assert len(cuts) == 3
    assert cuts.covered().tolist() == [1]
    assert cuts.of_row.tolist() == [2, 2, 0, 0]
    assert cuts.queries["cell"].tolist() == [1, 1, 2, 2]
    assert cuts.queries["x"].dtype == dtype
    pieces, flat = cuts.resolve([2, 0, 4, 2])
    assert flat.tolist() == [0, 3]
    assert pieces["cell"].tolist() == [1, 1]
    assert pieces["owner"].tolist() == [11, 11]
    assert len(_rows(pieces)) == 2
    all_pieces, flat = cuts.resolve([2, 2, 2, 2])
    assert flat.tolist() == [3]
    assert all_pieces["cell"].tolist() == [1, 1, 2, 2]
    assert all_pieces["starts"].tolist() == [0, 4, 8, 12]
    assert cuts.resolve([1, 2, 2, 2])[1].tolist() == [2, 3]
    assert cuts.resolve([0, 0, 0, 0])[1].tolist() == [3]
    with pytest.raises(ValueError, match="bit count differs"):
        cuts.resolve([2])
    del cuts
    gc.collect()
    assert all_pieces["x"].base is not None
    assert len(_rows(all_pieces)) == 4


@pytest.mark.parametrize("op", ["and", "not"])
def test_holes_remain_flat_and_empty_attempts_keep_none(op):
    """A hole-bearing difference is never retained as unrelated stored rings."""
    table = _boxes([[0, 0, 20, 20], [30, 0, 50, 20]])
    partner = _boxes([[5, 5, 15, 15], [35, 5, 45, 15]])
    cuts = _kernel.P7CellCuts(0, table, [1, 0], partner, op)
    assert not cuts
    pieces, flat = cuts.resolve([])
    assert pieces is None and flat.tolist() == [1, 0]
    empty = _kernel.P7CellCuts(0, table, [], partner, op)
    pieces, flat = empty.resolve([])
    assert pieces is None and flat.tolist() == []
    with pytest.raises(IndexError, match="outside table"):
        _kernel.P7CellCuts(0, table, [2], partner, op)
    with pytest.raises(ValueError, match="and or not"):
        _kernel.P7CellCuts(0, table, [], partner, "or")


def test_containment_and_flat_share_decisions(monkeypatch):
    """Closed query bounds, repeated cell counts and equality at the admission limit."""
    own = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    assert _kernel.p7_boxes_contained([[20, 20, 30, 30], [1, 1, 9, 9]], own, [1, 0])
    assert not _kernel.p7_boxes_contained([[-1, 0, 10, 10]], own, [0])
    assert _kernel.p7_boxes_contained(np.empty((0, 4)), own, [])
    with pytest.raises(IndexError):
        _kernel.p7_boxes_contained([[0, 0, 10, 10]], own, [2])
    with pytest.raises(ValueError):
        _kernel.p7_boxes_contained(own, own, [0])
    assert not _kernel.p7_flat_share_exceeded([2, 4], [1, 0, 1], [0], 0.4)
    assert _kernel.p7_flat_share_exceeded([2, 4], [1, 0, 1], [0], 0.39)
    assert not _kernel.p7_flat_share_exceeded([], [], [], 0.5)
    with pytest.raises(IndexError):
        _kernel.p7_flat_share_exceeded([2], [1], [], 0.5)
    bits = np.array([0, 2, 4, 3, 1], dtype=np.uint8)
    monkeypatch.setattr(np, "any", _fail)
    assert _kernel.p7_all_outside(bits, [0, 1])
    assert not _kernel.p7_all_outside(bits, [0, 2])
    assert _kernel.p7_covered_bits(bits, [2, 2, 3]).tolist() == [0, 2, 1, 1, 1]
    assert bits.tolist() == [0, 2, 4, 3, 1]
    with pytest.raises(IndexError):
        _kernel.p7_covered_bits(bits, [5])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_area_and_table_assembly_are_native(dtype, monkeypatch):
    """Whole-column bounds, shoelace and assembly avoid Python reductions."""
    table = _boxes([[-20, -10, -5, 0], [0, 0, 1, 1]], [0, 1], dtype)
    second = _boxes([[20, 0, 30, 20]], [2], dtype)
    monkeypatch.setattr(np, "concatenate", _fail)
    monkeypatch.setattr(np, "arange", _fail)
    monkeypatch.setattr(np, "stack", _fail)
    joined = cover._joined_tables(table, second)
    assert joined["x"].dtype == dtype
    assert joined["cell"].tolist() == [0, 1, 2]
    assert cover._table_boxes(joined).tolist() == [[-20, -10, -5, 0], [0, 0, 1, 1], [20, 0, 30, 20]]
    assert cover._row_area2(joined).tolist() == [-300, -2, -400]
    assert _kernel.p7_has_placed_area(joined, [0, 1, 0])
    assert not _kernel.p7_has_placed_area(joined, [0, 0, 0])
    empty = _boxes([])
    assert cover._row_area2(empty).tolist() == []
    assert not _kernel.p7_has_placed_area(empty, [])


def test_signed_area_wraps_at_int64_without_undefined_arithmetic():
    """Products beyond int64 retain the former array result exactly."""
    table = _boxes([[-2**31, -2**31, 2**31-1, 2**31-1]])
    assert cover._row_area2(table).tolist() == [2**34-2]
    broken = dict(table, starts=np.array([1]))
    with pytest.raises(ValueError, match="noncontiguous"):
        _kernel.p7_signed_areas(broken)
    broken = dict(table, sizes=np.array([3]))
    with pytest.raises(ValueError, match="vertex count differs"):
        _kernel.p7_signed_areas(broken)


def _deep(path, flat):
    """Four levels, all rotations and mirrors, arrays, duplicate and overlapping images."""
    import klayout.db as db

    layout = db.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("LEAF")
    leaf.shapes(layout.layer(1, 0)).insert(db.Box(0, 0, 100, 40))
    leaf.shapes(layout.layer(2, 0)).insert(db.Box(50, -10, 100, 50))
    mid = layout.create_cell("MID")
    for code in range(8):
        mid.insert(db.CellInstArray(leaf.cell_index(), db.Trans(code, code*1000, 0)))
    mid.insert(db.CellInstArray(leaf.cell_index(), db.Trans(0, 0, 0)))
    parent = layout.create_cell("PARENT")
    parent.insert(db.CellInstArray(mid.cell_index(), db.Trans(0, 0, 0),
                                   db.Vector(100, 0), db.Vector(0, 500), 3, 2))
    top = layout.create_cell("TOP")
    top.insert(db.CellInstArray(parent.cell_index(), db.Trans(0, 0, 0)))
    if flat:
        top.flatten(True)
    layout.write(str(path))


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("op", ["and", "not"])
def test_commands_match_old_body_and_reach_cell_kernel(tmp_path, monkeypatch, flat, op):
    """Real flat/deep booleans trace the native cell kernel."""
    import davinci
    from davinci.settings import settings

    path = tmp_path / "cells.gds"
    _deep(path, flat)
    before = settings.device
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    was = _cpphier.set_enabled(True)
    calls = []
    native = _kernel.P7CellCuts

    def traced(*args):
        calls.append(args[4])
        return native(*args)

    try:
        settings.device = "cpu"
        layout = davinci.Layout(str(path))
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        monkeypatch.setattr(_kernel, "P7CellCuts", traced)
        monkeypatch.setattr(cover, "_cell_rings", _fail)
        monkeypatch.setattr(cover, "_piece_rows", _fail)
        got = a & b if op == "and" else a - b
        assert got is not None
        if not flat:
            assert calls == [op]
    finally:
        _cpphier.set_enabled(was)
        settings.device = before


@pytest.mark.parametrize("op", ["and", "not"])
def test_accepted_cell_answers_retain_hierarchy(tmp_path, monkeypatch, op):
    """The established abutting block accepts native cell cuts without its flat merge."""
    from davinci.settings import settings
    from test_cpphier_cover import _block, _open, _ours, _is_cover, _klayout, ACTIV, PSD

    path = str(tmp_path / "accepted.gds")
    _block(path, butted=1000)
    before = settings.device
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    was = _cpphier.set_enabled(True)
    calls = []
    native = _kernel.P7CellCuts

    def traced(*args):
        calls.append(args[4])
        return native(*args)

    try:
        settings.device = "cpu"
        _layout, reads = _open(path)
        monkeypatch.setattr(_kernel, "P7CellCuts", traced)
        monkeypatch.setattr(cover, "_cell_rings", _fail)
        monkeypatch.setattr(cover, "_piece_rows", _fail)
        counter = _cpphier.route_counts()["hier"].get("cover rows in cells", 0)
        got = reads[ACTIV] & reads[PSD] if op == "and" else reads[ACTIV] - reads[PSD]
        assert calls == [op]
        assert _is_cover(got) and got._ctable["sizes"].size > 0
        assert _cpphier.route_counts()["hier"]["cover rows in cells"] > counter
        expected = _klayout(path, lambda k: k[ACTIV] & k[PSD] if op == "and" else k[ACTIV] - k[PSD])
        assert _ours(got) == expected
    finally:
        _cpphier.set_enabled(was)
        settings.device = before
