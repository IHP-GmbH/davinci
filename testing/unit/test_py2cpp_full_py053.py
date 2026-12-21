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
"""Lift selection, variant admission and generated cell ownership."""
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as g
from davinci import _cppresolve, _kernel
from test_py2cpp_full_py052 import box, cpu, layout, mask  # noqa: F401

pytestmark = pytest.mark.host


def _layer(rects, dtype=np.int32):
    rings = [[(a, b), (a, d), (c, d), (c, b)] for a, b, c, d in rects]
    coords = np.asarray(rings, dtype=dtype).reshape(-1, 2)
    sizes = np.full(len(rings), 4, np.uint32)
    return SimpleNamespace(_host_row_vertices=lambda: (
        coords[:, 0], coords[:, 1], sizes, np.arange(len(rings) + 1, dtype=np.int64) * 4))


def _median(layer):
    x, y, sizes, offsets = layer._host_row_vertices()
    areas = []
    for size, start in zip(sizes, offsets):
        xx, yy = x[start:start + size].tolist(), y[start:start + size].tolist()
        area = (max(xx) - min(xx)) * (max(yy) - min(yy)) if size else 0
        areas.append((area + 2**63) % 2**64 - 2**63)
    return sorted(areas)[(len(areas) - 1) // 2] if areas else 0


def _sides(op, a, b, weights, minimum):
    copies = [int(weights[rows["cell"]].sum(dtype=np.int64)) for _, rows in (a, b)]
    if sum(copies) < minimum:
        return None
    if op == "and" and (_median(b[0]), copies[1]) < (_median(a[0]), copies[0]):
        return b[1], a[1]
    return a[1], b[1]


@pytest.mark.parametrize("op", ["not", "and"])
@pytest.mark.parametrize("minimum", [0, 12, 2**70])
@pytest.mark.parametrize("sizes", [(), (2,), (6, 2, 6), (6, 2, 2, 6)])
def test_lift_sides(op, minimum, sizes, monkeypatch):
    weights = np.array([2, 1, 5], np.int16)
    a = _layer([(0, 0, v, v) for v in sizes])
    b = _layer([(2**31 - 5, 0, 2**31 - 1, 1) for _ in sizes], np.int64)
    mine = a, {"cell": np.zeros(len(sizes), np.int32)}
    theirs = b, {"cell": np.arange(len(sizes), dtype=np.int64) % 3}
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", minimum)
    assert _cppresolve._median_area(a) == _median(a)
    got = _cppresolve._lift_sides(op, mine, theirs, {"_flat_multiplicity": weights})
    want = _sides(op, mine, theirs, weights, minimum)
    if want is None:
        assert got is None
    else:
        assert got[0] is want[0] and got[1] is want[1]


@pytest.mark.parametrize("count,minimum", [
    (2**63 - 1, 2**63 - 1), (2**63 - 1, 2**64 - 2), (2**63 - 1, 2**64 - 1), (-2**63, -2**63 - 1),
])
def test_count_threshold_across_word_limits(monkeypatch, count, minimum):
    row = {"cell": np.array([0], np.int64)}
    plan = {"_flat_multiplicity": np.array([count], np.int64)}
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", minimum)
    got = _cppresolve._lift_sides("not", (None, row), (None, row), plan)
    if count + count < minimum:
        assert got is None
    else:
        assert got[0] is row and got[1] is row


def test_unsigned_metadata_wraps_after_gather():
    ident = np.array([2**32 + 1, -1], "i8")
    cells = np.array([1, 0, 1], "i8")
    counts = np.array([0, -1, 2**32], "i8")
    actual = _kernel.frame_cell_metadata(ident, cells, _kernel.facade_column(counts, _native=True))
    for out, expected in zip(actual, (ident[cells], counts)):
        assert out.export().dtype == np.uint32
        np.testing.assert_array_equal(out.export(), expected.astype(np.uint32))


def test_median_wrap_and_first_error(monkeypatch):
    a = _layer([(-2**31, -2**31, 2**31 - 1, 2**31 - 1)])
    assert _cppresolve._median_area(a) == _median(a)
    weights = {"_flat_multiplicity": [1]}
    missing = (object(), {})
    with pytest.raises(IndexError) as exc:
        _cppresolve._lift_sides("and", (a, {"cell": [-1]}), missing, weights)
    assert type(exc.value) is IndexError and str(exc.value) == "cell outside multiplicity"
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 10)
    assert _cppresolve._lift_sides("and", (object(), {"cell": [0]}), (object(), {"cell": [0]}), weights) is None
    with pytest.raises(IndexError) as exc:
        _kernel.frame_cell_metadata([0], [2], object())
    assert type(exc.value) is IndexError and str(exc.value) == "row outside column"


@pytest.mark.parametrize("angles,mags", [([], []), ([0], [1]), ([270, -90, 450], [1, 1, 1]),
                                         ([0, 90.000000001], [1, 1]), ([180], [2])])
def test_exact_turns(angles, mags):
    n = len(angles)
    mirror = np.arange(n, dtype=np.uint8) % 2
    core = SimpleNamespace(cell_count=n, cell_trans_columns=lambda: dict(
        cell=np.arange(n, dtype=np.uint32), angle=angles, mag=mags, mirror=mirror))
    regular = all(m == 1 and a % 90 == 0 for a, m in zip(angles, mags))
    for owned in (False, True):
        answer = _cppresolve._turns(core, owned=owned)
        if not regular:
            assert answer is None
            continue
        quarter, flip = (p.export() for p in answer) if owned else answer
        assert quarter.dtype == flip.dtype == np.uint8
        np.testing.assert_array_equal(quarter, [int(a // 90) % 4 for a in angles])
        np.testing.assert_array_equal(flip, mirror)


@pytest.mark.parametrize("cell,angle,kind,message", [
    (0, np.nan, ValueError, "nonfinite variant"), (2, np.nan, IndexError, "variant cell outside layout"),
])
def test_turn_refusals_in_order(cell, angle, kind, message):
    core = SimpleNamespace(cell_count=1, cell_trans_columns=lambda: dict(
        cell=[cell], angle=[angle], mag=[1], mirror=[0]))
    with pytest.raises(kind) as exc:
        _cppresolve._turns(core)
    assert type(exc.value) is kind and str(exc.value) == message


@pytest.mark.parametrize("op", ["and", "not"])
def test_lifted_generated_owner(tmp_path, monkeypatch, op):
    leaf = box(1, 0, 0, 12, 12) + box(2, 2, 2, 10, 10)
    scene = layout(tmp_path, leaf, g.sref("LEAF", 18, 1, angle=90, reflect=True))
    a, b = (scene.core.read_layer(k, 0) for k in (1, 2))
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    got = _cppresolve.lifted(op, a, b)
    assert got._layout is a._layout and got._deep_rows and got._in_cells and not got._clean
    assert isinstance(got._buffer_x, _kernel._PinnedColumn)
    assert got.x.dtype == got.y.dtype == a.x.dtype
    assert got.sizes.dtype == np.int64
    assert got.polygon_array.cell_trans_id.dtype == got.polygon_array.vertex_count.dtype == np.uint32
    np.testing.assert_array_equal(got.polygon_array.cell_trans_id, np.repeat(a.polygon_array.cell_trans_id[0], got.size))
    np.testing.assert_array_equal(got.polygon_array.vertex_count, got.sizes)
    xx, yy = np.meshgrid(np.arange(16), np.arange(16))
    inner = (2 <= xx) & (xx < 10) & (2 <= yy) & (yy < 10)
    want = inner if op == "and" else (xx < 12) & (yy < 12) & ~inner
    np.testing.assert_array_equal(mask((got.x, got.y, got.sizes)), want)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 3)
    assert _cppresolve.lifted(op, a, b) is _cppresolve.REFUSED
    assert _cppresolve.lifted("xor", object(), object()) is None
