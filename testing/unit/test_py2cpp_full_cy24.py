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
"""Hierarchy resolve and bending-merge admission on the CPU."""

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

SINGLE = "s_parent s_ref_cell s_ref_ct s_dx s_dy".split()
ARRAY = "a_parent a_ref_cell a_ref_ct a_x a_y a_cols a_rows a_csx a_csy a_rsx a_rsy".split()
STATS = "cells items passed formed lifted pairs_tested contacts shape_pairs roots candidates edge_pairs edge_visits".split()


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device
    settings.device = "cpu"
    try:
        yield
    finally:
        settings.device = before


def _ptr(raw, dtype, writable=True):
    """Model the one-dimensional Cython buffer acquisition after NumPy coercion."""
    a = np.ascontiguousarray(raw, dtype=dtype)
    if writable and not a.flags.writeable:
        raise ValueError("buffer source array is read-only")
    if a.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {a.ndim})")
    return a


def _plan():
    plan = dict(n_cells=2, top=0, level=[0, 1], e_parent=[0, 0], e_child=[1, 1],
                vq=np.array([0, 257], ">u2"), vm=np.array([0, 257], ">u2"))
    plan.update(zip(SINGLE, ([0], [1], [1], [11], [-13])))
    plan.update(zip(ARRAY, ([0], [1], [0], [30], [-20], [2], [2], [7], [1], [-2], [9])))
    return plan


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _rows(rings=(), cells=()):
    points = np.asarray([p for ring in rings for p in ring], np.int64).reshape(-1, 2)
    sizes = np.array([len(ring) for ring in rings], ">i4")
    return dict(x=points[:, 0], y=points[:, 1].astype(">i8"), sizes=sizes,
                starts=np.r_[0, np.cumsum(sizes, dtype=np.int64)][:-1], cell=cells)


def _admit_plan(plan):
    cols = {"n_cells": int(plan["n_cells"]), "top": int(plan["top"])}
    for name in ("level", "e_parent", "e_child"):
        cols[name] = _ptr(plan[name], np.int64)
    len(plan["e_parent"])
    for name in ("vq", "vm"):
        cols[name] = _ptr(plan[name], np.uint8)
    for table in (SINGLE, ARRAY):
        len(plan[table[0]])
        for name in table:
            cols[name] = _ptr(plan[name], np.int64)
    return cols


def _places(p):
    for parent, child, ct, x, y in zip(*(p[k] for k in SINGLE)):
        yield parent, child, ct, x, y
    for parent, child, ct, x, y, cols, rows, cx, cy, rx, ry in zip(*(p[k] for k in ARRAY)):
        for j in range(rows):
            for i in range(cols):
                yield parent, child, ct, x + i * cx + j * rx, y + i * cy + j * ry


def _moved(ring, p, ct, dx, dy):
    q, mirror = int(p["vq"][ct]) % 4, bool(p["vm"][ct])
    ans = []
    for x, y in ring:
        x, y = int(x), -int(y) if mirror else int(y)
        x, y = ((x, y), (-y, x), (-x, -y), (y, -x))[q]
        ans.append((x + int(dx), y + int(dy)))
    return ans[::-1] if mirror else ans


def _streams(rings):
    return tuple(np.asarray(a, np.int64) for a in
                 ([x for ring in rings for x, y in ring],
                  [y for ring in rings for x, y in ring], [len(r) for r in rings]))


def _resolve_ref(plan, rows, first, second, lattice, threads=1):
    """Resolve groups independently on a two-level tree with root zero."""
    p = _admit_plan(plan)
    n = len(rows["sizes"])
    r = {name: _ptr(rows[name], np.int64) for name in ("x", "y", "sizes", "starts", "cell")}
    lat = np.ascontiguousarray(lattice, dtype=np.int64).reshape(-1)
    if len(first) != len(second):
        raise ValueError("resolve_rows: first and second differ in length")
    left, right, lat = (_ptr(col, np.int64) for col in (first, second, lat))
    ids = np.arange(n)
    if n:
        for a, b in zip(left, right):
            if not (0 <= a < n and 0 <= b < n):
                raise ValueError("resolve: a pair names a row the layer does not have")
            ids[ids == max(ids[a], ids[b])] = min(ids[a], ids[b])
    frames = {g: min(r["cell"][ids == g]) for g in sorted(set(ids))}
    if n:
        for a, b, cell in lat[:3 * (len(lat) // 3)].reshape(-1, 3):
            for side in (a, b):
                if not 0 <= side < n:
                    raise ValueError("resolve: a lattice row names a row the layer does not have")
                frames[ids[side]] = min(frames[ids[side]], cell)
    here, lifted = [], []
    for group, frame in frames.items():
        for i in np.flatnonzero(ids == group):
            start, size = r["starts"][i], r["sizes"][i]
            ring = list(zip(r["x"][start:start + size], r["y"][start:start + size]))
            if r["cell"][i] == frame:
                here.append((ring, frame, i))
                continue
            placements = [s for s in _places(p) if s[1] == r["cell"][i]]
            if not placements:
                raise RuntimeError("resolve: a group's frame is not reachable from a member's cell")
            lifted.extend((_moved(ring, p, ct, dx, dy), frame, i) for _, _, ct, dx, dy in placements)
    result = here + lifted
    return (*_streams([r for r, _, _ in result]), np.array([f for _, f, _ in result], np.int64),
            np.array([i for _, _, i in result], np.int64))


def _same(got, want):
    if isinstance(want, tuple):
        assert type(got) is tuple and len(got) == len(want)
        for actual, expected in zip(got, want):
            _same(actual, expected)
    elif isinstance(want, dict):
        assert type(got) is dict and got == want
    else:
        assert isinstance(got, np.ndarray) and got.dtype == want.dtype
        assert got.flags.c_contiguous and got.flags.writeable
        np.testing.assert_array_equal(got, want)


def _compare(run, reference, *args):
    try:
        want = reference(*args)
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError) as err:
        with pytest.raises(type(err)) as caught:
            run(*args)
        assert type(caught.value) is type(err) and str(caught.value) == str(err)
    else:
        _same(run(*args), want)


@pytest.mark.parametrize("first,second,lattice", [
    ([], [], [91, 93]), ([0, 2, 0], [2, 0, 2], [[1, 1, 0]]),
    ([2, 0, 0], [0, 1, 2], [0, 1, 0, 99, 98]), ([], [], [0, 0, 0]),
])
def test_resolve_transforms_order_and_width(first, second, lattice):
    hole = [(0, 0), (0, 2), (2, 2), (6, 2), (6, 5), (2, 5), (2, 2),
            (0, 2), (0, 8), (8, 8), (8, 0)]
    box = _box(-(2**31), -3, 2**31 - 1, 9)
    rows = _rows([hole, box, hole], [1, 0, 1])
    rows["x"] = rows["x"].astype(np.int32)
    _compare(_kernel.resolve_rows, _resolve_ref, _plan(), rows, first, second, lattice, 1)


@pytest.mark.parametrize("one", [False, True])
def test_resolve_empty_and_scalar_columns(one):
    p = _plan()
    rows = _rows([[(33, -5)]], [1]) if one else _rows()
    if one:
        rows["x"] = 33
        p["s_dx"] = 11.75
    _compare(_kernel.resolve_rows, _resolve_ref, p, rows, [0], [0], [[0, 0, 0]], 1)


@pytest.mark.parametrize("case", [
    "plan_order", "vq_rank", "readonly_wide", "readonly_flag", "readonly_converted",
    "plan_before_rows", "sizes_before_x", "lattice_before_lengths", "pair_length_before_rank",
    "pair_before_lattice", "lattice_row", "unreachable",
])
def test_resolve_admission_and_first_error(case):
    p, rows, first, second, lat = _plan(), _rows([[(6, 8)]], [1]), [0], [0], [0, 0, 0]
    if case == "plan_order":
        del p["top"], p["level"]
    elif case == "vq_rank":
        p.update(vq=[[1]], vm=["bad"])
    elif case.startswith("readonly_"):
        name, dtype = {"readonly_wide": ("s_parent", "i8"), "readonly_flag": ("vq", "u1"),
                       "readonly_converted": ("vq", "i2")}[case]
        p[name] = np.asarray(p[name], dtype=dtype)
        p[name].flags.writeable = False
    elif case == "plan_before_rows":
        del p["a_rsy"], rows["sizes"]
    elif case == "sizes_before_x":
        rows.update(sizes=1, x=["bad"])
    elif case == "lattice_before_lengths":
        first, lat = [], ["bad"]
    elif case == "pair_length_before_rank":
        first, second = [[0]], []
    elif case == "pair_before_lattice":
        first, lat = [2], [[9, 9, 0]]
    elif case == "lattice_row":
        lat = np.array([0, -1, 0], dtype=np.int32)
    elif case == "unreachable":
        p.update({k: [] for k in SINGLE + ARRAY})
    _compare(_kernel.resolve_rows, _resolve_ref, p, rows, first, second, lat, 1)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_resolve_observes_borrowed_columns_and_freezes_casts(dtype):
    """Later argument conversion can change a previously admitted source."""
    def inputs():
        rows = _rows([[(5, -3)]], [1])
        p = _plan()
        rows["x"] = np.array([5], dtype=dtype)
        p["vq"] = np.array([0, 1], dtype=np.uint8 if dtype == np.int64 else np.int32)

        class Cell:
            def __array__(self, dtype=None, copy=None):
                rows["x"][0] = 21
                p["vq"][1] = 3
                return np.asarray([1], dtype=dtype)

        rows["cell"] = Cell()
        return p, rows, [], [], [0, 0, 0], 1

    _same(_kernel.resolve_rows(*inputs()), _resolve_ref(*inputs()))


def _bent_ref(key, x, y, sizes, cell, parent, child, angle, mag, mirror, dx, dy, ncells, instance=None):
    """Reference admission and merge for identical own rectangles and one contained or distant image."""
    x, y, sizes, cell, parent, child = (_ptr(v, np.int64, False) for v in (x, y, sizes, cell, parent, child))
    angle, mag = (_ptr(v, np.float64, False) for v in (angle, mag))
    mirror = _ptr(np.asarray(mirror) != 0, np.uint8, False)
    dx, dy = (_ptr(v, np.int64, False) for v in (dx, dy))
    if len(x) != len(y) or len(sizes) != len(cell):
        raise ValueError("bent merge: the row columns differ in length")
    if any(len(v) != len(parent) for v in (child, angle, mag, mirror, dx, dy)):
        raise ValueError("bent merge: the placement columns differ in length")
    if sizes.sum() != len(x):
        raise ValueError("bent merge: the ring sizes do not tile the vertices")
    if instance is not None and len(_ptr(instance, np.int64, False)) != len(parent):
        raise ValueError("bent merge: the instance column differs in length")
    if any(c < 0 or c >= ncells for c in cell):
        raise ValueError("bent merge: a row names a cell out of range")
    if any(c < 0 or c >= ncells for v in (parent, child) for c in v):
        raise ValueError("bent merge: a placement names a cell out of range")
    if any(a == b for a, b in zip(parent, child)):
        raise ValueError("bent merge: the placements form a cycle")
    starts = np.r_[0, np.cumsum(sizes)]
    roots = {}
    stats = dict.fromkeys(STATS, 0)
    for i, c in enumerate(cell):
        ring = list(zip(x[starts[i]:starts[i + 1]], y[starts[i]:starts[i + 1]]))
        assert len(ring) == 4
        assert c not in roots or roots[c] == ring
        roots[c] = ring
        stats["edge_visits"] += len(ring)**2
    active = set(roots)
    stats["formed"] = stats["items"] = len(roots)
    for a, b, theta, scale, m, tx, ty in zip(parent, child, angle, mag, mirror, dx, dy):
        if b not in roots:
            continue
        active.add(a)
        placed = np.array(roots[b], float) * [scale, -scale if m else scale]
        rad = np.deg2rad(theta)
        cs, sn = np.cos(rad), np.sin(rad)
        placed = placed @ [[cs, sn], [-sn, cs]]
        placed = np.sign(placed) * np.floor(np.abs(placed) + 0.5) + [tx, ty]
        holder = np.array(roots[a])
        if np.all(placed.min(axis=0) > holder.min(axis=0)) and np.all(placed.max(axis=0) < holder.max(axis=0)):
            del roots[b]
            for name in ("lifted", "contacts", "pairs_tested", "candidates", "shape_pairs"):
                stats[name] += 1
        else:
            assert (np.any(placed.min(axis=0) > holder.max(axis=0) + 3)
                    or np.any(placed.max(axis=0) < holder.min(axis=0) - 3))
            stats["passed"] += 1
            stats["items"] += 1
    stats["cells"], stats["roots"] = len(active), len(roots)
    order = sorted(roots)
    return _streams([roots[c] for c in order]), np.array(order, np.int64), stats


def _bent_args(rings=(), cells=()):
    x, y, sizes = _streams(rings)
    return [7, x.astype(">i4"), y, sizes.astype(np.uint32), cells, [], [], [], [], [], [], [], 2, None]


@pytest.mark.parametrize("angle,flag,offset", [
    (0, [0.], 12), (0, np.array([256], ">u2"), 12),
    (0, np.array([1j]), 12), (37., [-3.25], 300),
])
def test_bent_images_and_mirror_nonzero(angle, flag, offset):
    ring = _box(0, 0, 20, 8)
    args = _bent_args([_box(1, 5, 4, 7), ring], [1, 0])
    args[5:] = [[0], [1], [angle], [1.], flag, [4], [offset], 2, [7]]
    _compare(_kernel.bent_merge, _bent_ref, *args)


@pytest.mark.parametrize("n,x0", [(0, 0), (1, -2**31), (2, 2**31 - 12)])
def test_bent_roots_and_duplicate_rows(n, x0):
    args = _bent_args([_box(x0, -5, x0 + 11, 4)] * n, [0] * n)
    for v in args[1:4]:
        v.flags.writeable = False
    _compare(_kernel.bent_merge, _bent_ref, *args)


def test_bent_casts_before_checking_coverage_and_placing():
    ring, leaf = _box(-1, 0, 20, 8), _box(1, 5, 4, 7)
    args = _bent_args([ring, leaf], [0, 1])
    args[1] = args[1].astype(np.uint64)
    args[2] = args[2].astype(np.float32) + .75
    args[3] = np.asarray([4.5, 4.75], object)
    args[5:] = [[0], [1], [0.], [1.], [-256], [4.75], [12.5], 2, None]
    _compare(_kernel.bent_merge, _bent_ref, *args)


def test_bent_keyhole_in_its_source_cell():
    hull, hole = _box(-5, -3, 13, 8), _box(1, 0, 6, 5)
    # The product contour cuts from the left hull wall to the hole's lower
    # left vertex, walks the hole counter-clockwise, and retraces the cut.
    landing = (hull[0][0], hole[0][1])
    ring = [hull[0], landing, hole[0], *hole[:0:-1], hole[0], landing, *hull[1:]]
    (x, y, sizes), cells, stats = _kernel.bent_merge(*_bent_args([ring], [1]))
    got = list(zip(x, y))
    start = got.index(hull[0])
    assert x.dtype == y.dtype == np.int64
    _same((sizes, cells), (np.array([len(ring)], np.int64), np.array([1], np.int64)))
    assert got[start:] + got[:start] == ring
    assert stats["cells"] == stats["formed"] == stats["roots"] == 1


@pytest.mark.parametrize("changes", [
    {1: [[0]], 2: ["invalid"]}, {2: [0], 6: [0], 13: ["invalid"]},
    {6: [0], 3: [1], 13: ["invalid"]}, {3: [1], 13: ["invalid"]},
    {13: [[0]]}, {13: [3]}, {4: [7]}, {5: [0], 6: [2]},
    {5: [-1], 6: [0]}, {4: [3], 5: [2], 6: [0]},
    {5: [0], 6: [0]}, {4: [3], 5: [0], 6: [0]},
])
def test_bent_errors_and_order(changes):
    args = _bent_args([_box(0, 0, 20, 8)], [0])
    if 5 in changes:
        args[7:12] = [[0.], [1.], [0], [0], [0]]
    for position, raw in changes.items():
        args[position] = raw
    _compare(_kernel.bent_merge, _bent_ref, *args)


def test_f0_rows_and_retired_inputs(tmp_path):
    records = gds.boundary(1, 0, _box(-7, -4, 15, 9))
    path = tmp_path / "hierarchy.gds"
    path.write_bytes(gds.library(gds.structure("TOP", records)))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1, 0)
    handles = {name: layout._column_token(1, 0, name) for name in ("x", "y", "sizes")}
    rows = dict(starts=[0], cell=[0], x=layer.x, y=layer.y, sizes=layer.sizes)
    plan = _plan()
    want = _resolve_ref(plan, rows, [], [], [])
    expected_bent = _bent_ref(7, rows["x"], rows["y"], rows["sizes"], [0], *([[]] * 7), 2)
    rows.update(x=handles["x"], sizes=handles["sizes"])
    bent = (7, handles["x"], handles["y"], handles["sizes"], [0], *([[]] * 7), 2)
    got = _kernel.resolve_rows(plan, rows, [], [], [], 1)
    bent_result = _kernel.bent_merge(*bent)
    assert layout._forget(1, 0, "polygon")
    for run, args in ((_kernel.resolve_rows, (plan, rows, [], [], [], 1)), (_kernel.bent_merge, bent)):
        with pytest.raises(RuntimeError) as err:
            run(*args)
        assert type(err.value) is RuntimeError
        assert str(err.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                  "that is now released. Read it again to get a live layer.")
    _same(got, want)
    _same(bent_result, expected_bent)


@pytest.mark.parametrize("field", ["cell", "instance"])
def test_bent_converters_observe_the_borrowed_ring_counts(field):
    def inputs():
        ring = _box(2, -2, 13, 9)
        args = _bent_args([ring, ring], [0, 1])
        sizes = np.array([3, 5] if field == "instance" else [1, 1], dtype=np.int64)

        class ChangeCounts:
            def __array__(self, dtype=None, copy=None):
                sizes[:] = 4
                return np.asarray([0, 1] if field == "cell" else [], dtype=dtype)

        args[3] = sizes
        args[4 if field == "cell" else 13] = ChangeCounts()
        return args

    _same(_kernel.bent_merge(*inputs()), _bent_ref(*inputs()))
