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
"""CPU differential tests for the generator column boundary and variant matrices."""

import math

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
COORD = "generated coordinate leaves the run's 32-bit width"
U32 = "row metadata exceeds uint32"
INTS = "native columns must hold integers"
ONE_DIM = "native columns must be one-dimensional"
I32 = np.iinfo(np.int32)
WIDTH = {8: np.bool_, 9: np.uint8, 32: np.int32, 33: np.uint32}
BOX = [(0, 0), (0, 12), (12, 12), (12, 0)]
HOLE = [(3, 3), (8, 3), (8, 8), (3, 8)]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def load(value):
    if hasattr(value, "shape") and len(value.shape) == 1 and value.shape[0] == 0:
        return np.empty(0, np.int64)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    if a.ndim != 1:
        raise ValueError(ONE_DIM)
    if not a.size:
        return np.empty(0, np.int64)
    if a.dtype == np.bool_:
        a = a.view(np.uint8)
    if a.dtype.kind not in "iu" or not a.dtype.isnative:
        raise TypeError(INTS)
    return a.astype(np.int64)


def inputs(columns):
    out = []
    for c in columns:
        out.append(np.zeros(len(out[0]) if out else 0, np.int64) if c is None else load(c))
    return out


def column(a, width):
    if width == 32 and np.any((a < I32.min) | (a > I32.max)):
        raise OverflowError(COORD)
    if width == 33 and np.any((a < 0) | (a > 2**32 - 1)):
        raise OverflowError(U32)
    return a.astype(WIDTH.get(width, np.int64))


def output(table, width, kind):
    return tuple(column(c, width if kind == 2 or kind == 0 and i < 2 or kind == 1 and i > 0 else 64)
                 for i, c in enumerate(table))


def offsets(table):
    if len(table) < 3 or len(table[0]) != len(table[1]):
        raise ValueError("ring columns must have equal lengths")
    off = [0]
    for size in table[2]:
        end = off[-1] + int(size)
        if size < 0 or end > len(table[0]):
            raise ValueError("invalid ring size")
        off.append(end)
    if off[-1] != len(table[0]):
        raise ValueError("ring sizes do not match vertices")
    return np.array(off, np.int64)


def equal(table, n):
    if len(table) < n:
        raise ValueError("missing columns")
    if any(len(c) != len(table[0]) for c in table):
        raise ValueError("columns must have equal lengths")


def same(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            same(a, e)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.flags.c_contiguous and actual.flags.writeable
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def compare(call, oracle):
    try:
        expected = oracle()
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        with pytest.raises(type(exc)) as caught:
            call()
        assert type(caught.value) is type(exc) and str(caught.value) == str(exc)
    else:
        same(call(), expected)


def stream(rings, dtype=np.int64):
    points = np.array([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.array([len(ring) for ring in rings], np.uint32)


def rings_ref(cols, width, op):
    t = inputs(cols)
    off = offsets(t)
    if op == 7:
        edges = [(r, *p, *q) for r, (start, end) in enumerate(zip(off, off[1:]))
                 for row in [list(zip(t[0][start:end], t[1][start:end]))]
                 for p, q in zip(row[-1:] + row[:-1], row)]
        t = np.array(edges, np.int64).reshape(-1, 5).T
    return output(t, width, int(op == 7))


@pytest.mark.parametrize("rows", [[], [BOX], [BOX, HOLE, BOX], [[(I32.min, 0), (I32.max, -1)]]])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("op", [0, 7])
def test_rings_and_boundary_edges(rows, width, op):
    cols = stream(rows, np.int32)
    compare(lambda: kernel.port_p1_rings(cols, op, width=width), lambda: rings_ref(cols, width, op))


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint8, np.int16, np.uint16,
                                   np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("width", [8, 9, 32, 33, 64, 17])
def test_edge_store_strides_and_width(dtype, width):
    raw = np.array([1, 0, 3, 1, 0, 2], dtype)[::-2]
    if dtype == np.uint64:
        raw[0] = 2**64 - 1
    raw.setflags(write=False)
    cols = (raw, None, raw, raw, raw)
    compare(lambda: kernel.port_p1_edges(cols, width=width), lambda: output(inputs(cols), width, 1))


def pairs_ref(cols, rows, side, width):
    t = inputs(cols)
    selection = None if rows is None else load(rows)
    equal(t, 9)
    ids = range(len(t[0])) if selection is None else selection
    fields = [[] for _ in range(5)]
    for r in ids:
        if not 0 <= r < len(t[0]):
            raise IndexError("pair row out of range")
        # the pair's own order, symmetric or not (decision 349)
        start = 4 if side else 0
        for dest, value in zip(fields, (r, *(c[r] for c in t[start:start + 4]))):
            dest.append(value)
    return output([np.array(c, np.int64) for c in fields], width, 1)


@pytest.mark.parametrize("rows", [None, [], [2], [2, 0, 2], [-1], [3]])
@pytest.mark.parametrize("side", [0, 1])
def test_pair_sides(rows, side):
    cols = ([9, -2, -8], [1, 9, 4], [5, 6, 7], [0, 0, 1],
            [0, 1, 2], [0, 1, 4], [2, 4, 5], [2, 2, 2], [1, 0, 1])
    compare(lambda: kernel.port_p1_pairs(cols, rows, side, 32), lambda: pairs_ref(cols, rows, side, 32))


def gather_ref(cols, rows, width):
    t = inputs(cols)
    rows = load(rows)
    off = offsets(t)
    if np.any((rows < 0) | (rows >= len(t[2]))):
        raise IndexError("polygon row out of range")
    verts = [v for r in rows for v in range(off[r], off[r + 1])]
    return output((t[0][verts], t[1][verts], t[2][rows]), width, 0)


def metadata_ref(sizes):
    sizes = load(sizes)
    off = [0]
    for n in sizes:
        if n < 0:
            raise ValueError("negative ring size")
        off.append(off[-1] + int(n))
        if off[-1] >= 2**63:
            raise OverflowError("generated coordinate leaves int64")
    return np.array(off, np.int64), np.zeros(sizes.size, np.uint32), column(sizes, 33)


@pytest.mark.parametrize("rows", [[], [0], [2, 1, 0, 2], [3], [-1]])
def test_gather(rows):
    cols = stream([BOX, [], HOLE], np.int32)
    compare(lambda: kernel.port_p1_gather(cols, rows, 32), lambda: gather_ref(cols, rows, 32))


@pytest.mark.parametrize("sizes", [[], [0], [3, 0, 3], [2**32], [-1], [2**63 - 1, 1, -1], [2**32, -1]])
def test_metadata(sizes):
    compare(lambda: kernel.port_p1_metadata(sizes), lambda: metadata_ref(sizes))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.int16])
@pytest.mark.parametrize("rows", [[], BOX, BOX + BOX])
def test_vertices(dtype, rows):
    cols = stream([rows], dtype)
    width = 32 if cols[0].itemsize == 4 else 64
    x, y, _ = inputs(cols)
    expected = column(np.column_stack((x, y)), width)
    same(kernel.port_p1_vertices(cols), expected)


def test_vertices_checks_y_before_interleaving():
    x = np.array([1, 2], np.int32)
    for cols in ((x,), (x, [3])):
        with pytest.raises(ValueError) as caught:
            kernel.port_p1_vertices(cols)
        assert str(caught.value) == "ring columns must have equal lengths"
    same(kernel.port_p1_vertices((x, [3, 4, 5])), np.array([[1, 3], [2, 4]], np.int32))


def matrix_ref(angle, mag, mirror):
    a, m, r = np.asarray(angle, np.float64), np.asarray(mag, np.float64), load(mirror)
    if len(a) != len(m) or len(a) != len(r):
        raise ValueError("variant matrix: angle, mag and mirror differ in length")
    ortho = (a % 90 == 0) & (m == 1)
    ids = np.flatnonzero(~ortho)
    coeff = []
    for i in ids:
        theta = a[i] * (math.pi / 180)
        c, s = math.cos(theta) * m[i], math.sin(theta) * m[i]
        sign = -1.0 if int(r[i]) % 256 else 1.0
        coeff.append((c, -s * sign, s, c * sign))
    fields = tuple(np.array(coeff, np.float64).reshape(-1, 4).T)
    return (*fields, ids.astype(np.int64), ortho, ((a // 90) % 4).astype(np.uint8), np.ascontiguousarray(mirror))


@pytest.mark.parametrize("a,m,r", [([], [], []), ([90], [1], [1]), ([-90, 0, 45, 45, 180], [1, 2, 1, 1, 2],
                                   np.array([0, 256, 1, -1, 2], np.int16)),
                                   ([0, 90], [1], [0, 1]), ([0], [], [1.5])])
def test_matrix(a, m, r):
    def call():
        out = kernel.port_p1_variant_matrix(dict(angle=a, mag=m, mirror=r))
        return tuple(out[k] for k in ("a", "b", "c", "d", "nvid", "ortho", "q", "m"))
    compare(call, lambda: matrix_ref(a, m, r))


@pytest.mark.parametrize("columns", [([1], [[0]], [-1]), ([1.5], [], [-1]), ([1], [], [-1]),
                                     ([0], [0], [2]), ([0], [0], [0]), ([2**31], [0], [1]),
                                     (np.array([1], dtype=">i2"), [0], [1])])
def test_first_ring_error(columns):
    compare(lambda: kernel.port_p1_rings(columns, width=32), lambda: rings_ref(columns, 32, 0))


@pytest.mark.parametrize("rows,mirror,dx", [
    ([BOX, HOLE], False, 2), ([HOLE, BOX, HOLE], True, -9),
    ([[(0, -I32.max)]], False, 1), ([], True, I32.max),
])
def test_quarter_turn_ring_order(rows, mirror, dx):
    def oracle():
        result = [[((y if mirror else -y) + dx, x - 1) for x, y in (r[::-1] if mirror else r)] for r in rows]
        if any(v < I32.min or v > I32.max for r in result for p in r for v in p):
            raise OverflowError("transformed: a coordinate leaves the run's width")
        return output(inputs(stream(result)), 32, 0)

    compare(lambda: kernel.port_p1_rings(stream(rows), 3, (int(mirror), dx, -1, 32), (90, 1), 32), oracle)


@pytest.mark.parametrize("cols,rows", [
    (([1], [], [-1]), [-1]), (([1], [], [-1]), [1.5]),
    (([[0]], [], [-1]), [1.5]), (([2**31], [0], [1]), [-1]),
])
def test_gather_failure_order(cols, rows):
    compare(lambda: kernel.port_p1_gather(cols, rows, 32), lambda: gather_ref(cols, rows, 32))


def test_handles_and_snapshot(tmp_path):
    path = tmp_path / "pins.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, BOX))))
    db = davinci.Layout(str(path))
    layer = db.read_layer(1)
    expected = rings_ref((layer.x, layer.y, layer.sizes), 32, 0)
    pins = tuple(db._column_token(1, 0, name) for name in ("x", "y", "sizes"))
    made = kernel.port_p1_rings(pins, width=32, _native=True)
    got = kernel.port_p1_vertices(made)
    same(got, np.column_stack(expected[:2]))
    same(layer.vertices_of(0), got)
    assert db._forget(1, 0, "polygon")
    for c, e in zip(made, expected):
        same(c.export(), e)
    with pytest.raises(RuntimeError) as caught:
        kernel.port_p1_gather(pins, [-1], 32)
    assert str(caught.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                 "that is now released. Read it again to get a live layer.")


def test_later_argument_cannot_change_snapshot():
    x = np.array([12], np.int64)

    class Change:
        def __array__(self, dtype=None, **kw):
            x[0] = 90
            return np.array([1], dtype=dtype)

    same(kernel.port_p1_rings((x, Change(), [1])), tuple(np.array([n], np.int64) for n in (12, 1, 1)))


@pytest.mark.parametrize("merge,spans,clockwise", [(False, False, False), (True, False, False),
                                                   (True, True, True), (True, True, False)])
def test_region_hole(merge, spans, clockwise):
    raw_contours = spans and not clockwise
    loops = [BOX[::-1], HOLE] if raw_contours else [BOX + [BOX[0]] + HOLE + [HOLE[0]]]
    region = kernel.port_p1_region(7, stream(loops, np.int32), merge, spans, clockwise)
    expected = 12 * 12 if raw_contours else 12 * 12 - 5 * 5
    assert region.area() == expected
