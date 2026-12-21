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
"""CPU differential tests for stored columns, framed generators and certificates."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy34 import BOX, HOLE, I32, column, compare, inputs, load, offsets, output, same, stream

pytestmark = pytest.mark.host
FIELDS = ("s_dx", "s_dy", "a_x", "a_y", "a_csx", "a_csy", "a_rsx", "a_rsy")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def stored_ref(cols, width, pairs):
    t = inputs(cols)
    fields = t[:9] if pairs else t
    if (pairs and len(fields) < 9) or any(len(c) != len(t[0]) for c in fields):
        name = "edge-pair" if pairs else "metadata"
        raise ValueError(f"{name} columns must have equal lengths")
    return tuple(column(c, 8 if pairs and k == 8 else width) for k, c in enumerate(fields))


def select_ref(cols, rows, width, kind):
    t, rows = inputs(cols), load(rows)
    if not t:
        raise ValueError("missing columns")
    if any(len(c) != len(t[0]) for c in t):
        raise ValueError("columns must have equal lengths")
    if np.any((rows < 0) | (rows >= len(t[0]))):
        raise IndexError("column row out of range")
    return output([c[rows] for c in t], width, kind)


@pytest.mark.parametrize("width", [8, 9, 32, 33, 64])
@pytest.mark.parametrize("values", [[], [0], [I32.min, I32.max, I32.min], [2**32], [1, 2, 1]])
@pytest.mark.parametrize("pairs", [True, False])
def test_store_and_adopt(values, width, pairs):
    a = np.array(values, np.int64)[::-1]
    cols = (a,) * 8 + (None,) if pairs else (a, None)
    f = kernel.port_p1_store_pairs if pairs else kernel.port_p1_store_columns
    compare(lambda: f(cols, width), lambda: stored_ref(cols, width, pairs))


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
@pytest.mark.parametrize("rows", [[], [0], [2, 0, 2], [-1], [3]])
def test_select_width_and_order(kind, rows):
    cols = ([1, 2, I32.max], np.array([20, 15, 3], np.uint16), None)
    compare(lambda: kernel.port_p1_select(cols, rows, 32, kind), lambda: select_ref(cols, rows, 32, kind))


@pytest.mark.parametrize("mode,cols,rows", [
    ("metadata", ([2**32], [], [1.5]), []), ("metadata", ([2**32], []), []),
    ("pairs", ([I32.max + 1],) * 8 + ([],), []), ("pairs", ([1],) * 9 + ([[0]],), []),
    ("pairs", (), []), ("pairs", ([2**40],) * 8, []), ("pairs", ([1],) * 9 + ([3, 4],), []),
    ("select", ([1], []), [-1]), ("select", ([1], []), [0.5]), ("select", (), [0]),
    ("select", ([1],), [-1]), ("select", ([2**32],), [0]), ("metadata", (), []),
    ("metadata", (np.array([2, 4], dtype=">i4"),), []),
])
def test_table_first_failure(mode, cols, rows):
    if mode == "select":
        compare(lambda: kernel.port_p1_select(cols, rows, 33), lambda: select_ref(cols, rows, 33, 2))
    else:
        f = kernel.port_p1_store_pairs if mode == "pairs" else kernel.port_p1_store_columns
        compare(lambda: f(cols, 32), lambda: stored_ref(cols, 32, mode == "pairs"))


def reals(value):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {a.ndim})")
    return a.copy()


def regular_ref(angles, mags):
    a, m = reals(angles), reals(mags)
    if a.size != m.size:
        raise ValueError("variant columns must have equal lengths")
    return bool(np.all(np.isfinite(a)) and np.all(np.fmod(a, 90.) == 0) and np.all(m == 1))


@pytest.mark.parametrize("angles,mags", [([], []), ([-90], [1]), ([0, 360, -270, 0], [1] * 4),
                                         ([30, 90], [1, 2]), ([float("inf")], [1]), ([float("nan")], [1]),
                                         ([0], []), (1, [[9]]), ([[90]], [1])])
def test_variant_predicates(angles, mags):
    compare(lambda: kernel.port_p1_regular(angles, mags), lambda: regular_ref(angles, mags))
    compare(lambda: kernel.port_p1_unmagnified(mags), lambda: bool(np.all(reals(mags) == 1)))
    compare(lambda: kernel.port_p1_quarter_turns(angles),
            lambda: all(np.isfinite(x) and x % 90 == 0 for x in reals(angles)))


@pytest.mark.parametrize("mirrors", [[], False, [0., .5, -.5], [-1, 0], [[True]], ["1", "0"]])
def test_mirror_cast(mirrors):
    compare(lambda: kernel.port_p1_any_mirrored(mirrors),
            lambda: bool(load(np.ascontiguousarray(mirrors, dtype=np.int64)).any()))


def simple_ref(cols):
    t = inputs(cols)
    off = offsets(t)
    for a, b in zip(off, off[1:]):
        points = set(zip(t[0][a:b], t[1][a:b]))
        if b - a < 3 or len(points) != b - a:
            return False
    return True


@pytest.mark.parametrize("rings", [[], [[]], [BOX], [BOX, BOX], [BOX + [BOX[0]] + HOLE + [HOLE[0]]]])
def test_simple(rings):
    cols = stream(rings, np.int32)
    compare(lambda: kernel.port_p1_simple_rings(cols), lambda: simple_ref(cols))


def rect_at(left, bottom=0):
    return [(left + x, bottom + y) for x, y in BOX]


def read_rectangles(cols):
    x, y, sizes = cols
    x, y = (np.asarray(v) for v in (x, y))
    for name, c in (("x", x), ("y", y)):
        if c.ndim != 1:
            raise ValueError(f"ring stream: {name} must be 1-D, not {c.ndim}-D")
        if c.size and c.dtype.kind not in "iu":
            raise TypeError(f"ring stream: {name} must hold integers, not {c.dtype}")
    if len(x) != len(y) or (x.size and x.dtype != y.dtype):
        raise ValueError("isolated frames: x and y must share one length and width")
    if any(c.dtype == np.uint64 and c.size and int(c.max()) >= 2**63 for c in (x, y)):
        raise OverflowError("coordinate exceeds int64")
    s = np.asarray(sizes)
    if s.ndim != 1:
        raise ValueError(f"ring stream: sizes must be 1-D, not {s.ndim}-D")
    if s.size and s.dtype.kind not in "iu":
        raise TypeError(f"ring stream: sizes must hold integers, not {s.dtype}")
    sizes = s.astype(np.int64)
    if np.any(sizes < 0) or sum(map(int, sizes)) != len(x):
        raise ValueError("isolated frames: ring sizes do not cover the vertices")
    cuts = np.r_[0, np.cumsum(sizes)]
    return [(min(x[a:b]), min(y[a:b]), max(x[a:b]), max(y[a:b])) for a, b in zip(cuts, cuts[1:])]


def apart(rectangles, groups):
    for i, (x, y, right, top) in enumerate(rectangles):
        for j, (u, v, r, t) in enumerate(rectangles[:i]):
            if groups[i] == groups[j] and max(x, u) <= min(right, r) and max(y, v) <= min(top, t):
                return False
    return True


def isolated_ref(images, stored, rows, variants, identities):
    projected = None if images is None else read_rectangles(images)
    stored = read_rectangles(stored)
    rows, variants, identities = (np.ascontiguousarray(v, dtype=np.int64) for v in (rows, variants, identities))
    if len(rows) != len(stored):
        raise ValueError("isolated frames: one variant per stored row")
    for c in (rows, variants, identities):
        if c.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {c.ndim})")
    if not stored:
        return True
    if any(v < 0 or v >= len(variants) for v in rows):
        return False
    cells = variants[rows]
    return (all(0 <= c < len(identities) and identities[c] == v for c, v in zip(cells, rows))
            and apart(stored, cells) and (projected is None or apart(projected, [0] * len(projected))))


@pytest.mark.parametrize("positions,rows", [([], []), ([0], [0]), ([0, 12], [0, 0]), ([0, 0], [0, 1]),
                                            ([0, 13, 0], [0, 0, 1]), ([1], [9])])
def test_isolation(positions, rows):
    coords = stream([rect_at(k) for k in positions], np.int32)
    for images in (None, coords):
        args = (coords, rows, [0, 1], [0, 1])
        call = kernel.port_p1_isolated_cell_rows if images is None else kernel.port_p1_isolated_frames
        compare(lambda: call(*args, threads=1) if images is None else call(images, *args, threads=1),
                lambda: isolated_ref(images, *args))


@pytest.mark.parametrize("cols,rv,vc", [
    (([[1]], [1.5], []), [], []), (([1], [], [-1]), [[1]], []), (([1.5], [], [-1]), [], []),
    ((np.array([0], np.int32), np.array([0], np.int64), [-1]), [], []),
    ((np.array([2**63], np.uint64), np.array([1], np.uint64), [-1]), [], []),
    (([1], [2], [-1]), [[0]], []), (([], [], []), [[1]], [[1]]),
    (stream([BOX]), [[1]], [[2]]), (stream([BOX]), [], ["wrong"]),
])
def test_isolation_admission_order(cols, rv, vc):
    compare(lambda: kernel.port_p1_isolated_cell_rows(cols, rv, vc, [0]),
            lambda: isolated_ref(None, cols, rv, vc, [0]))


def hierarchy(children):
    h = dict(cell_count=3, tops=[0], s_parent=[0, 0], s_child=children, s_code=[0, 4], s_x=[0, 15], s_y=[0, 0])
    return dict(h, **{k: [] for k in "a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry".split()})


def parity_ref(h, cells):
    states = [set() for _ in range(h["cell_count"])]
    for top in h["tops"]:
        states[top].add(False)
    for p, child, code in zip(h["s_parent"], h["s_child"], h["s_code"]):
        states[child].update(m != (code >= 4) for m in states[p])
    out = []
    for c in load(cells):
        if not 0 <= c < len(states):
            raise IndexError("edge cell outside hierarchy")
        if len(states[c]) == 2:
            raise ValueError("edge rows have mirrored AND unmirrored images; a row-level anchored answer does not exist")
        out.append(True in states[c])
    return np.array(out, np.int64)


@pytest.mark.parametrize("children,rows", [([1, 2], []), ([1, 2], [2, 0, 2, 1]), ([1, 1], [1, -1]),
                                           ([1, 1], [-1, 1]), ([1, 1], [2])])
def test_parity(children, rows):
    h = hierarchy(children)
    compare(lambda: kernel.port_p1_parity(h, rows), lambda: parity_ref(h, rows))


def plan(angles, mirrors, step):
    fields = {k: [step] for k in FIELDS}
    return dict(fields, ct_angle=angles, ct_mirror=mirrors, ct_mag=np.ones(len(angles)))


def matrix(angle, mirror):
    basis = np.array(((0, -1), (1, 0)), np.int64)
    return np.linalg.matrix_power(basis, int(angle // 90) % 4) @ np.diag([1, -1 if mirror else 1])


def commutes_ref(p, op, args, values):
    turns, mags, mirrors = p["ct_angle"], p["ct_mag"], p["ct_mirror"]
    if len(turns) != len(mags) or len(mirrors) != len(turns):
        raise ValueError("generator placement columns differ in length")
    if op != 3:
        trivial = all(a == 0 and m == 1 and not r for a, m, r in zip(turns, mags, mirrors))
        return trivial and (op == 1 or op == 4 and len(args) == 2 and all(
            args[i % 2] <= 0 or v % args[i % 2] == 0 for i, k in enumerate(FIELDS) for v in p[k]))
    if len(args) != 4 or len(values) != 2 or values[1] != 1 or values[0] % 90:
        return False
    a = matrix(values[0], args[0])
    for angle, mag, mirror in zip(turns, mags, mirrors):
        if mag != 1 or angle % 90:
            return False
        b = matrix(angle, mirror)
        if np.any(a @ b != b @ a) or np.any(b @ args[1:3] != args[1:3]):
            return False
    for k, j in zip(FIELDS[::2], FIELDS[1::2]):
        if len(p[k]) != len(p[j]):
            raise ValueError("unequal placement coordinates")
        if any(np.any(a @ pt != pt) for pt in zip(p[k], p[j])):
            return False
    return True


@pytest.mark.parametrize("op,args,values", [(1, (), ()), (4, (2, 4), ()), (3, (1, 0, 0, 32), (90, 1)),
                                            (3, (0, 3, -5, 64), (0, 1)), (3, (), (37, 2))])
@pytest.mark.parametrize("p", [plan([], [], 0), plan([0, 0], [0, 0], 4), plan([-90], [1], 0),
                               plan([90], [0], 1), plan([0], [], 0)])
def test_commutes(p, op, args, values):
    compare(lambda: kernel.port_p1_generator_commutes(p, op, args, values),
            lambda: commutes_ref(p, op, args, values))


def translated_boxes():
    return [rect_at(32), rect_at(0), rect_at(32)], [1, 0, 1], [9, 4]


@pytest.mark.parametrize("n", [0, 1, 3])
@pytest.mark.parametrize("width", [32, 64])
def test_attributed_generator_frames(n, width):
    rings, frame, ids = translated_boxes()
    rings, frame = rings[:n], frame[:n]
    ordered = [rings[frame.index(f)] for f in sorted(set(frame))]
    want = []
    for ring in ordered:
        (x, y), (_, top), (right, _), _ = ring
        want.append([(x, top), (right, top), (right, y), (x, y)])
    x, y, sizes = stream(want, WIDTH_COORD[width])
    got = kernel.port_p1_generator_frames(1, stream(rings), frame, ids, 1, (), width)
    same(got, (x, y, sizes.astype(np.int64), np.array([ids[f] for f in sorted(set(frame))], np.uint32)))


WIDTH_COORD = {32: np.int32, 64: np.int64}


@pytest.mark.parametrize("n", [0, 1, 3])
def test_attributed_corner_frames(n):
    rings, frames, identities = translated_boxes()
    rings, frames = rings[:n], frames[:n]
    x, y, s, owners = kernel.port_p1_corner_frames(0, stream(rings), frames, identities, [-90, 90], 32)
    assert (x.dtype, y.dtype, s.dtype, owners.dtype) == (np.int32, np.int32, np.int64, np.uint32)
    expect = []
    for f in sorted(set(frames)):
        expect.extend((identities[f], vx - 1, vy - 1, vx + 1, vy + 1) for vx, vy in rings[frames.index(f)])
    cuts = np.r_[0, np.cumsum(s)]
    actual = [(int(k), x[a:b].min(), y[a:b].min(), x[a:b].max(), y[a:b].max())
              for k, a, b in zip(owners, cuts, cuts[1:])]
    np.testing.assert_array_equal(owners, [k for k, *_ in expect])
    np.testing.assert_array_equal(s, np.full(len(expect), 4))
    assert sorted(actual) == sorted(expect)


@pytest.mark.parametrize("rings", [[], [BOX], [BOX, BOX], [BOX + [BOX[0]] + HOLE + [HOLE[0]]]])
def test_curves_preserve_axis_aligned_contours(rings):
    cols = stream(rings, np.int32)
    expected = set()
    for ring in rings:
        # Even-odd fill at the centres of unit cells, independent of the merge and curve kernels.
        for x in range(12):
            for y in range(12):
                crosses = sum(u == v and u > x + .5 and min(a, b) < y + .5 < max(a, b)
                              for (u, a), (v, b) in zip(ring, ring[1:] + ring[:1]))
                if crosses % 2:
                    expected.add((x, y))
    region = kernel.port_p1_region(1, cols)
    for op, args in ((5, (0, 0, 8)), (6, (2, 1))):
        assert kernel.port_p1_curved(region, op, args).area() == len(expected)
        assert kernel.port_p1_curve_columns(1, cols, op, args).area() == len(expected)


@pytest.mark.parametrize("function,frames,ident,params,exc,message", [
    ("corner_frames", [0, 1], [], ([37.],), ValueError, "corner frames must match ring rows"),
    ("corner_frames", [1], [], ([37.],), ValueError, "corners: angle has no exact rational tangent"),
    ("generator_frames", [1], [], (1, ()), IndexError, "generator frame outside identity table"),
    ("generator_frames", [1, 0], [], (1, ()), ValueError, "generator frames must match ring rows"),
    ("generator_frames", [0], [-1], (1, ()), IndexError, "generator frame outside identity table"),
])
def test_frame_first_refusal(function, frames, ident, params, exc, message):
    with pytest.raises(exc) as caught:
        getattr(kernel, "port_p1_" + function)(0, stream([BOX]), frames, ident, *params)
    assert type(caught.value) is exc and str(caught.value) == message


def test_pinned_chain():
    cols = stream([BOX, HOLE], np.int32)
    pins = kernel.port_p1_rings(cols, width=32, _native=True)
    mask = kernel.port_p1_store_columns(([0, -1],), 8, _native=True)[0]
    assert kernel.port_p1_simple_rings(pins)
    same(kernel.port_p1_select((mask,), [1, 0, 1], 8), (np.array([1, 0, 1], bool),))
    assert not kernel.port_p1_isolated_frames(pins, pins, mask, [0, 1], [0, 1])
    same(kernel.port_p1_gather(pins, [1, 0], 32), output(inputs(stream([HOLE, BOX])), 32, 0))


def test_generated_table_ownership():
    from davinci import _port_p1_cmds as commands
    from davinci.arrays import EdgeArray, EdgePairArray, PolygonArray
    from davinci.layer import Layer

    x, y, sizes = stream([BOX], np.int32)
    layer = Layer.from_vertices(1, 0, x, y, sizes, copy=True)
    assert isinstance(layer._buffer_x, kernel._PinnedColumn)
    x[0] = 71
    same(layer.x, np.array([p[0] for p in BOX], np.int32))
    source = np.array([4, 1], np.int32)
    edges = EdgeArray(*kernel.port_p1_edges((source,) * 5, width=32, _native=True))
    pairs = EdgePairArray(*kernel.port_p1_store_pairs((source,) * 9, 32, _native=True))
    _, owners, counts = kernel.port_p1_metadata(source, _native=True)
    polygons = PolygonArray(owners, counts)
    for table, store, name in ((edges, commands.store_edges, "x1"), (pairs, commands.store_pairs, "a_x1"),
                               (polygons, commands.store_polygon, "vertex_count")):
        assert store(table) is table
        assert isinstance(kernel._p1_field(table, name), kernel._PinnedColumn)
        public = getattr(table, name)
        same(public, source.astype(public.dtype))
        public[0] = 6
        assert kernel._p1_field(table, name)[0] == 6
    assert source[0] == 4
