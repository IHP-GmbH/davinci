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
"""CPU contracts for row expressions, pair selections and geometry payloads."""

from fractions import Fraction
from math import atan2, gcd, isqrt

import numpy as np
import pytest

from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.layer import Layer
from davinci.props import Props
from davinci.settings import settings
from test_py2cpp_full_f0 import _open, STALE


@pytest.fixture(autouse=True)
def cpu_route(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def columns(rings, dtype=np.int32):
    xy = np.array([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return xy[:, 0], xy[:, 1], np.array(list(map(len, rings)), np.int64)


def region(rings):
    return _kernel.Region.from_rings(9, *columns(rings), merge=False)


def assert_rows(actual, indices):
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, np.asarray(indices, dtype=np.int64))


def refusal(call, kind, message):
    with pytest.raises(kind) as caught:
        call()
    assert type(caught.value) is kind
    assert str(caught.value) == message


PAIR = [[0, 0, 3, 4, 1, 4, 4, 8], [0, 0, -3, 4, 3, 4, 7, 7],
        [0, 0, 0, 0, 2, 2, 2, 1], [0, 0, 1, 1, 0, 0, 0, 3],
        [0, 0, 3, 4, 1, 4, 4, 8], [5, -2, -1, 1, 2, -4, -1, -1]]


def pairs(rows):
    return _kernel.PairRows.from_array(EdgePairArray(*rows.T))


def rounded_length(edge):
    x, y, xx, yy = map(int, edge)
    squared = (xx-x)**2 + (yy-y)**2
    q = isqrt(squared)
    return q + (squared - q*q > q)


def lengths(rows, lo, hi, inclusive, negate, both):
    def admitted(edge):
        value = rounded_length(edge)
        return ((lo is None or Fraction(lo) <= value)
                and (hi is None or value < Fraction(hi) or inclusive and value == Fraction(hi))) != negate

    combine = all if both else any
    return [r for r, pair in enumerate(rows) if combine(admitted(side) for side in pair.reshape(2, 4))]


def inner_directions(rows):
    for row in rows.tolist():
        x, y, xx, yy, a, b, aa, bb = row
        dx, dy, da, db = xx-x, yy-y, aa-a, bb-b
        cos, sin = abs(dx*da + dy*db), abs(dx*db - dy*da)
        div = max(gcd(cos, sin), 1)
        yield cos//div, sin//div


def inner_rows(directions, lower, upper, exact, negate, lower_all, upper_all, lower_none, upper_none):
    out = []
    a, b = atan2(lower[1], lower[0]), atan2(upper[1], upper[0])
    for r, (x, y) in enumerate(directions):
        angle = atan2(y, x)
        if exact:
            hit = (x == y == 0) or (not lower_none and angle == a)
        else:
            hit = ((x != 0 or y != 0) and not lower_none and not upper_none
                   and (lower_all or angle >= a) and (upper_all or angle < b))
        if hit != negate:
            out.append(r)
    return out


@pytest.mark.parametrize("n", [0, 1, len(PAIR)])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_pair_rows_in_direction_order(n, dtype):
    raw = np.array(PAIR[:n], dtype).reshape(-1, 8)
    owner = pairs(raw)
    for opts in [(5, 5, True, False, True), ("3/2", 5, False, True, False),
                 (None, None, False, False, False)]:
        assert_rows(_kernel.port_p3_pair_length(owner, *opts), lengths(raw, *opts))
    directions = list(inner_directions(raw))
    scale = max([1] + [max(p) for p in directions])
    bound = _kernel.port_p3_pair_angle_limit(owner)
    assert type(bound) is int and bound == 2**62 // scale
    for flags in [(True, False, False, False, False, False), (False, False, False, False, False, False),
                  (False, True, True, True, False, False), (True, True, True, False, True, False),
                  (False, True, False, False, False, True)]:
        args = (1, 0), (0, 1), *flags
        assert_rows(_kernel.port_p3_pair_angle(owner, *args), inner_rows(directions, *args))
    edges = _kernel.port_p3_pair_edges(owner, 13)
    assert edges.layer_key == 13
    assert edges.rows().dtype == np.int32
    np.testing.assert_array_equal(edges.rows(), raw.reshape(-1, 4))


def test_pair_facade_admission_before_bound_callback():
    raw = np.array([[0, 0, 5, 0, 5, 2, 0, 2]], np.int32)
    result, _, _ = _kernel.port_p4_distance_filter(pairs(raw), 2, 3, False, owned=True)
    public = EdgePairArray._from_native(result)
    assert_rows(_kernel.port_p3_pair_length(public, 5, 5, True, False, True), [0])
    assert public._native_pairs is result

    class Bound:
        def __str__(self):
            public.a_x1[:] = 5
            return "5"

    assert_rows(_kernel.port_p3_pair_length(public, Bound(), 5, True, False, True), [0])
    raw[0, 0] = 5
    options = 5, 5, True, False, True
    assert_rows(_kernel.port_p3_pair_length(public, *options), lengths(raw, *options))


def test_pair_coordinate_limits_and_failure_order():
    raw = np.array([[-2**31, 0, 2**31-1, 0, 0, 2**31-1, 0, -2**31]], np.int64)
    owner = pairs(raw)
    edges = _kernel.port_p3_pair_edges(owner, 1)
    export = edges.rows()
    export.fill(9)
    np.testing.assert_array_equal(edges.rows(), raw.reshape(-1, 4))
    for call in (lambda: _kernel.port_p3_pair_length(owner, -1, "bad", False, False, False),
                 lambda: _kernel.port_p3_pair_angle_limit(owner),
                 lambda: _kernel.port_p3_pair_angle(owner, (1, 0), (1, 1), *([False]*6))):
        refusal(call, OverflowError, "edge-pair coordinate outside proven window")
    refusal(lambda: _kernel.port_p3_pair_angle(owner, (), (), *([False]*6)), IndexError, "tuple index out of range")
    raw[0, 0] -= 1
    refusal(lambda: _kernel.port_p3_pair_edges(pairs(raw), 1), OverflowError,
            "bridge: an edge coordinate is beyond int32, which the geometry core's edges cannot hold")
    small = pairs(np.array(PAIR, np.int32))
    refusal(lambda: _kernel.port_p3_pair_length(small, -1, "x", True, False, True), ValueError, "invalid integer bound")
    refusal(lambda: _kernel.port_p3_pair_length(small, -1, None, True, False, True), ValueError,
            "length bounds must be nonnegative")


def angle_rows(rows, lower, upper, exact, negate, absolute, family):
    wanted = []
    lo, hi = atan2(lower[1], lower[0]), atan2(upper[1], upper[0])
    for r, (ax, ay, bx, by) in enumerate(rows.tolist()):
        x, y = bx-ax, by-ay
        if x < 0 or x == 0 and y < 0:
            x, y = -x, -y
        if x == y == 0:
            continue
        angle = atan2(y, x)
        if family:
            ortho, diagonal = x*y == 0, x == abs(y)
            keep = (ortho, ortho or diagonal, diagonal)[family-1]
        elif exact:
            keep = (abs(angle) if absolute else angle) == lo
        else:
            keep = lo <= angle < hi or (absolute and x != 0 and lo <= -angle < hi)
        if keep != negate:
            wanted.append(r)
    return wanted


@pytest.mark.parametrize("n", [0, 1, 12])
def test_edge_angle_families(n):
    raw = np.array(PAIR, np.int32).reshape(-1, 4)[:n]
    edges = _kernel.Edges.from_rows(1, raw)
    for opts in [(True, False, True, 0), (False, True, False, 0), (False, True, True, 0),
                 (False, False, True, 1), (False, True, False, 2), (False, False, False, 3)]:
        args = (1, 1), (0, 1), *opts
        assert_rows(_kernel.port_p3_edge_angle(edges, *args), angle_rows(raw, *args))


@pytest.mark.parametrize("starts,sizes,indices", [
    ([], [], []), ([29, 1], [1], [0]), ([3, 14, 3, 43], [2, 0, 3], [0, 1, 2, 4]),
    ([2**31-1, 0], [2, 2], [1, 3])])
def test_implicit_windows(starts, sizes, indices):
    expanded = [start + i for start, count in zip(starts, sizes) for i in range(count)]
    got = _kernel.port_p3_implicit(np.array(starts, np.int32), np.array(sizes, np.int64), indices)
    assert_rows(got, [expanded[i] for i in indices])


def test_reviewed_negative_start_refusal():
    # The pinned arithmetic returned 0 here. The reviewed window check rejects
    # the negative origin before accessing any vertex in a subsequent command.
    refusal(lambda: _kernel.port_p3_implicit([-1], [2], [1]), ValueError, "negative implicit edge start")


def test_native_selection_chains_through_two_calls():
    raw = np.asarray(PAIR, dtype=np.int32)
    take = lengths(raw, 5, 5, True, False, True)
    selected = _kernel.port_p3_pair_length(pairs(raw), 5, 5, True, False, True, _owned=True)
    mapped = _kernel.port_p3_implicit([12], [len(raw)], selected, _owned=True)
    del selected
    assert_rows(mapped.export(), [12 + i for i in take])


@pytest.mark.parametrize("starts,sizes,rows,kind,message", [
    ([], [-1], None, ValueError, "implicit edge windows differ in length"),
    ([0], [-1], None, ValueError, "invalid implicit edge count"),
    ([0, 0], [2**63-1, 1], [], ValueError, "invalid implicit edge count"),
    ([0], [4], [[5]], ValueError, "select_edges: a reference array is one-dimensional, got shape (1, 1)"),
    ([0], [4], [99., -2.], TypeError, "select_edges: reference indices must use an integer dtype"),
    ([0], [4], [5, 5], ValueError,
     "select_edges: a reference array must be sorted ascending with no repeats -- it is a SET of the referenced layer's rows"),
    ([0], [4], [-3, 8], ValueError, "select_edges: reference names rows -3..8 of a layer with 4 rows")])
def test_implicit_error_priority(starts, sizes, rows, kind, message):
    refusal(lambda: _kernel.port_p3_implicit(starts, sizes, rows), kind, message)


def raw_area(x, y, sizes, starts, guard):
    width = x.dtype.itemsize * 8
    if len(x) != len(y) or len(starts) < len(sizes):
        raise ValueError("area: mismatched columns")
    vertices = list(zip(map(int, x), map(int, y)))
    total, wide = 0, False
    for first, n in zip(starts, sizes):
        if first < 0 or n < 0 or first+n > len(vertices):
            raise ValueError("area: invalid ring window")
        if n == 0:
            continue
        ring = vertices[first:first+n]
        extent = max(max(axis)-min(axis) for axis in zip(*ring))
        if extent > 2**(31 if width == 32 else 63)-1:
            raise OverflowError("ring extent exceeds coordinate width")
        if n * extent**2 >= 2**61:
            raise OverflowError("ring exceeds the exact-area budget")
        wide |= extent >= 2**29 or max(abs(v) for p in ring for v in p) > 2**60
        total += abs(sum(x0*y1 - y0*x1 for (x0, y0), (x1, y1) in zip(ring, ring[1:]+ring[:1]))) // 2
    if (guard or wide) and total > 2**63-1:
        raise OverflowError("total area exceeds int64")
    return total, wide


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_raw_area_window_parity(dtype):
    # A clockwise inner loop reached and left over the same cut subtracts its area.
    ring = [(0, 0), (9, 0), (9, 9), (0, 9), (0, 0), (2, 2),
            (2, 6), (6, 6), (6, 2), (2, 2), (0, 0)]
    shift = 2**31-20 if dtype == np.int32 else 2**61
    displaced = [(x+shift, y+shift) for x, y in ring]
    x, y, _ = columns([displaced, [(0, 0), (3, 0), (0, 1)]], dtype)
    for sizes, starts in [([], []), ([0], [len(x)]), ([len(ring)], [0]),
                          ([3, len(ring), 3], [len(ring), 0, len(ring)])]:
        for guard in (True, False):
            expected = raw_area(x, y, sizes, starts, guard)
            actual = _kernel.port_p3_raw_area(x, y, sizes, starts, guard)
            assert type(actual[0]) is int and type(actual[1]) is bool
            assert actual == expected


def test_flat_area_command_forwards_read_columns(tmp_path, monkeypatch):
    layout = _open(tmp_path)
    layer = layout.read_layer(1, 0)
    measure = _kernel.port_p3_raw_area
    calls = []

    def capture(x, y, sizes, starts, guard_total):
        result = measure(x, y, sizes, starts, guard_total)
        calls.append((tuple(type(c) for c in (x, y, sizes, starts)), guard_total, result))
        return result

    monkeypatch.setattr(_kernel, "port_p3_raw_area", capture)
    merged = layer.area().record()["value_dbu2"]
    assert calls.pop() == ((_kernel._PinnedColumn,) * 4, False, (1164, False))
    assert int(layer.raw().area().record()["value_dbu2"]) == 1164
    assert calls.pop() == ((np.ndarray,) * 4, True, (1164, False))
    counts = layer._buffer_sizes
    layer._sizes = layer.sizes.copy()
    assert layer.area().record()["value_dbu2"] == merged
    assert calls.pop() == ((np.ndarray,) * 4, False, (1164, False))
    layer._sizes = counts
    layout.read_layer(2)
    assert layer.area().record()["value_dbu2"] == merged
    assert calls == [((np.ndarray,) * 4, False, (1164, False))]


@pytest.mark.parametrize("x,y,sizes,starts,kind", [
    ([2**31-1, -2**31], [0], [3], [], ValueError),
    ([2**31-1, -2**31], [0, 0], [3], [0], ValueError),
    ([2**31-1, -2**31], [0, 0], [2], [0], OverflowError),
    ([0, 2**30], [0, 0], [2], [0], OverflowError)])
def test_raw_area_refusals(x, y, sizes, starts, kind):
    x, y = np.array(x, np.int32), np.array(y, np.int64)
    with pytest.raises(kind) as expected:
        raw_area(x, y, sizes, starts, True)
    refusal(lambda: _kernel.port_p3_raw_area(x, y, sizes, starts), kind, str(expected.value))


@pytest.mark.parametrize("n", [0, 1, 5])
def test_expression_columns_and_names(n):
    widths = [2, 7, 3, 2, 6][:n]
    polygons = region([box(20*i, 0, 20*i+w, 5) for i, w in enumerate(widths)])
    values = np.array([4, 2, np.nan, 4, 0][:n], np.float64)
    labels = np.array(["λ", "yes", None, "λ", "yes"][:n], object)
    props = Props(n)
    props.put("v", values)
    props.put("t", labels)
    # width >= 3 || (v >= 3 && t == 'λ'); dbu=1 keeps lengths in database units.
    program = [("shape", "bbox.width", 0, []), ("num", "", 3, []), ("bin", ">=", 0, [0, 1]),
               ("name", "v", 0, []), ("bin", ">=", 0, [3, 1]), ("property", "t", 0, []),
               ("str", "λ", 0, []), ("bin", "==", 0, [5, 6]), ("bin", "&&", 0, [4, 7]),
               ("bin", "||", 0, [2, 8])]
    want = [r for r, (w, v, t) in enumerate(zip(widths, values, labels)) if w >= 3 or v >= 3 and t == "λ"]
    assert_rows(_kernel.port_p3_expression(polygons, program, 9, props, 1), want)
    assert_rows(_kernel.port_p3_expression(polygons, program[:5], 4, props, 1), np.flatnonzero(values >= 3))
    program += [("name", "missing", 0, []), ("name", "later", 0, [])]
    refusal(lambda: _kernel.port_p3_expression(polygons, program, -1, props, 1), ValueError,
            "unknown expression name: missing")


@pytest.mark.parametrize("key,value", [("v", 1), ("t", "x")])
def test_expression_checks_a_referenced_short_property(key, value):
    polygons = region([box(0, 0, 2, 2), box(4, 0, 6, 2)])
    props = Props(1)
    props.put(key, value)
    code = [("name", key, 0, [])]
    refusal(lambda: _kernel.port_p3_expression(polygons, code, 0, props, 1), ValueError,
            "property column length differs")


def plan(scale=2):
    return {"cell_of": [0, 1, 1, 2], "level": [0, 1, 2], "_flat_multiplicity": [1, 5, 5],
            "s_parent": [0, 1], "s_ref_ct": [1, 3], "a_parent": [0], "a_ref_ct": [2],
            "a_cols": [2], "a_rows": [2], "ct_mag": [1., scale, 1., 1.], "top": 0}


def weighted_totals(rings, owner, p):
    weights = [0.] * len(p["level"])
    weights[p["top"]] = 1.
    for depth in range(max(p["level"])+1):
        singles = [(s, r, 1) for s, r in zip(p["s_parent"], p["s_ref_ct"])]
        arrays = [(s, r, c*n) for s, r, c, n in zip(p["a_parent"], p["a_ref_ct"], p["a_cols"], p["a_rows"])]
        for parent, ref, copies in singles+arrays:
            if p["level"][parent] == depth:
                weights[p["cell_of"][ref]] += weights[parent] * p["ct_mag"][ref]**2 * copies
    cells = [p["cell_of"][v] for v in owner]
    areas = [abs(sum(x*yy-xx*y for (x, y), (xx, yy) in zip(r, r[1:]+r[:1]))) for r in rings]
    return sum(p["_flat_multiplicity"][c] for c in cells), round(sum(weights[c]*a for c, a in zip(cells, areas)))


@pytest.mark.parametrize("n", [0, 1, 5])
@pytest.mark.parametrize("mag", [1.5, 2.])
def test_weighted_totals_reduce_projected_copies(n, mag):
    rings = [[(i*8, 0), (i*8+3, 0), (i*8, 1)] for i in range(n)]
    owners = np.array([3, 2, 1, 3, 0][:n], np.int32)
    p = plan(mag)
    got = _kernel.port_p3_weighted_totals(region(rings), owners, p)
    assert all(type(v) is int for v in got)
    assert got == weighted_totals(rings, owners, p)


def test_weight_plan_admission_order():
    polygons = region([box(0, 0, 9, 9)])
    p = plan()
    del p["s_parent"], p["ct_mag"]
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, ["x"], p), KeyError, "'s_parent'")
    p = plan()
    p["level"] = []
    p["top"] = 99
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, [99, 99], p),
            ValueError, "multiplicity totals: mismatched columns")


@pytest.mark.parametrize("n", [0, 1, 3])
@pytest.mark.parametrize("lo,hi,negate", [(1, 2**63-1, False), (2, 2, False), (0, 1, True)])
def test_polygon_edge_contact_counts(n, lo, hi, negate):
    bounds = [(0, 0, 6, 6), (20, 0, 26, 6), (40, 2, 48, 8)][:n]
    # Horizontal segments cross the entire polygon or just touch its left side.
    lines = np.array([[-1, 2, 8, 2], [-1, 2, 8, 2], [17, 3, 20, 3], [47, 11, 49, 11]], np.int32)
    counts = [sum(y0 <= y <= y1 and a <= x1 and b >= x0 for a, y, b, _ in lines)
              for x0, y0, x1, y1 in bounds]
    expected = [r for r, count in enumerate(counts) if (lo <= count <= hi) != negate]
    poly, edges = region([box(*b) for b in bounds]), _kernel.Edges.from_rows(1, lines)
    assert_rows(_kernel.port_p3_region_edge_relation(poly, edges, lo, hi, negate), expected)


def rectangle_payload(bounds, target, values, words, nets):
    """Gather first nets and present property maxima for each output rectangle."""
    number, text, net = [], [], []
    for left, bottom, right, top in target:
        rows = [i for i, (x0, y0, x1, y1) in enumerate(bounds)
                if left <= x0 <= x1 <= right and bottom <= y0 <= y1 <= top]
        number.append(max((values[i] for i in rows if not np.isnan(values[i])), default=np.nan))
        text.append(max((words[i] for i in rows if words[i] is not None), default=None))
        net.append(nets[rows[0]])
    return number, text, net


@pytest.mark.parametrize("n", [0, 1, 5])
@pytest.mark.parametrize("with_props,with_nets", [(True, True), (False, False), (False, True), (True, False)])
def test_payload_map_order_and_missing(n, with_props, with_nets):
    bounds = [(20, 0, 24, 4), (0, 0, 4, 4), (2, 0, 8, 4), (20, 0, 24, 4), (81, 8, 88, 12)][:n]
    targets = [] if not n else [bounds[0]] if n == 1 else [bounds[-1], (0, 0, 8, 4), bounds[0]]
    source, merged = region([box(*b) for b in bounds]), region([box(*b) for b in targets])
    values = np.array([np.nan, 7., 5., 9., np.nan][:n])
    words = np.array(["α", None, "z", "β", None][:n], object)
    nets = np.array([14, 6, 5, 22, 14][:n], np.int32)
    props = Props(n)
    props.put("v", values)
    props.put("t", words)
    number, text, first = rectangle_payload(bounds, targets, values, words, nets)
    got, result = _kernel.port_p3_payload_map(source, merged, props if with_props else None, nets if with_nets else None)
    if with_props:
        assert type(got) is type(props)
        assert got.column("v").dtype == np.float64 and got.column("t").dtype == object
        np.testing.assert_array_equal(got.column("v"), number)
        np.testing.assert_array_equal(got.column("t"), np.array(text, object))
    else:
        assert got is None
    if with_nets:
        assert result.dtype == nets.dtype
        np.testing.assert_array_equal(result, np.array(first, dtype=nets.dtype))
    else:
        assert result is None


def test_payload_map_refuses_source_attribution_before_net_gather():
    polygons = region([box(0, 0, 6, 6)])
    refusal(lambda: _kernel.port_p3_payload_map(polygons, polygons, Props(2), []), NotImplementedError,
            "merged payloads require placed source attribution")


def containment(bounds, frames, pids, subject_rows, negate):
    def covered(x, y, frame):
        return any(f == frame and p >= subject_rows and a <= x < c and b <= y < d
                   for (a, b, c, d), f, p in zip(bounds, frames, pids))

    copies = [i for i, p in enumerate(pids) if p < subject_rows]
    passing = []
    for j, i in enumerate(copies):
        a, b, c, d = bounds[i]
        hit = all(covered(x, y, frames[i]) for x in range(a, c) for y in range(b, d))
        if hit != negate:
            passing.append(j)
    return copies, passing


@pytest.mark.parametrize("n", [0, 1, 10])
@pytest.mark.parametrize("negate", [False, True])
def test_deep_inside_frame_union_with_a_hole(n, negate):
    # Four argument bars meet to enclose a hole. A crossbar subject spans their seam.
    bounds = [(1, 1, 2, 4), (0, 0, 3, 15), (1, 1, 6, 2), (0, 0, 15, 3), (6, 5, 8, 9),
              (12, 0, 15, 15), (1, 1, 2, 4), (0, 12, 15, 15), (1, 1, 2, 4), (1, 3, 7, 4)][:n]
    frames = [3, 3, 3, 3, 3, 3, 17, 3, 3, 3][:n]
    ids = [0, 5, 1, 6, 2, 7, 0, 8, 0, 3][:n]
    x, y, sizes = columns([box(*b) for b in bounds])
    expect = containment(bounds, frames, ids, 5, negate)
    copies, passing = _kernel.port_p3_deep_inside(x, y.astype(np.int64), sizes, frames, ids, 5, negate)
    assert_rows(copies, expect[0])
    assert_rows(passing, expect[1])


@pytest.mark.parametrize("x,y,sizes,frames,pids,message", [
    ([0], [], [-1], [], [-1], "deep inside: column lengths disagree"),
    ([], [], [4], [1], [-1], "deep inside: ring sizes do not tile the vertex columns"),
    ([], [], [0], [1], [-1], "deep inside: a copy without a stored row")])
def test_inside_error_priority(x, y, sizes, frames, pids, message):
    refusal(lambda: _kernel.port_p3_deep_inside(x, y, sizes, frames, pids, 1), ValueError, message)


def test_commands_on_read_columns_and_public_pairs(tmp_path):
    layout = _open(tmp_path)
    layer = layout.read_layer(1, 0)
    x, y, sizes = layer.x, layer.y, layer.sizes
    starts = np.cumsum(np.r_[0, sizes[:-1]], dtype=np.int64)
    handles = [layout._column_token(1, 0, name) for name in ("x", "y", "sizes")]
    expected = raw_area(x, y, sizes, starts, True)
    assert _kernel.port_p3_raw_area(*handles, starts) == expected
    polygons = [box(1, 1, 3, 4), box(8, 2, 11, 5)]
    plan = {"cell_of": [0, 1, 2], "level": [0, 1, 1], "_flat_multiplicity": [1, 1, 1],
            "s_parent": [0, 0], "s_ref_ct": [1, 2], "a_parent": [], "a_ref_ct": [],
            "a_cols": [], "a_rows": [], "ct_mag": sizes.tolist(), "top": 0}
    assert len(sizes) == 3
    weighted = weighted_totals(polygons, [2, 1], plan)
    assert _kernel.port_p3_weighted_totals(region(polygons), [2, 1], dict(plan, ct_mag=handles[2])) == weighted
    raw = np.array(PAIR, np.int32)
    public = Layer.from_edge_pairs(layer, EdgePairArray(*raw.T))
    exact = 5 / layer._dbu()
    assert_rows(public.with_length(exact, both=True).index_ref, lengths(raw, 5, 5, True, False, True))
    layout._forget(1, 0, "polygon")
    refusal(lambda: _kernel.port_p3_raw_area(*handles, [[-1]]), RuntimeError, STALE)


def test_weight_fields_are_converted_before_fetching_the_next_one():
    polygons = region([box(0, 0, 2, 4)])

    class Values:
        def __iter__(self):
            raise ValueError("bad hierarchy column")

    p = plan()
    del p["level"], p["top"]
    p["cell_of"] = Values()
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, [], p), ValueError, "bad hierarchy column")
    p = plan()
    del p["top"]
    p["ct_mag"] = Values()
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, [], p), ValueError, "bad hierarchy column")


def test_weight_native_index_errors():
    polygons = region([box(0, 0, 2, 4)])
    p = plan()
    message = "vector::_M_range_check: __n (which is 88) >= this->size() (which is 4)"
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, [88], p), IndexError, message)
    p["s_ref_ct"][0] = 88
    refusal(lambda: _kernel.port_p3_weighted_totals(polygons, [99], p), IndexError, message)
