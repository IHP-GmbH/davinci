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
"""Row measurement, stable selection and window exports of the P4 bindings."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, expressions
from davinci.arrays import EdgePairArray
from davinci.settings import settings
from test_py2cpp_full_cy46 import assert_result, run_program, vm_output, vm_value


@pytest.fixture(autouse=True)
def cpu_route():
    old = settings.device
    settings.device = "cpu"
    try:
        yield
    finally:
        settings.device = old


def layer(x, y, sizes, offsets, dbu):
    return SimpleNamespace(_host_row_vertices=lambda: (x, y, sizes, offsets), _dbu=lambda: dbu)


def measure(x, y, sizes, offsets, dbu, key):
    out = []
    for n, off in zip(sizes, offsets):
        points = [(int(x[j]), int(y[j])) for j in range(off, off + n)]
        edges = list(zip(points, points[1:] + points[:1]))
        if not n or key == "holes":
            out.append(0)
        elif key == "area":
            out.append(abs(sum(a*d - b*c for (a, b), (c, d) in edges)) / (2*dbu**2))
        elif key == "perimeter":
            out.append(round(sum(np.hypot(c-a, d-b) for (a, b), (c, d) in edges)) / dbu)
        else:
            coords = [p[int(key == "bbox.height")] for p in points]
            out.append((max(coords) - min(coords)) / dbu)
    return np.array(out, dtype=np.float64)


def ring_boxes(x, y, sizes):
    boxes, off = [], 0
    for n in sizes:
        xs, ys = x[off:off+n], y[off:off+n]
        boxes.append((min(xs), min(ys), max(xs), max(ys)) if n else (0, 0, 0, 0))
        off += n
    return np.array(boxes, np.int64).reshape(-1, 4)


def edge_boxes(rows, reach, sloped):
    result = []
    for x, y, u, v in np.asarray(rows, np.int64):
        r = reach if x == u or y == v else sloped
        result.append((min(x, u)-r, min(y, v)-r, max(x, u)+r, max(y, v)+r))
    return np.array(result, np.int64).reshape(-1, 4)


@pytest.mark.parametrize("key", ["area", "perimeter", "holes", "bbox.width", "bbox.height"])
@pytest.mark.parametrize("shift,kind", [(2**31-8, "i4"), (-2**34, "i8")])
def test_measure_gapped_and_duplicate_rows(key, shift, kind):
    x = np.array([1, 0, 4, 0], kind) + shift
    y = np.array([0, 0, 0, 3], np.int64)
    sizes = np.array([3, 0, 3], np.uint32)
    offsets = np.array([1, 0, 1], np.int64)
    ref = measure(x, y, sizes, offsets, 2, key)
    obj = layer(x, y, sizes, offsets, 2)
    assert_result(_kernel.port_p4_measure(obj, key), ref)
    pinned = _kernel.port_p4_measure(obj, key, _native=True)
    assert_result(run_program("v", expressions.Context(3, {"v": pinned})), ref)


@pytest.mark.parametrize("sizes", [[], [1], [4, 0, 4]])
def test_ring_and_edge_boxes(sizes):
    xs = np.resize(np.array([-2**31, 0, 0, -2**31], np.int32), sum(sizes))
    ys = np.resize(np.array([0, 1, 0, 1], np.int64), sum(sizes))
    assert_result(_kernel.port_p4_ring_boxes(xs, ys, sizes), ring_boxes(xs, ys, sizes))
    pairs = np.column_stack((xs, ys, xs[::-1], ys[::-1]))
    edges = _kernel.Edges.from_rows(0, pairs)
    assert_result(_kernel.port_p4_edge_windows_rows(edges, 7), edge_boxes(pairs, 7, 7))


@pytest.mark.parametrize("shift", [0, 2**33])
def test_sloped_region_windows(shift):
    x = np.array([0, 0, 4, 8], np.int64) + shift
    y = np.array([0, 4, 6, 0], np.int64)
    region = _kernel.Region.from_rings(0, x, y, np.array([4]), merge=False)
    rows, _ = region.kernel_edges()
    expected = edge_boxes(rows, 2, 9)
    assert_result(_kernel.port_p4_edge_windows(region, 2, 9), expected)
    handle = _kernel.port_p4_edge_windows(region, 2, 9, _native=True)
    assert_result(handle.export().reshape(-1, 4), expected)


@pytest.mark.parametrize("bits", [[], [0], [1], [0, 2, 2, 0, 0]])
def test_kept_and_symmetry(bits):
    mask = np.ascontiguousarray(bits, dtype=np.uint8)
    rows = np.flatnonzero(mask == 0).astype(np.int64)
    got = _kernel.port_p4_kept(bits)
    if len(rows) == len(mask):
        assert got is None
    else:
        assert_result(got, rows)
    for flag in [True, False]:
        assert_result(_kernel.port_p4_symmetry(len(bits), flag), np.full(len(bits), flag))


def separated(gaps):
    zeros = np.zeros(len(gaps), dtype=np.int32)
    ends = zeros + 2
    return EdgePairArray(zeros, zeros, ends, zeros, ends, gaps, zeros, gaps)


@pytest.mark.parametrize("lo,hi", [(0, 1), (1, 2), (2, 3)])
def test_property_and_byte_selection(lo, hi):
    gaps = np.array([1, 2, 1, 3], np.int32)
    rows = np.flatnonzero((gaps >= lo) & (gaps < hi))
    words = np.array(["μ\0", None, "", "μ\0"], object)
    values = np.arange(8, dtype=">i2")[::2]
    ids = _kernel.facade_sequence(len(gaps), dtype="uint32", increment=True, _native=True)
    result = _kernel.port_p4_distance_filter(separated(gaps), lo, hi, False, values,
                                             {"t": words, "n": values, "ids": ids})
    assert_result(result[2], values[rows])
    assert_result(result[3]["n"], values[rows])
    assert_result(result[3]["ids"], rows.astype(np.uint32))
    assert_result(result[3]["t"], vm_output(vm_value(words)[rows], scalar=False))


def test_program_publication_and_runtime_error_order():
    values = np.array([4, 2, 4], np.int32)
    ctx = expressions.Context(3, variables={"a": values})
    result = run_program("var b = a + 1; skip(a == 2); put('n', b)", ctx)
    assert_result(result, values.astype(float) + 1)
    assert_result(ctx.locals["b"], result.copy())
    assert_result(ctx.written["n"], result.copy())
    result[0] = -3
    assert ctx.written["n"][0] == 5
    np.testing.assert_equal(ctx.skipped, values == 2)
    with pytest.raises(ValueError) as err:
        run_program("put('other', 9); missing; unknown", ctx)
    assert str(err.value) == "'missing' is not a variable, a property or anything this expression language provides"
    assert "other" not in ctx.written


def test_conversion_before_kernel_errors():
    readonly = np.arange(3, dtype=np.int64)
    readonly.setflags(write=False)
    with pytest.raises(ValueError) as err:
        _kernel.port_p4_measure(layer(readonly, [], [], [], 0), "unknown")
    assert type(err.value) is ValueError and str(err.value) == "buffer source array is read-only"
    with pytest.raises(ValueError) as err:
        _kernel.port_p4_measure(layer([], [], [], [], 0), "unknown")
    assert type(err.value) is ValueError and str(err.value) == "unsupported shape measurement"
    with pytest.raises(ValueError) as err:
        _kernel.port_p4_ring_boxes([], [], [4, -1])
    assert type(err.value) is ValueError and str(err.value) == "negative ring size"


def test_selection_errors():
    source = separated(np.array([1, 1], np.int32))
    with pytest.raises(IndexError) as err:
        _kernel.port_p4_distance_filter(source, 1, 2, False, [1], {"t": [None]})
    assert type(err.value) is IndexError and str(err.value) == "selection row is out of range"
    with pytest.raises(IndexError) as err:
        _kernel.port_p4_distance_filter(source, 1, 2, False, None, {"t": [None]})
    assert type(err.value) is IndexError and str(err.value) == "property selection row is out of range"


def test_legacy_constant_columns_and_extra_operands():
    two = ("num", [7, 8])
    ctx = expressions.Context(4)
    assert_result(_kernel.port_p4_program(two, ctx), vm_value([7, 8]))
    assert_result(_kernel.port_p4_program(("bin", "+", two, ("num", 2), ("num", 9)), ctx), 9.0)
    tree = ("if", ("num", [1, 1, 0, 0]), two, ("num", -1))
    assert_result(_kernel.port_p4_program(tree, ctx), np.array([7., 8., -1., -1.]))
    tree = ("bin", "&&", ("num", [1, 1, 0, 0]), two)
    assert_result(_kernel.port_p4_program(tree, ctx), np.array([1., 1., 0., 0.]))
    with pytest.raises(ValueError) as caught:
        _kernel.port_p4_program(("bin", "+", ("name", "unknown")), ctx)
    assert str(caught.value) == "'unknown' is not a variable, a property or anything this expression language provides"
    ctx.size = -1
    with pytest.raises(RuntimeError) as expected:
        _kernel.port_p4_symmetry(-1, False)
    with pytest.raises(RuntimeError) as caught:
        _kernel.port_p4_program(("unknown",), ctx)
    assert type(caught.value) is type(expected.value) and str(caught.value) == str(expected.value)


def test_axis_specific_measure_and_empty_pointer_cell():
    obj = layer(np.array([1, 2**31-1], np.int32), [], [2], [], 1)
    assert_result(_kernel.port_p4_measure(obj, "bbox.width"), np.array([float(2**31-2)]))
    assert_result(_kernel.port_p4_ring_boxes([], [], [1]), np.zeros((1, 4), np.int64))


@pytest.mark.parametrize("op,reason", [
    (lambda: _kernel.port_p4_ring_boxes([0], [0], [2]), "ring vertex out of range"),
    (lambda: _kernel.port_p4_measure(layer([0], [0], [2], [0], 1), "area"),
     "shape measurement vertex out of range"),
    (lambda: _kernel.port_p4_measure(layer([], [], [0, 0], [], 1), "area"),
     "shape measurement row out of range"),
])
def test_short_physical_streams(op, reason):
    with pytest.raises(IndexError) as caught:
        op()
    assert type(caught.value) is IndexError and str(caught.value) == reason
