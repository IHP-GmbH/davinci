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
"""CPU reference contracts for machine settings, router operations and window proofs."""

import json

import numpy as np
import pytest

from davinci import _kernel


OPS = ("arg_sort", "connected_components", "dense_gemm", "exclusive_scan", "orientation_signs",
       "reduce", "segmented_sum", "sort_keys", "window_sum_2d")
CPU_OPTIONS = dict(gpu="off", max_threads=1, blas_libraries=[], graphblas_libraries=[])
MIN32, MAX32 = -(1 << 31), (1 << 31) - 1
MIN64, MAX64 = -(1 << 63), (1 << 63) - 1


@pytest.fixture(scope="module")
def profile():
    """Keep host resource limits and give all selectors the same empty device inventory."""
    host = _kernel.machine_probe(accelerators=False, calibrate=False, cache_mode="skip")[0]
    data = json.loads(host)
    data["devices"] = []
    return json.dumps(data)


def _cached_router(profile, path, copies=1):
    """Load deterministic calibrated CPU costs through the normal router constructor."""
    costs = [dict(op=op, backend="cpu", device_key="host", measured=True, exact=True,
                  fixed_s=0.125, per_item_s=0.015625, small_items=8, large_items=16,
                  small_s=0.25, large_s=0.375, note="") for op in OPS] * copies
    path.write_text(json.dumps(costs), encoding="utf-8")
    return _kernel.machine_math_router(profile, cache_path=path, **CPU_OPTIONS)


@pytest.fixture(scope="module")
def router(profile, tmp_path_factory):
    """A CPU-only router with a reproducible form registry."""
    return _cached_router(profile, tmp_path_factory.mktemp("forms") / "costs.json")


def _same(call, reference):
    """Compare exact exceptions or a routed result including its public dtype and route."""
    try:
        expected, route = reference()
    except Exception as expected_error:
        with pytest.raises(type(expected_error)) as caught:
            call()
        assert type(caught.value) is type(expected_error)
        assert str(caught.value) == str(expected_error)
        return
    result = call()
    assert type(result) is tuple and len(result) == 2
    actual, backend = result
    assert type(backend) is type(route) and backend == route
    assert type(actual) is type(expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.flags.writeable
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _input(value, dtype, dimensions):
    """Reproduce contiguous conversion and the binding's typed memoryview rank check."""
    array = np.ascontiguousarray(value, dtype=dtype)
    if array.ndim != dimensions:
        raise ValueError(f"Buffer has wrong number of dimensions (expected {dimensions}, got {array.ndim})")
    return array


def _sort(keys):
    array = np.array(keys, dtype=np.int64, copy=True).reshape(-1)
    return np.sort(array), "cpu" if array.size else ""


def _scan(values):
    array = _input(values, np.int64, 1)
    scanned = np.zeros(len(array), np.int64)
    scanned[1:] = np.cumsum(array[:-1], dtype=np.int64)
    return scanned, "cpu" if array.size else ""


def _reduce(values, kind):
    array = _input(values, np.int64, 1)
    op = ("sum", "min", "max").index(kind)
    reducers = (lambda: array.sum(dtype=np.int64), lambda: array.min(initial=MAX64),
                lambda: array.max(initial=MIN64))
    return int(reducers[op]()), "cpu"


def _dispatch(array, work, backend):
    name = str(backend).encode().decode() if backend is not None else ""
    if not work:
        return array, name
    if backend is not None and name != "cpu":
        return None, "no backend " + name
    return array, "cpu"


def _segmented(starts, columns, values, backend=None):
    offsets = _input(starts, np.int64, 1)
    ids = _input(columns, np.uint32, 1)
    x = _input(values, np.int64, 1)
    if not offsets.size or offsets[0] != 0 or offsets[-1] != len(ids):
        raise ValueError("row_start must run from 0 to len(column)")
    if ids.size and ids.max() >= len(x):
        raise ValueError("a column indexes past x")
    if backend is not None:
        backend = str(backend).encode().decode()
    if np.any(np.diff(offsets) < 0) and backend is not None:
        return None, "invalid segmented_sum shape"
    totals = [x[ids[a:b]].sum(dtype=np.int64) for a, b in zip(offsets[:-1], offsets[1:])]
    return _dispatch(np.asarray(totals, np.int64), len(totals), backend)


def _components(vertices, pairs, backend=None):
    edges = np.ascontiguousarray(pairs, dtype=np.uint32).reshape(-1)
    n = int(vertices)
    if edges.size % 2 or (edges.size and int(edges.max()) >= n):
        raise ValueError("pairs must be (k, 2) vertex numbers below `vertices`")
    labels = np.arange(n, dtype=np.uint32) if n >= 0 else np.zeros(n, dtype=np.uint32)
    if backend is not None:
        backend = str(backend).encode().decode()
    for u, v in edges.reshape(-1, 2):
        left, right = labels[u], labels[v]
        labels[labels == max(left, right)] = min(left, right)
    return _dispatch(labels, n, backend)


def _window_args(grid, window, step):
    array = _input(grid, np.int64, 2)
    return array, (int(window[0]), int(window[1])), (int(step[0]), int(step[1]))


def _sums(grid, window, step):
    height, width = window
    ys = range(0, grid.shape[0] - height + 1, step[0])
    xs = range(0, grid.shape[1] - width + 1, step[1])
    vals = [grid[y:y + height, x:x + width].sum(dtype=np.int64) for y in ys for x in xs]
    return np.array(vals, np.int64).reshape(len(ys), len(xs))


def _windows(grid, window, step):
    array, window, step = _window_args(grid, window, step)
    if min(*window, *step) < 1:
        raise ValueError("windows and steps must be positive")
    result = _sums(array, window, step)
    return result, "cpu" if result.size else ""


def _proof(grid, window, step):
    array, window, step = _window_args(grid, window, step)
    if not array.size:
        return True, True
    if min(*window, *step) < 1 or array.min() < 0:
        return False, False
    area = window[0] * window[1]
    fp = (array.max() <= 2048 and area * 2048 <= MAX64
          and _sums(array, window, step).max(initial=0) <= 2048)
    return bool(fp), bool(array.max() <= 127 and area * 127 < MAX32)


def _signs(segments, points):
    lines = np.ascontiguousarray(segments, dtype=np.int32).reshape(-1, 4)
    vertices = np.ascontiguousarray(points, dtype=np.int32).reshape(-1, 2)
    if len(lines) != len(vertices):
        raise ValueError("one point per segment")
    signs = []
    for (ax, ay, bx, by), (px, py) in zip(lines.tolist(), vertices.tolist()):
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        signs.append((cross > 0) - (cross < 0))
    return np.array(signs, np.int8), "cpu" if signs else ""


def _order(keys, wide):
    if isinstance(keys, np.ndarray) and keys.ndim == 2:
        columns = list(np.ascontiguousarray(keys, dtype=np.int64).T)
    else:
        columns = []
        for key in keys:
            array = np.ascontiguousarray(key, dtype=np.int64).reshape(-1)
            if columns and len(array) != len(columns[0]):
                raise ValueError("key columns differ in length")
            columns.append(array)
    if not columns:
        raise ValueError("at least one key column")
    dtype = np.int64 if wide else np.uint32
    if len(columns[0]) and len(columns) > 8:
        raise ValueError("invalid arg_sort shape")
    ordered = sorted(range(len(columns[0])), key=lambda i: tuple(col[i] for col in columns))
    return np.array(ordered, dtype), "cpu" if ordered else ""


def _gemm(a, b, backend=None):
    left = _input(a, np.float64, 2)
    right = _input(b, np.float64, 2)
    if left.shape[1] != right.shape[0]:
        raise ValueError("inner dimensions differ")
    if not left.size or not right.size:
        return _dispatch(np.zeros((len(left), right.shape[1])), False, backend)
    if backend is not None:
        backend = str(backend).encode().decode()
    entries = np.concatenate([left.ravel(), right.ravel()])
    exact = (np.isfinite(entries).all() and (entries == np.trunc(entries)).all()
             and np.abs(entries).max() < 2**53
             and int(np.abs(left).max()) * int(np.abs(right).max()) * left.shape[1] < 2**53)
    if not exact:
        return None, "the product is not provably exact" if backend is not None else ""
    return _dispatch(left @ right, True, backend)


@pytest.mark.parametrize("values", [[], 12, [2, 2, -3, MIN32, MAX32], [MAX64, MAX64, 1, MIN64],
                                    np.arange(13, dtype=">i4")[::-2], [[3, 1], [3, -2]], ["bad"]])
def test_sort_scan_reduce(router, values):
    _same(lambda: router.sort_keys(values), lambda: _sort(values))
    _same(lambda: router.exclusive_scan(values), lambda: _scan(values))
    for kind in ("sum", "min", "max", "unknown"):
        _same(lambda: router.reduce(values, kind), lambda: _reduce(values, kind))


def test_result_ownership(router):
    """Two live answers stay writable and independent of the inputs and each other."""
    source = np.array([3, 2, 1], np.int64)
    source.setflags(write=False)
    first, _ = router.sort_keys(source)
    second, _ = router.sort_keys(source)
    first[0] = 99
    np.testing.assert_array_equal(source, [3, 2, 1])
    np.testing.assert_array_equal(second, [1, 2, 3])
    del source, first
    assert second[1] == 2


def _unaligned(values, dtype):
    array = np.array(values, dtype=dtype)
    result = np.ndarray(array.shape, dtype, buffer=bytearray(array.nbytes + 1), offset=1)
    result[:] = array
    result.setflags(write=False)
    assert result.flags.c_contiguous and not result.flags.aligned
    return result


def test_writable_slices_outlive_router_and_unaligned_inputs(profile):
    router = _kernel.machine_math_router(profile, calibrate=False, **CPU_OPTIONS)
    values = _unaligned([MAX64, MAX64, 5, -2], np.int64)
    a = _unaligned([[1, -2], [3, 4]], np.float64)
    b = _unaligned([[7, 1], [-2, 5]], np.float64)
    scanned, scan_route = router.exclusive_scan(values)
    matrix, matrix_route = router.dense_gemm(a, b)
    assert (scan_route, matrix_route) == ("cpu", "cpu")
    scan_slice, matrix_slice = scanned[1::2], matrix[::-1, 1:]
    want_scan = _scan(values)[0][1::2]
    want_matrix = _gemm(a, b)[0][::-1, 1:]
    del scanned, matrix, router, values, a, b
    np.testing.assert_array_equal(scan_slice, want_scan)
    np.testing.assert_array_equal(matrix_slice, want_matrix)
    scan_slice[0] = 13
    matrix_slice[0, 0] = 7
    assert scan_slice[0] == 13 and matrix_slice[0, 0] == 7


def test_unaligned_matrix_sees_later_argument_conversion(router):
    def issue(run):
        a = _unaligned([[1]], np.float64)
        a.setflags(write=True)

        class Right:
            def __array__(self, dtype=None, copy=None):
                a[0, 0] = 7
                return np.array([[2]], dtype=dtype)

        return run(a, Right())

    _same(lambda: issue(router.dense_gemm), lambda: issue(_gemm))


@pytest.mark.parametrize("table", [False, True])
def test_unaligned_keys_see_width_conversion(router, table):
    def issue(run):
        keys = _unaligned([[3], [2], [1]], np.int64)
        keys.setflags(write=True)

        class Width:
            def __bool__(self):
                keys[0, 0] = -1
                return True

        return run(keys if table else [keys[:, 0]], Width())

    _same(lambda: issue(router.arg_sort), lambda: issue(_order))


@pytest.mark.parametrize("backend", [None, "cpu", "missing", 0])
@pytest.mark.parametrize("inputs", [
    ([0], [], []), ([0, 0], [], []), ([0, 1], [0], [MIN32]),
    (np.array([0, 0, 3, 3, 4], np.int32), np.array([1, 0, 1, 0], np.uint16), [1, MAX64]),
    ([0, 2], np.array([True, False]), [9, 4]), ([0, 2], ["1", "0"], [MIN32, 2]),
    ([0, 2], np.array([1.5, 0.75]), [8, 9]), ([1], ["bad column"], ["bad value"]),
    ([], [MAX32], []), ([0, 1], [2**32 - 1], [5]), ([0, 2], [99], []),
    ([[0]], [[0]], [["bad"]]), ([5], [[0]], [["bad"]]), ([99], [0], np.ones((1, 2))),
])
def test_segmented_sum(router, inputs, backend):
    _same(lambda: router.segmented_sum(*inputs, backend=backend), lambda: _segmented(*inputs, backend))


def test_pinned_invalid_offsets(router):
    inputs = ([0, 2, 1], [0], [42], "missing")
    _same(lambda: router.segmented_sum(*inputs), lambda: _segmented(*inputs))


@pytest.mark.parametrize("backend", [None, "cpu", "missing", 0])
@pytest.mark.parametrize("vertices,pairs", [
    (0, []), ("1", []), (6, [[3, 4], [1, 3], [3, 1], [1, 1]]),
    (3, np.array([2, 0], np.int64)[::-1]), (1, [0]), (1, [[0, MAX32]]), (-1, []),
    (-1, [0, 0]), ("bad", [1]), ("bad vertex count", ["bad edge", "0"]),
    (2, ["1", "0"]), (2, [True, False]), (2, [1.5, 0.75]), (0, np.array([], dtype=np.uint16)),
])
def test_components(router, vertices, pairs, backend):
    _same(lambda: router.connected_components(vertices, pairs, backend),
          lambda: _components(vertices, pairs, backend))


@pytest.mark.parametrize("method,reference", [("connected_components", _components), ("segmented_sum", _segmented)])
def test_graph_observes_valid_index_edits_during_pin(router, method, reference):
    def issue(run):
        edges = np.array([0, 0], dtype=np.uint32)
        offsets = np.array([0, 1, 2], dtype=np.int64)

        class Pin:
            def __str__(self):
                edges[1] = 1
                offsets[1] = 0
                return "cpu"

        if method == "connected_components":
            return run(2, edges, Pin())
        return run(offsets, edges, [4, 9], Pin())

    _same(lambda: issue(getattr(router, method)), lambda: issue(reference))


def test_wide_graph_ids_keep_checked_refusal(router):
    """A wide ID that wraps onto a valid vertex or column still fails admission."""
    wide = np.array([2**32], dtype=np.int64)
    for call, text in [
        (lambda: router.segmented_sum([0, 1], wide, [9]), "a column indexes past x"),
        (lambda: router.segmented_sum([1], wide, [9]), "row_start must run from 0 to len(column)"),
        (lambda: router.connected_components(1, np.repeat(wide, 2)),
         "pairs must be (k, 2) vertex numbers below `vertices`"),
        (lambda: router.connected_components(2**32, []), "invalid connected_components shape"),
    ]:
        with pytest.raises(ValueError) as caught:
            call()
        assert type(caught.value) is ValueError and str(caught.value) == text


@pytest.mark.parametrize("grid,window,step", [
    (np.empty((0, 3)), (1, 2), (1, 1)), (np.empty((2, 0)), (-1, 0), (0, 0)),
    ([[5]], (1, 1), (1, 1)), ([[MAX64, 1], [3, 2]], (1, 2), (2, 2)),
    (np.arange(40, dtype=np.int16).reshape(5, 8)[::-1, ::2], (2, 2), (2, 3)),
    ([[1000, 1024, 25]], (1, 3), (1, 1)), ([[128]], (5, 1), (1, 2)),
    ([[2048]], (1, 1), (1, 1)), ([[2049]], (3, 1), (1, 1)), ([[-1]], (5, 1), (1, 1)),
    ([[1]], (5000, 5000), (1, 1)), ([[1]], (1 << 30, 1 << 30), (1, 1)),
    ([[1]], (0, 3), (0, 0)), ([[1]], (-1,), (0,)), ([[1]], (0, 1), ("bad",)),
    ([], (0,), (0,)), (np.empty((0, 0)), (1, 1), (1,)),
])
def test_window_sum_and_proofs(router, grid, window, step):
    _same(lambda: router.window_sum_2d(grid, window, step), lambda: _windows(grid, window, step))
    _same(lambda: _kernel.npu_window_sum_exact(grid, window, step), lambda: _proof(grid, window, step))


@pytest.mark.parametrize("segments,points", [
    ([], []), ([[0, 0, 2, 2]], [1, 1]),
    (np.array([[MIN32, MIN32, MAX32, MAX32]] * 3, np.int64),
     [[MAX32, MIN32], [MIN32, MAX32], [0, 0]]), ([0] * 4, []), ([0], ["second"]), ([0] * 4, [1]),
])
def test_orientation_signs(router, segments, points):
    _same(lambda: router.orientation_signs(segments, points), lambda: _signs(segments, points))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("keys", [
    [], [[]], [[1]], [[MIN32, 2, 2, 2], [MAX32, 3, 1, 3]], np.empty((2, 0)),
    np.empty((0, 9)), np.ones((1, 9)), np.array([[2, MIN64], [2, MAX64], [-1, 0]])[::-1],
    [np.arange(6, dtype=np.uint32)[::-1], np.ones((2, 3), np.int8)],
    np.array([2, 1, 0], np.int16), [[1], [2, 3], ["bad"]], [["bad"], []],
])
def test_arg_sort(router, keys, wide):
    _same(lambda: router.arg_sort(keys, wide), lambda: _order(keys, wide))


def test_arg_sort_iterator_failure_order(router):
    def columns():
        yield [0, 1]
        yield [1]
        raise LookupError("next key requested too soon")

    _same(lambda: router.arg_sort(columns()), lambda: _order(columns(), False))


@pytest.mark.parametrize("backend", [None, "cpu", "missing"])
@pytest.mark.parametrize("a,b", [
    (np.empty((0, 3)), np.ones((3, 2))), (np.empty((3, 0)), np.empty((0, 2))),
    (np.ones((3, 1)), np.empty((1, 0))), ([[42]], [[-1]]),
    (np.arange(12, dtype=np.int32).reshape(4, 3)[::-1], np.arange(6).reshape(3, 2)),
    ([[2**27]], [[2**26]]), ([[2**53]], [[0]]), ([[0.25]], [[3]]), ([[np.nan]], [[1]]),
    ([[42, 0]], [[2]]), ([0], ["second"]), ([[42]], [0]),
])
def test_dense_product(router, a, b, backend):
    _same(lambda: router.dense_gemm(a, b, backend), lambda: _gemm(a, b, backend))


def _forms(enabled, copies=1):
    lane_note = "lane calibration requires a budget-bound physical identity and API view" if enabled else ""
    lane = dict(measured=False, exact=False, device="", note=lane_note, small_edges=0, large_edges=0,
                cpu_small_s=0, cpu_large_s=0, lane_small_s=0, lane_large_s=0, small_rows=0, large_rows=0)
    host = dict(op="", name="cpu", api="host", backend="cpu", device_key="host", device_index=-1,
                exact=True, measured=True, fixed_s=0.125, per_work_s=0.015625, min_work=0,
                device_bytes_per_work=0, work_unit="items", note="")
    forms = [dict(host, op="math." + op) for op in OPS] * copies
    for op in ("space", "isolated"):
        cpu = dict(host, op=op, measured=False, fixed_s=0, per_work_s=0, work_unit="edges",
                   note="not calibrated (the lane's calibration did not run)")
        device = dict(cpu, name="opencl.lane", api="opencl", backend="", device_key="", exact=False,
                      device_bytes_per_work=150, note=lane_note)
        forms.extend([cpu, device])
    return "[\n  " + ",\n  ".join(map(json.dumps, forms)) + "\n]\n", json.dumps(lane) + "\n"


@pytest.mark.parametrize("enabled", [False, True])
def test_forms(router, enabled):
    _same(lambda: router.forms(lane=enabled, allow_cpu_lane=True, scale="0.125"), lambda: _forms(enabled))


class _BadOption:
    def __init__(self, name):
        self.name = name

    def __bool__(self):
        raise LookupError(self.name)

    def __float__(self):
        raise LookupError(self.name)

    def __str__(self):
        raise LookupError(self.name)


@pytest.mark.parametrize("method,reference,inputs", [
    ("segmented_sum", _segmented, ([1], [0], [])),
    ("segmented_sum", _segmented, ([0], [], [])),
    ("connected_components", _components, (-1, [])),
    ("connected_components", _components, (0, [])),
    ("dense_gemm", _gemm, ([[1, 2]], [[1]])),
    ("dense_gemm", _gemm, ([[0.5]], [[1]])),
])
def test_backend_coercion_order(router, method, reference, inputs):
    pin = _BadOption("backend")
    _same(lambda: getattr(router, method)(*inputs, backend=pin), lambda: reference(*inputs, backend=pin))


@pytest.mark.parametrize("rows,cols", [(2**32, 2**32), (2**30, 2**29)])
def test_dense_output_size_before_backend(router, rows, cols):
    """Zero-size inputs can request more bytes than fit in a count or in the address space."""
    left, right = np.empty((rows, 0)), np.empty((0, cols))
    pin = _BadOption("backend")
    _same(lambda: router.dense_gemm(left, right, pin), lambda: _gemm(left, right, pin))


@pytest.mark.parametrize("args", [
    (_BadOption("lane"), _BadOption("allow"), _BadOption("scale")),
    (_BadOption("lane"), _BadOption("allow"), 1), (_BadOption("lane"), False, 1),
])
def test_forms_setting_error_order(router, args):
    lane, allow, scale = args

    def reference():
        float(scale)
        bool(allow)
        return _forms(bool(lane))

    _same(lambda: router.forms(lane=lane, allow_cpu_lane=allow, scale=scale), reference)


def _texts(values):
    return [str(value).encode().decode() for value in values or ()]


@pytest.mark.parametrize("names", [None, 0, [], ["雪"], ["x", 17, b"q", "x", "雪"], "ab",
                                   ["ok", "\ud800"], [_BadOption("item")], np.array([1, 2])])
def test_settings_text_list(profile, names):
    def actual():
        budget, _ = _kernel.machine_resources(profile, gpu="off", gpu_devices=names)
        return json.loads(budget)["warnings"], ""

    def reference():
        return ["--gpu_devices names no device: " + text for text in _texts(names)], ""

    _same(actual, reference)


def test_text_iterators_convert_before_advancing(profile):
    def options():
        yield _BadOption("first item")
        raise LookupError("next setting requested too soon")

    def actual():
        return _kernel.machine_resources(profile, gpu="off", gpu_devices=options())

    _same(actual, lambda: _texts(options()))


def test_retained_text_column(profile):
    names = ["", "雪", "A", "雪"]
    order = [3, 1, 0, 3, 2]
    reference = [_texts(names)[i] for i in order]
    held = _kernel.port_p5_take_texts(names, order, own=True)
    assert list(held) == reference
    budget, _ = _kernel.machine_resources(profile, gpu="off", gpu_devices=held)
    assert json.loads(budget)["warnings"] == ["--gpu_devices names no device: " + word for word in reference]
    assert _kernel.port_p5_take_texts(held, order) == [reference[i] for i in order]


def test_name_remap_with_temporary_text_columns():
    groups = [["A", "雪"], ["雪", "C"], ["A", "D"], ["A", "雪"]]

    def columns():
        for i, words in enumerate(groups):
            yield _kernel.port_p5_take_texts(words, [0, 1], own=True), [2 * i, 2 * i + 1]

    words = [word for group in groups for word in group]
    expected = np.array([words.index(word) for word in words], dtype=np.int64)
    actual = _kernel.port_p5_name_remap(len(words), columns(), [(None, "*")], [], "TOP", threads=1)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
