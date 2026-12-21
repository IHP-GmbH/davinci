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
"""Ring stream admission, vector readback and result allocation on the CPU."""

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
LIMIT = 1 << 60
PAIR_SHAPE = "pair_polygons: eight one-dimensional columns of one length"
I32 = np.iinfo(np.int32)


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device
    try:
        settings.device = "cpu"
        yield
    finally:
        settings.device = before


def _same(got, want):
    if want is None:
        assert got is None
    elif isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for part, expected in zip(got, want):
            _same(part, expected)
    else:
        assert isinstance(got, np.ndarray) and got.dtype == want.dtype
        assert got.flags.c_contiguous
        np.testing.assert_array_equal(got, want)


def _compare(call, oracle, *args):
    try:
        want = oracle(*args)
    except (ValueError, TypeError, OverflowError, IndexError) as exc:
        with pytest.raises(type(exc)) as caught:
            call(*args)
        assert type(caught.value) is type(exc) and str(caught.value) == str(exc)
    else:
        _same(call(*args), want)


def _stream_ref(x, y, sizes, keep=False):
    columns = []
    for name, raw in zip(("x", "y", "sizes"), (x, y, sizes)):
        col = np.asarray(raw)
        if col.ndim != 1:
            raise ValueError(f"ring stream: {name} must be 1-D, not {col.ndim}-D")
        if col.size and col.dtype.kind not in "iu":
            raise TypeError(f"ring stream: {name} must hold integers, not {col.dtype}")
        columns.append(col)
    x, y, sizes = columns
    if x.size and y.size and x.dtype != y.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    nx, ny = x.shape[0], y.shape[0]
    if nx != ny:
        raise ValueError(f"ring stream: x and y have {nx} and {ny} vertices")
    for name, col in zip(("x", "y"), (x, y)):
        if any(abs(int(v)) > LIMIT for v in col.flat):
            raise ValueError(f"ring stream: a {name} coordinate beyond +-2**60, the geometry core's range")
    sizes = np.ascontiguousarray(sizes, dtype=np.int64)
    if (sizes < 0).any():
        raise ValueError("ring stream: a ring size is negative")
    if (sizes > nx).any():
        raise ValueError(f"ring stream: a ring of {sizes.max()} vertices, the columns hold {nx}")
    total = sum(int(v) for v in sizes)
    if total != nx:
        raise ValueError(f"ring stream: sizes add up to {total} vertices, the columns hold {nx}")
    dtype = np.int32 if keep and x.dtype == y.dtype == np.int32 else np.int64
    return np.ascontiguousarray(x, dtype), np.ascontiguousarray(y, dtype), sizes


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("stream", [
    (np.empty(0, bool), [], np.empty(0, object)),
    ([2], [-3], [0, 1, 0]),
    (np.array([I32.min, I32.max], "i4"), np.array([I32.max, I32.min], "i4"), [2]),
    ([LIMIT, -LIMIT], [-LIMIT, LIMIT], np.array([1, 1], np.uint32)),
    (np.arange(8, dtype=">i8")[1::2], np.arange(8, dtype=">i8")[::-2], [2, 2]),
    (np.broadcast_to(np.int32(-1), (4,)), np.zeros(4, np.int32), [4]),
    (np.array([1], np.int16), np.array([2, 3], np.uint16), [[2]]),
    (np.array([1], np.int16), np.array([2, 3], np.uint16), [-1]),
    ([LIMIT + 1], [], [2]),
    ([LIMIT + 1], [-LIMIT - 1], [-1]),
    (np.array([2**64 - 1], ">u8"), np.zeros(1, ">u8"), [-1]),
    ([0], [LIMIT + 1], [0]),
    ([0], [0], np.array([2**64 - 1], "u8")),
    ([1, 1], [4, 4], [2**62, 2**62, -1]),
    ([1] * 4, [1] * 4, [2**62] * 4 + [4]),
    ([0, 5, 0], [0, 6, 0], [1, 1]),
    ([False], [1.0], [[1]]),
    (np.empty((0, 1)), np.empty((3, 0)), [False]),
])
def test_stream_columns_and_first_error(stream, keep):
    if keep:
        _compare(_kernel._stream, _stream_ref, *stream, True)
    else:
        _compare(_kernel.check_stream, _stream_ref, *stream)


@pytest.mark.parametrize("x", [[1.25], [1]])
def test_stream_checks_columns_before_width_option(x):
    ambiguous_width = np.array([False, True])
    _compare(_kernel._stream, _stream_ref, x, [1], [1], ambiguous_width)


def test_width_callback_observes_live_export():
    def call(stream):
        x = np.arange(4, dtype=np.int32)
        y = x.copy()

        class Width:
            def __bool__(self):
                set_header(x, dtype=np.uint32)
                set_header(y, dtype=np.uint32)
                set_header(x, shape=(2, 2))
                return True

        return stream(x, y, [4], Width())

    _same(call(_kernel._stream), call(_stream_ref))


@pytest.mark.parametrize("change", [
    "retype", "matrix", "matrix_overflow", "matrix_total", "scalar", "scalar_width", "float", "bool",
])
def test_stream_observes_prior_columns_after_array_conversion(change):
    def inputs():
        if change == "retype":
            x = np.array([1, 0, 7, 0], np.int16)

            class Y:
                def __array__(self, dtype=None, copy=None):
                    set_header(x, dtype=np.int32)
                    return np.array([2, 8], np.int32)

            return x, Y(), [2], True
        if change in ("float", "bool"):
            dtype = np.float64 if change == "float" else bool
            x = np.array([-2.5, 0, 4.5], dtype=dtype).view(np.int64 if change == "float" else np.uint8)
            y = x.copy()

            class Retype:
                def __array__(self, dtype=None, copy=None):
                    set_header(x, dtype=np.float64 if change == "float" else bool)
                    set_header(y, dtype=np.float64 if change == "float" else bool)
                    return np.array([3], np.int64)

            return x, y, Retype(), True
        scalar = change.startswith("scalar")
        x = np.arange(1 if scalar else 6, dtype=np.int64)
        y = np.ones(x.size, dtype=np.int32 if change == "scalar_width" else np.int64)
        if change == "matrix_overflow":
            x[-1] = LIMIT + 1

        class Sizes:
            def __array__(self, dtype=None, copy=None):
                if scalar:
                    set_header(x, shape=())
                else:
                    set_header(x, shape=(2, 3))
                    set_header(y, shape=(2, 3))
                return np.array([6 if change == "matrix_total" else 2], np.int64)

        return x, y, Sizes(), False

    _compare(lambda: _kernel._stream(*inputs()), lambda: _stream_ref(*inputs()))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("keep", [False, True])
def test_stream_buffer_aliases(dtype, keep):
    x = np.arange(8, dtype=dtype)
    x.setflags(write=False)
    y = np.arange(8, dtype=dtype)[::-1]
    sizes = np.array([3, 5], np.int64)
    got = _kernel._stream(x, y, sizes, keep)
    want = _stream_ref(x, y, sizes, keep)
    _same(got, want)
    for answer, expected, original in zip(got, want, (x, y, sizes)):
        assert np.shares_memory(answer, original) == np.shares_memory(expected, original)
        assert answer.flags.writeable == expected.flags.writeable


@pytest.mark.parametrize("layer_no", [1, 2])
def test_native_columns_after_detach(tmp_path, layer_no):
    outer_with_hole = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0),
                       (5, 5), (15, 5), (15, 15), (5, 15), (5, 5)]
    boundary = gds.boundary(1, 0, outer_with_hole)
    path = tmp_path / "streams.gds"
    path.write_bytes(gds.library(gds.structure("TOP", boundary * 2)))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(layer_no, 0)
    arrays = (layer.x, layer.y, layer.sizes)
    handles = tuple(layout._column_token(layer_no, 0, name) for name in ("x", "y", "sizes"))
    got = _kernel._stream(*handles, True)
    mixed = _kernel.check_stream(handles[0], arrays[1], handles[2])
    want = tuple(col.copy() for col in _stream_ref(*arrays, True))
    wide = tuple(col.copy() for col in _stream_ref(*arrays))
    points = (*handles[:2], *handles[:2])
    source = (*arrays[:2], *arrays[:2])
    _same(_kernel.pair_polygons(points, points, 1), _parallel_hulls(source, source, 1))
    if layer_no == 1:
        a = _kernel.Region.from_rings(0, *_rect(0, 100), merge=True)
        b = _kernel.Region.from_rings(1, *_rect(105, 200), merge=True)
        _same(_markers(a, b, handles[0], handles[0], True), _markers_ref(arrays[0], arrays[0], True))
    assert layout._forget(layer_no, 0, "polygon")
    with pytest.raises(RuntimeError) as exc:
        _kernel.check_stream(*handles)
    assert type(exc.value) is RuntimeError
    assert str(exc.value) == (f"layer {layer_no}/0 has been forgotten -- its arrays viewed engine memory "
                              "that is now released. Read it again to get a live layer.")
    with pytest.raises(TypeError) as early:
        _kernel.check_stream([1.25], handles[1], [[-1]])
    assert type(early.value) is TypeError and str(early.value) == "ring stream: x must hold integers, not float64"
    del exc, early, points, source, handles, arrays, layer, layout
    _same(got, want)
    _same(mixed, wide)


def _unique_ref(rows):
    table = np.ascontiguousarray(rows, dtype=np.int64)
    if table.ndim != 2 or table.shape[1] != 4:
        raise ValueError(f"unique_box_rows: rows of shape {table.shape}, not (n, 4)")
    if table.size and not table.flags.writeable:
        raise ValueError("buffer source array is read-only")
    return np.array(sorted(set(map(tuple, table))), dtype=np.int64).reshape(-1, 4)


@pytest.mark.parametrize("table", [
    np.empty((0, 4)), [[I32.min, I32.max, -1, 2**32]],
    np.array([[2, 0, -1, 9], [2, 0, -1, 3], [-2, 0, 0, 9], [2, 0, -1, 3]], np.int32)[::-1],
    np.arange(20).reshape(4, 5).T, np.zeros(4), np.ones((1, 3, 4)), [["bad", "one"]],
    np.broadcast_to(np.zeros((1, 4), np.int64), (1, 4)),
])
def test_unique_box_rows(table):
    _compare(_kernel.unique_box_rows, _unique_ref, table)


@pytest.mark.parametrize("last", [1, 2])
def test_unique_rows_own_their_compacted_table(last):
    rows = np.array([[3] * 4, [1] * 4, [last] * 4], np.int64)
    original = rows.copy()
    out = _kernel.unique_box_rows(rows)
    _same(out, _unique_ref(rows))
    assert out.flags.owndata and not np.shares_memory(out, rows)
    out.fill(-7)
    np.testing.assert_array_equal(rows, original)


def _parallel_edges(n, dtype):
    rows = np.empty((n, 8), dtype=dtype)
    x = np.arange(n) % 7 * 30
    rows[:, 0] = rows[:, 6] = x
    rows[:, 2] = rows[:, 4] = x + 10
    rows[:, 1] = rows[:, 3] = -2
    rows[:, 5] = rows[:, 7] = 5
    rows[::3] = 7
    return tuple(rows.T[:4]), tuple(rows.T[4:])


def _parallel_hulls(first, second, enlargement):
    """Reference for horizontal antiparallel segments and coincident point pairs."""
    cols = [np.ascontiguousarray(c, dtype=np.int64) for c in (*first, *second)]
    n = len(cols[0])
    if any(c.shape != (n,) for c in cols):
        raise ValueError(PAIR_SHAPE)
    cols = cols[:8]
    if any(not c.flags.writeable for c in cols):
        raise ValueError("buffer source array is read-only")
    if abs(enlargement) > 2**30 or any(any(abs(int(v)) > 2**29 for v in c) for c in cols):
        return None
    x, y, sizes, keep = [], [], [], []
    for x0, y0, x1, _, _, y1, _, _ in zip(*cols):
        if x0 == x1 and y0 == y1:
            lower, upper = sorted((y0 - enlargement, y0 + enlargement))
            left, right = sorted((x0 - enlargement, x0 + enlargement))
        else:
            lower, upper = y0 - enlargement, y1 + enlargement
            left, right = x0 - enlargement, x1 + enlargement
        keep.append(left != right and lower != upper)
        if keep[-1]:
            x.extend((left, left, right, right))
            y.extend((lower, upper, upper, lower))
            sizes.append(4)
    return tuple(np.array(col, dtype=dtype) for col, dtype in
                 ((x, np.int64), (y, np.int64), (sizes, np.int64), (keep, bool)))


@pytest.mark.parametrize("count", [0, 1, 12])
@pytest.mark.parametrize("enlarge", [-1, 0, 3, 2**30 + 1])
def test_pair_stream_and_copied_vectors(count, enlarge):
    first, second = _parallel_edges(count, np.int32)
    second = tuple(np.ascontiguousarray(c, dtype=">i8") for c in second)
    _compare(_kernel.pair_polygons, _parallel_hulls, first, second, enlarge)


def test_pair_shape_checked_before_window():
    first, second = _parallel_edges(2, np.int64)
    far = first[0] + (1 << 30)
    _compare(_kernel.pair_polygons, _parallel_hulls, (far, *first[1:]), second, 2)
    short = (*second[:-1], second[-1][:1])
    _compare(_kernel.pair_polygons, _parallel_hulls, (far, *first[1:]), short, 2**30 + 1)


def test_pair_triangle_and_readonly_input():
    # Two segments with a shared endpoint produce one three-vertex ring.
    first = tuple(np.array([value], np.int64) for value in (0, 0, 10, 0))
    second = tuple(np.array([value], np.int64) for value in (10, 0, 0, 7))
    x, y = np.array([[0, 0], [0, 7], [10, 0]], dtype=np.int64).T
    _same(_kernel.pair_polygons(first, second, 0), (x, y, _taken([3]), np.array([True])))
    first[0].setflags(write=False)
    _compare(_kernel.pair_polygons, _parallel_hulls, first, second, 0)


@pytest.mark.parametrize("count", [0, 1])
def test_readonly_pair_columns_precede_enlargement_refusal(count):
    col = np.zeros(count, np.int64)
    col.setflags(write=False)
    _compare(_kernel.pair_polygons, _parallel_hulls, (col,) * 4, (col,) * 4, 2**30 + 1)


@pytest.mark.parametrize("col", [
    np.array([True]), np.array(["3"]), np.array([3.9], dtype=object),
    np.array([2**64 - 1], dtype=">u8"), np.array(["bad"]), np.array([1 << 80], object),
])
def test_pair_external_integer_casts(col):
    _compare(_kernel.pair_polygons, _parallel_hulls, (col,) * 4, (col,) * 4, 1)


def test_pair_requests_int64_from_array_provider():
    calls = []

    class Coordinates:
        def __array__(self, dtype=None, copy=None):
            calls.append(dtype)
            return np.array([3 if dtype == np.int64 else 14], dtype=dtype)

    edge = (Coordinates(),) * 4
    want = _parallel_hulls(edge, edge, 1)
    expected_calls = calls.copy()
    calls.clear()
    _same(_kernel.pair_polygons(edge, edge, 1), want)
    assert calls == expected_calls


def test_pair_preserves_complex_cast_warning():
    col = np.array([7 + 3j], np.complex128)
    with pytest.warns(RuntimeWarning) as expected:
        want = _parallel_hulls((col,) * 4, (col,) * 4, 1)
    with pytest.warns(RuntimeWarning) as caught:
        _same(_kernel.pair_polygons((col,) * 4, (col,) * 4, 1), want)
    assert [(w.category, str(w.message)) for w in caught] == [(w.category, str(w.message)) for w in expected]


@pytest.mark.parametrize("split,extra", [(3, None), (5, [2, 3]), (4, [2]), (7, ["bad"])])
def test_pair_columns_are_consumed_in_combined_order(split, extra):
    first, second = _parallel_edges(2, np.int32)
    cols = (*first, *second) if extra is None else (*first, *second, extra)
    _compare(_kernel.pair_polygons, _parallel_hulls, cols[:split], cols[split:], 0)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("change_value", [False, True])
def test_pair_widening_precedes_later_array_conversion(dtype, change_value):
    def inputs():
        # The first row has two non-degenerate horizontal edges.
        first = tuple(np.array([v], dtype=dtype) for v in (0, 0, 10, 0))
        second = tuple(np.array([v], np.int64) for v in (10, 5, 0, 5))

        class LaterColumn:
            def __array__(self, dtype=None, copy=None):
                if change_value:
                    first[0][0] = 1 << 30
                else:
                    first[0].setflags(write=False)
                return second[0]

        return first, (LaterColumn(), *second[1:]), 0

    _compare(lambda: _kernel.pair_polygons(*inputs()), lambda: _parallel_hulls(*inputs()))


@pytest.mark.parametrize("few,kind,message", [
    (True, ValueError, PAIR_SHAPE), (False, TypeError, "coordinates must hold integers"),
])
def test_reviewed_pair_coordinate_admission(few, kind, message):
    first, second = _parallel_edges(2, np.int32)
    second = (second[0].astype(float), *second[1:])
    with pytest.raises(kind) as exc:
        _kernel.pair_polygons(first[:2] if few else first, second, 0)
    assert type(exc.value) is kind and str(exc.value) == message


def _rect(left, right):
    return np.array([left, left, right, right], np.int64), np.array([0, 100, 100, 0], np.int64), [4]


def _markers(a, b, first, second, wide):
    return a.distance_pairs(b, "empty", "empty", "two_layer", 10, False, True, "euclidian",
                            90.0, "touching", 0, -1, True, False, wide,
                            net_match="same", subject_nets=first, partner_nets=second)


def _nets_ref(values):
    col = np.ascontiguousarray(values, dtype=np.int64)
    if col.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {col.ndim})")
    if not col.flags.writeable:
        raise ValueError("buffer source array is read-only")
    return col.copy()


def _markers_ref(first, second, wide):
    """The right edge of the subject faces the left edge of the partner across five dbu."""
    a = _nets_ref(first)
    b = _nets_ref(second)
    rows = [[100, 100, 100, 0, 105, 0, 105, 100]] if a[0] == b[0] else []
    return np.array(rows, dtype=np.int64 if wide else np.int32).reshape(-1, 8).T.copy()


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("first,second", [
    ([2**52], [2**52]), ([2**52], [2**52 + 1]),
    (np.arange(6, dtype=np.int32)[::-2], [5]), ([[1]], ["bad"]),
    ([1], np.broadcast_to(np.int64(1), (1,))),
])
def test_net_vectors_and_owned_result_columns(first, second, wide):
    a = _kernel.Region.from_rings(0, *_rect(0, 100), merge=True)
    b = _kernel.Region.from_rings(1, *_rect(105, 200), merge=True)
    _compare(lambda *args: _markers(a, b, *args), _markers_ref, first, second, wide)


@pytest.mark.parametrize("wide", [False, True])
def test_empty_net_vectors(wide):
    labels = np.empty(0, np.uint32)
    a, b = _kernel.Region.empty(0), _kernel.Region.empty(1)
    got = _markers(a, b, labels, labels, wide)
    assert _nets_ref(labels).size == 0
    _same(got, np.empty((8, 0), np.int64 if wide else np.int32))


def test_result_column_outlives_parent():
    a = _kernel.Region.from_rings(0, *_rect(0, 100), merge=True)
    b = _kernel.Region.from_rings(1, *_rect(105, 200), merge=True)
    table = _markers(a, b, [1], [1], False)
    kept = table[0]
    assert np.shares_memory(kept, table)
    del table, a, b
    _same(kept, _markers_ref([1], [1], False)[0])
    kept[0] = -73
    assert kept.tolist() == [-73]


@pytest.mark.parametrize("both", [False, True])
def test_net_vector_preserves_row_positions(both):
    def two_regions(left, right, key):
        x, y, _ = _rect(left, right)
        return _kernel.Region.from_merged_rings(key, np.r_[x, x + 1000], np.tile(y, 2), [4, 4])

    first = np.array([2**52, -1, 2**52 + 1])[::2]
    second = first.copy()
    if not both:
        second[0] = second[1]
    got = _markers(two_regions(0, 100, 0), two_regions(105, 200, 1), first, second, True)
    rows = []
    for i, (src, dst) in enumerate(zip(_nets_ref(first), _nets_ref(second))):
        if src == dst:
            dx = 1000 * i
            rows.append([dx + 100, 100, dx + 100, 0, dx + 105, 0, dx + 105, 100])
    _same(got, np.array(rows, np.int64).T.copy())


def _lift_inputs(x, y, sizes):
    names = ("s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y "
             "a_cols a_rows a_cx a_cy a_rx a_ry").split()
    hierarchy = dict.fromkeys(names, ()) | {"tops": [0], "cell_count": 1}
    rows = dict(x=np.asarray(x, dtype=np.int64), y=np.asarray(y, dtype=np.int64),
                sizes=sizes, cell=np.zeros(len(sizes), np.int64))
    empty = dict.fromkeys(rows, np.empty(0, np.int64))
    return hierarchy, rows, empty


def _taken(values, narrow=False):
    col = np.array(values, dtype=np.int64)
    if narrow and ((col < I32.min).any() or (col > I32.max).any()):
        return None
    return col.astype(np.int32) if narrow else col


@pytest.mark.parametrize("left,right", [(None, None), (I32.min, I32.min + 5), (I32.max - 4, I32.max),
                                        (I32.min - 1, I32.min + 2), (I32.max, I32.max + 3)])
@pytest.mark.parametrize("narrow", [True, False])
def test_lift_takes_native_vectors(left, right, narrow):
    x, y, sizes = ([], [], []) if left is None else _rect(left, right)
    h, rows, empty = _lift_inputs(x, y, sizes)
    got = _kernel.lift_clip(h, rows, empty, 0, want_and=True, narrow=narrow, threads=1)
    empty_side = ((_taken([], narrow), _taken([], narrow), _taken([])), _taken([]))
    want = ((_taken(x, narrow), _taken(y, narrow), _taken(sizes)), _taken(rows["cell"]))
    _same(got, (empty_side, want))
