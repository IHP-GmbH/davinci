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
"""Differential checks for geometry column adapters on the CPU route."""

import numpy as np
import pytest

from davinci import _kernel as kernel


def _equal(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            _equal(got, want)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, strict=True)
    else:
        assert actual == expected


def _rectangles(dtype, offsets=(0, 10)):
    left = np.asarray(offsets, dtype=dtype)
    x = (left[:, None] + np.array([0, 0, 5, 5], dtype=dtype)).ravel()
    y = np.tile(np.array([0, 5, 5, 0], dtype=dtype), len(left))
    return x, y, np.full(len(left), 4, dtype=np.int64)


def _hierarchy():
    fields = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    return dict.fromkeys(fields.split(), ()) | {"cell_count": 1, "tops": [0]}


def _rows(stream):
    x, y, sizes = stream
    return dict(x=x, y=y, sizes=sizes, cell=np.zeros(len(sizes), dtype=np.int64))


def _narrow(col):
    if np.any(col < -(1 << 31)) or np.any(col >= (1 << 31)):
        return None
    return col.astype(np.int32)


@pytest.mark.parametrize("offset", [-(1 << 31) - 1, -(1 << 31), (1 << 31) - 6, (1 << 31) - 5])
@pytest.mark.parametrize("narrow", [True, False])
def test_lift_coordinates(offset, narrow):
    stream = _rectangles(np.int64, [offset])
    empty = _rectangles(np.int64, [])
    got = kernel.lift_clip(_hierarchy(), _rows(stream), _rows(empty), 0, narrow=narrow, threads=1)
    x, y, sizes = stream
    want = (_narrow(x), _narrow(y), sizes) if narrow else stream
    _equal(got, (None, (want, np.zeros(1, dtype=np.int64))))


@pytest.mark.parametrize("values", [[], [-(1 << 31), (1 << 31) - 1], [1 << 31], [-(1 << 31) - 1]])
def test_frame_width(values):
    x = np.asarray(values, dtype=np.int64)
    y = x.copy()
    sizes = np.array([len(values)], dtype=np.int64)
    stream = (x, y, sizes)
    wide = kernel.frame_run_width(stream, np.int64)
    assert all(a is b for a, b in zip(stream, wide))
    if _narrow(x) is None:
        with pytest.raises(OverflowError) as err:
            kernel.frame_run_width(stream, np.int32)
        assert str(err.value) == "frame sizing: coordinate exceeds run width"
    else:
        got = kernel.frame_run_width(stream, np.int32)
        _equal(got, (_narrow(x), _narrow(y), sizes))
        assert got[2] is sizes and not np.shares_memory(got[0], x)


class _ShortColumn(np.ndarray):
    def __len__(self):
        return super().__len__() - 1


@pytest.mark.parametrize("last,kind,message", [
    (3, IndexError, "Out of bounds on buffer access (axis 0)"),
    (1 << 31, OverflowError, "frame sizing: coordinate exceeds run width"),
])
def test_frame_width_short_exporter(last, kind, message):
    x = np.array([1, last], dtype=np.int64).view(_ShortColumn)
    with pytest.raises(kind) as err:
        kernel.frame_run_width((x, x, []), np.int32)
    assert str(err.value) == message


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("dx", [0, 1, -3])
def test_frame_concatenation(width, dx):
    # Grow or erase each box independently, then concatenate frames in ID order.
    frames = np.array([14, -7, 14], dtype=np.int64)
    stream = _rectangles(width, [0, 10, 20])
    outputs = []
    for frame in np.unique(frames):
        ids = np.flatnonzero(frames == frame)
        x, y = (col.reshape(-1, 4)[ids].ravel() for col in stream[:2])
        part = kernel.Region.from_rings(0, x, y, stream[2][ids])
        sized, refusal = part.sized(dx, dx, 2)
        assert refusal == 0
        ox, oy, counts = sized.rings()
        outputs.append((ox, oy, counts, np.full(len(counts), frame, dtype=np.int64)))
    x, y, sizes, owners = map(np.concatenate, zip(*outputs))
    _equal(kernel.sized_per_frame(0, *stream, frames, dx, dx, 2), ((x, y, sizes), owners, 0))


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("offsets", [[], [0, 15]])
def test_patch_owners(width, offsets):
    stream = _rectangles(width, offsets)
    region = kernel.Region.from_rings(0, *stream)
    answer, refusal = region.sized(1, 1, 2)
    assert refusal == 0
    x, y, sizes = answer.rings()
    owners = np.full(len(sizes), 2**32 - 1, dtype=np.uint32)
    _equal(kernel.sized_frame_patch(0, *stream, 1, 1, 2, 2**32 - 1),
           ((x.astype(width), y.astype(width), sizes), owners))


@pytest.mark.parametrize("indices", [[], [0, 3], [3, 0, 3]])
def test_edge_mask(indices):
    table = np.arange(16, dtype=np.int32).reshape(-1, 4)
    edges = kernel.Edges.from_rows(19, table)
    mask = np.zeros(len(table), dtype=bool)
    mask[np.asarray(indices, dtype=np.int64)] = True
    selected = edges.select(indices)
    del edges
    assert selected.layer_key == 19
    _equal(selected.rows(), table[mask])


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "?", "f4", "f8", ">i4", object])
@pytest.mark.parametrize("rows", [[], [2, 0, 2]])
def test_gather_and_point_windows(dtype, rows):
    source = np.array([0, 2, 3, 6], dtype=dtype)[::-1]
    source.setflags(write=False)
    selected = np.array(rows, np.int64)
    expected = source.astype(np.int64)[selected].astype(source.dtype)
    owners = np.full(4, 2**32 - 1, np.uint32)
    starts = np.arange(len(rows), dtype=np.int64)
    out = kernel.port_p3_gather(source, selected)
    _equal(out, expected)
    assert out.flags.writeable and out.flags.owndata
    _equal(kernel.port_p3_points(source, source, owners, selected),
           (expected, expected, starts, np.ones_like(starts), owners[selected]))


@pytest.mark.parametrize("rows", [[-1], [0, 2]])
def test_gather_bounds(rows):
    with pytest.raises(ValueError) as err:
        kernel.port_p3_gather([1, 2], rows)
    assert str(err.value) == "row index outside column"


@pytest.mark.parametrize("rows", [[], [0, 1, 2, 4], [3]])
def test_implicit_sorted_positions(rows):
    sizes = np.array([0, 2, 0, 3, 0], dtype=np.int64)
    starts = np.array([7, 10, 12, 2**63 - 3, 0, 99], dtype=np.int64)
    actual = kernel.port_p3_implicit(starts, sizes, rows)
    positions = np.concatenate([s + np.arange(n, dtype=np.int64) for s, n in zip(starts, sizes)])
    _equal(actual, positions[np.array(rows, dtype=np.int64)])


@pytest.mark.parametrize("starts,sizes,rows,message", [
    ([], [-1], [0], "implicit edge windows differ in length"),
    ([0], [-1], [0], "invalid implicit edge count"),
    ([0, 0], [2**63 - 1, 1], [0, 0], "invalid implicit edge count"),
    ([0], [2], [2], "select_edges: reference names rows 2..2 of a layer with 2 rows"),
    ([0], [2], [1, 1], "select_edges: a reference array must be sorted ascending with no repeats -- it is a SET of the referenced layer's rows"),
])
def test_implicit_first_error(starts, sizes, rows, message):
    with pytest.raises(ValueError) as err:
        kernel.port_p3_implicit(starts, sizes, rows)
    assert str(err.value) == message


@pytest.mark.parametrize("width", [8, 9, 32, 33, 64])
def test_export_width_from_strided_ring(width):
    x = np.array([0, 1, 256, 3, 4, 5], dtype=np.uint64)[4::-2]
    y = np.broadcast_to(np.int16(3), x.shape)
    dtype = {8: np.bool_, 9: np.uint8, 32: np.int32, 33: np.uint32, 64: np.int64}[width]
    out = kernel.port_p1_gather((x, y, [3]), [0, 0], width=width)
    _equal(out, (np.tile(x.astype(dtype), 2), np.tile(y.astype(dtype), 2), np.array([3, 3], np.int64)))
    out[0][0] = 0
    assert x[0] == 4


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "?"])
def test_metadata_stride_and_empty(dtype):
    values = np.array([0, 1, 0, 1], dtype=dtype)[::-2]
    for sizes in (values, values[:0]):
        offsets = np.r_[np.int64(0), np.cumsum(sizes, dtype=np.int64)]
        _equal(kernel.port_p1_metadata(sizes), (offsets, np.zeros(len(sizes), np.uint32), sizes.astype(np.uint32)))


@pytest.mark.parametrize("width,value,message", [
    (32, 2**31, "generated coordinate leaves the run's 32-bit width"),
    (32, -(2**31) - 1, "generated coordinate leaves the run's 32-bit width"),
    (33, -1, "row metadata exceeds uint32"), (33, 2**32, "row metadata exceeds uint32"),
])
def test_export_overflow(width, value, message):
    with pytest.raises(OverflowError) as err:
        kernel.port_p1_gather(([0, value, 1], [0, 0, 1], [3]), [0], width=width)
    assert str(err.value) == message


@pytest.mark.parametrize("last", [90., 0., np.nan, np.inf, np.nextafter(90., 91.)])
def test_strided_angles(last):
    angles = np.array([last, 1., -90., 2., 180.])[::-2]
    mags = np.broadcast_to(1., angles.shape)
    expected = all(np.isfinite(angle) and angle % 90 == 0 for angle in angles)
    assert kernel.port_p1_regular(angles, mags) == expected


@pytest.mark.parametrize("keep,cap", [(None, 10), (None, 0), ([0, 7], 10), ([0, 0], 10)])
def test_closed_placed_queries(keep, cap):
    stream = _rectangles(np.int64)
    audit = kernel.HierMergeAudit(_hierarchy(), _rows(stream), threads=1)
    bounds = np.array([[0, 0, 5, 5], [10, 0, 15, 5]], np.int64)
    queries = np.array([[15, 5, 18, 9], [5, 5, 5, 5], [15, 5, 18, 9]], np.int32)
    expected = []
    for q in queries:
        hits = (q[0] <= bounds[:, 2]) & (q[2] >= bounds[:, 0]) & (q[1] <= bounds[:, 3]) & (q[3] >= bounds[:, 1])
        if keep is not None:
            hits &= np.asarray(keep) != 0
        expected.extend(bounds[hits])
    _equal(audit.placed_rows_touching([], keep, cap), bounds[:0])
    found = audit.placed_rows_touching(queries, keep, cap)
    classes = audit.axis_classes()
    audit.axis_classes()[:] = 0
    del audit
    _equal(found, np.asarray(expected[:cap + 1], np.int64).reshape(-1, 4))
    _equal(classes, np.ones(1, np.uint8))


@pytest.mark.parametrize("ids", [[], [1, 0, 1], [0, 0]])
def test_query_flags_in_caller_order(ids):
    stream = _rectangles(np.int64)
    audit = kernel.HierMergeAudit(_hierarchy(), _rows(stream), threads=1)
    region = kernel.ImageRegion(*_rectangles(np.int64, [0]), wound=True)
    ids = np.asarray(ids, np.int64)
    boxes = audit.row_boxes()[ids].copy()
    flags = np.array([1, 2], np.uint8)
    _equal(audit.relate_to(region, threads=1), flags)
    got = audit.relate_to(region, keep=[], threads=1, query_rows=ids, query_boxes=boxes)
    del audit, region
    _equal(got, flags[ids])
    assert got.flags.writeable


def test_audit_error_order():
    audit = kernel.HierMergeAudit(_hierarchy(), _rows(_rectangles(np.int64)), threads=1)
    region = kernel.ImageRegion(*_rectangles(np.int64), wound=True)
    for call, message in [
        (lambda: audit.placed_rows_touching([], []), "placed_rows_touching: one keep value per row"),
        (lambda: audit.relate_to(region, keep=[]), "relate_images: one keep value per row"),
        (lambda: audit.relate_to(region, keep=[], query_rows=[0]), "relate_to: query_rows and query_boxes go together"),
        (lambda: audit.relate_to(region, query_rows=[-1], query_boxes=[]), "relate_to: one box per query"),
        (lambda: audit.relate_to(region, query_rows=[2], query_boxes=[[0]*4]), "relate_to: a query names no row"),
        (lambda: audit.relate_to(region, query_rows=[0], query_boxes=[[-1]*4]),
         "relate_to: a query box is not inside its row's box"),
    ]:
        with pytest.raises(ValueError) as err:
            call()
        assert str(err.value) == message


@pytest.fixture(scope="module")
def router():
    profile, _ = kernel.machine_probe(cache_mode="skip")
    return kernel.machine_math_router(profile, gpu="off", max_threads=1, calibrate=False,
                                      blas_libraries=[], graphblas_libraries=[])


@pytest.mark.parametrize("backend", [None, "cpu"])
def test_math_admission(router, backend):
    starts = np.array([0, 0, 3, 4])
    cols = np.array([2, 0, 2, 1], np.uint32)
    values = np.array([1, -2, 4], np.int64)
    expected = np.array([values[cols[a:b]].sum() for a, b in zip(starts[:-1], starts[1:])], np.int64)
    _equal(router.segmented_sum(starts, cols, values, backend=backend), (expected, "cpu"))
    _equal(router.connected_components(4, [2, 1, 1, 3], backend=backend),
           (np.array([0, 1, 1, 1], np.uint32), "cpu"))
    name = backend or ""
    _equal(router.segmented_sum([0], [], [], backend=backend), (np.empty(0, np.int64), name))
    _equal(router.connected_components(0, [], backend=backend), (np.empty(0, np.uint32), name))


@pytest.mark.parametrize("method,args,message", [
    ("segmented_sum", ([0, 0], [2**32 - 1], []), "row_start must run from 0 to len(column)"),
    ("segmented_sum", ([0, 1], [2**32 - 1], []), "a column indexes past x"),
    ("connected_components", (4, [0, 2**32 - 1]), "pairs must be (k, 2) vertex numbers below `vertices`"),
    ("connected_components", (-1, [0]), "pairs must be (k, 2) vertex numbers below `vertices`"),
])
def test_math_errors_before_backend(router, method, args, message):
    with pytest.raises(ValueError) as err:
        getattr(router, method)(*args, backend="absent")
    assert str(err.value) == message


def test_math_backend_refusal(router):
    expected = (None, "no backend absent")
    _equal(router.segmented_sum([0, 1], [0], [-4], backend="absent"), expected)
    _equal(router.connected_components(1, [0, 0], backend="absent"), expected)


@pytest.mark.parametrize("n", [1000, 10000])
def test_sparse_implicit_windows(n):
    sizes = np.zeros(n, np.int64)
    sizes[::19] = 4
    starts = np.arange(n, dtype=np.int64)[::-1] * 7
    # All windows, including empty ones, participate in the offset scan.
    expected = np.repeat(starts, sizes) + np.tile(np.arange(4, dtype=np.int64), np.count_nonzero(sizes))
    rows = np.arange(0, len(expected), 3, dtype=np.int64)
    _equal(kernel.port_p3_implicit(starts, sizes, rows), expected[rows])


def test_implicit_limit():
    limit = 2**63 - 1
    _equal(kernel.port_p3_implicit([1], [limit], [limit - 1]), np.array([limit], np.int64))
    with pytest.raises(OverflowError, match="^implicit edge position exceeds int64$"):
        kernel.port_p3_implicit([2], [limit], [limit - 1])


@pytest.mark.parametrize("dtype", [np.int16, np.uint32, np.int64, np.float64])
def test_unaligned_strides(dtype):
    data = np.empty(48, np.uint8)
    values = np.ndarray((3,), dtype, data, offset=1, strides=(np.dtype(dtype).itemsize + 1,))
    values[:] = [1, 4, 6]
    if dtype == np.float64:
        assert not kernel.port_p1_regular(values[::-1], np.ones(3))
    else:
        offsets = np.r_[np.int64(0), np.cumsum(values[::-1], dtype=np.int64)]
        _equal(kernel.port_p1_metadata(values[::-1]), (offsets, np.zeros(3, np.uint32), values[::-1].astype(np.uint32)))


@pytest.mark.parametrize("starts", [[3], [3, 12]])
def test_implicit_positions_use_admitted_counts(starts):
    sizes = np.array([1], dtype=np.int64)

    class Rows:
        def __array__(self, dtype=None, copy=None):
            sizes[:] = 0
            return np.array([0], np.int64)

    _equal(kernel.port_p3_implicit(starts, sizes, Rows()), np.array([3], np.int64))
    assert sizes.tolist() == [0]


@pytest.mark.parametrize("row", [-1, 1])
def test_edge_select_rejects_invalid_id(row):
    table = np.array([[0, 0, 4, 4]], np.int32)
    edges = kernel.Edges.from_rows(0, table)
    with pytest.raises(IndexError, match="edge row outside its owner"):
        edges.select([row])
    np.testing.assert_array_equal(edges.select([0]).rows(), edges.rows())


def test_graph_ids_are_checked_before_narrowing(router):
    wide = np.array([2**32], np.int64)
    with pytest.raises(ValueError, match="a column indexes past x"):
        router.segmented_sum([0, 1], wide, [4])
    with pytest.raises(ValueError, match="vertex numbers"):
        router.connected_components(1, np.repeat(wide, 2))
    with pytest.raises(ValueError, match="invalid connected_components shape"):
        router.connected_components(2**32, [])


@pytest.mark.parametrize("start,exc,message", [
    (-1, ValueError, "negative implicit edge start"),
    (2**63 - 1, OverflowError, "implicit edge position exceeds int64"),
])
def test_implicit_result_width(start, exc, message):
    with pytest.raises(exc, match=message):
        kernel.port_p3_implicit([start], [2], [1])
