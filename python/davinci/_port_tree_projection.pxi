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

cdef extern from "hierarchy/projection_columns.hpp" namespace "davinci::hierarchy::projection":
    cppclass IndexColumns:
        cpp_bool all
        TypedSpan first, second
    cppclass PartColumns:
        TypedSpan angle, mag, mirror
    IndexColumns live_edges(const PlacementTreeC&) except +
    IndexColumns live_rows(const PlacementTreeC&) except +
    PartColumns nonorthogonal_parts(const PlacementTreeC&) except +
    TypedSpan carries(const PlacementTreeC&, const uint8_t*) except +


cdef object _tree_indices(const IndexColumns& pair):
    if not pair.all:
        return numpy_column_v1(None, pair.first).export(), numpy_column_v1(None, pair.second).export()


cdef object _box_length(value):
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span.length()
    return value.shape[0]


cdef object _box_argument(value):
    cdef _PinnedColumn token
    cdef CheckedView view
    if isinstance(value, _PinnedColumn):
        token = value
        view = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if view.length > 1 and view.stride != 1:
            raise ValueError("ndarray is not C-contiguous")
        return _deep_column(token)
    return value


ctypedef fused _BoxNumber:
    int64_t
    double


cdef _BoxNumber* _box_data(_BoxNumber[::1] col, size_t count) except NULL:
    if <size_t>col.shape[0] < count:
        raise ValueError("variant_boxes: columns shorter than the variant count")
    return &col[0]


cdef void _variant_sweep(const PlacementTreeC& tree, box, matrix, uint8_t[::1] has,
                         const int64_t[::1] ident, const int64_t[::1] owner, _BoxNumber width) except *:
    # Acquire and retain the eight writable buffers in the historical order.
    cdef _BoxNumber[::1] x0 = _box_argument(box[0]), a = _box_argument(matrix[0])
    cdef _BoxNumber[::1] y0 = _box_argument(box[1]), b = _box_argument(matrix[1])
    cdef _BoxNumber[::1] x1 = _box_argument(box[2]), c = _box_argument(matrix[2])
    cdef _BoxNumber[::1] y1 = _box_argument(box[3]), d = _box_argument(matrix[3])
    cdef size_t n = owner.shape[0]
    cdef _BoxNumber* sides[4]
    cdef _BoxNumber* transform[4]
    sides[:] = [_box_data(x0, n), _box_data(y0, n), _box_data(x1, n), _box_data(y1, n)]
    transform[:] = [_box_data(a, n), _box_data(b, n), _box_data(c, n), _box_data(d, n)]
    if _BoxNumber is int64_t:
        tree.variant_boxes[int64_t](sides, &has[0], transform, &ident[0], &owner[0], n)
    else:
        tree.variant_boxes[double](sides, &has[0], transform, &ident[0], &owner[0], n)


cdef extern from "hierarchy/projection_columns.hpp" namespace "davinci::hierarchy::projection":
    cppclass ProjectionOptions "davinci::hierarchy::projection::Options":
        cpp_bool project, source, edges, moving
        int64_t dx, dy
        ProjectionBytes budget

    cppclass ProjectedColumns:
        TypedSpan sizes, x, y, source
        uint64_t unwindowed
        double extent, limit
        ProjectionBytes needed
        cpp_bool past_extent, past_budget

    ProjectedColumns project_rows(const PlacementTreeC&, const FrameInput&, cpp_bool, const WindowSet*,
                                  const uint8_t*, int, const ProjectionOptions&, cpp_bool) except +


cdef object _project_columns(const PlacementTreeC& tree, tuple columns, const WindowSet* windows,
                             object hole, int threads, object budget, bint project,
                             bint source, bint edges, object movement, bint owned=False):
    dtype = columns[0].dtype
    cdef bint narrow = dtype == _np.int32
    if not narrow and dtype != _np.int64:
        name = "project" if project else "expand"
        raise TypeError(f"{name}: coordinates must be int32 or int64, not {dtype}")
    threads = _thread_count(threads)
    # Window and budget conversion may have called back into the input arrays.
    x, y, starts, sizes, owners = columns
    cdef RingLengthError error = ring_length_error(x.shape[0], y.shape[0], starts.shape[0],
                                                   sizes.shape[0], owners.shape[0])
    if error != RingLengthError.Valid:
        name = "project" if project else "expand"
        if error == RingLengthError.Rows:
            raise ValueError(f"{name}: start, size and owner need one entry per ring")
        raise ValueError(f"{name}: x and y hold {x.shape[0]} and {y.shape[0]} vertices")
    cdef const uint8_t[::1] hole_view
    cdef const uint8_t* holes = NULL
    if hole is not None:
        if hole.shape[0] != sizes.shape[0]:
            raise ValueError("project: one hole mark per ring")
        if sizes.shape[0]:
            hole_view = hole
            holes = &hole_view[0]
    cdef FrameInput inputs = _frame_input(columns, narrow)
    cdef ProjectionOptions options
    options.project, options.source, options.edges = project, source, edges
    # Counts fit 63 bits, so any budget above 2**127 also admits the answer.
    if budget is not None and 0 <= budget < (1 << 127):
        options.budget.high = budget >> 64
        options.budget.low = budget & ((1 << 64) - 1)
    if movement is not None:
        # A bad move is refused only after planning the input. Plain in-range
        # integers cannot fail conversion or call back into the layout.
        ordinary = (type(movement) in (list, tuple) and len(movement) >= 2
                    and type(movement[0]) is int and type(movement[1]) is int
                    and -(1 << 63) <= movement[0] < (1 << 63)
                    and -(1 << 63) <= movement[1] < (1 << 63))
        if not ordinary:
            project_rows(tree, inputs, narrow, windows, holes, threads, options, True)
        options.dx = int(movement[0])
        options.dy = int(movement[1])
        options.moving = True
        if not ordinary:
            columns = _deep_ring_inputs(*columns, "expand")
            inputs = _frame_input(columns, narrow)
    # The placement registry and borrowed input buffers stay stable during the
    # native plan and fill. The fill still uses the requested OpenMP team.
    cdef ProjectedColumns result = project_rows(tree, inputs, narrow, windows, holes, threads, options, False)
    if result.past_extent:
        raise OverflowError(f"project: the flat projection may reach |coordinate| "
                            f"{result.extent:.6g}, past the run width's {result.limit:.6g}")
    if result.past_budget:
        needed = (int(result.needed.high) << 64) + result.needed.low
        raise MemoryError(f"flatten: the flat projection takes {needed} bytes, over the budget of {budget}")
    sizes = numpy_column_v1(None, result.sizes)
    px = numpy_column_v1(None, result.x)
    py = numpy_column_v1(None, result.y)
    if owned:
        return sizes, px, py, numpy_column_v1(None, result.source)
    out = (sizes.export(), px.export(), py.export())
    if source:
        return (*out, numpy_column_v1(None, result.source).export())
    if project and windows != NULL:
        return (*out, int(result.unwindowed))
    return out
