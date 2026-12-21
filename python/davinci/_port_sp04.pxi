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
"""Placed label column handles and checked, width-preserving ring construction."""


cdef object _label_take_field(table, name, rows, bint native):
    """Gather from the current field, retaining NumPy's signed-index rules."""
    cdef list held = []
    cdef P8Column column, index
    cdef shared_ptr[P8Buffer] result
    cdef int kind
    if not native:
        value = getattr(table, name)
        if name == "cell_trans_id":
            return facade_numpy_take(np.asarray(value), rows, "uint32")
        return facade_numpy_take(value, rows)
    raw = _array_raw(table, name)
    if name == "cell_trans_id" and not isinstance(raw, (_PinnedColumn, _RecordColumn)):
        raw = np.asarray(raw)
    column = _text_view(raw, held)
    index = _p8_column(rows, held)
    kind = _P8_TYPES["uint32"] if name == "cell_trans_id" else column.type
    with nogil:
        result = p8_numpy_take(column, index, kind)
    return _p3_handle(buffer_span(result))


def _place_label_points(layer, rows, bint for_boxes=False):
    """Gather label rows and project them through the placement tree."""
    from davinci.layout import design_is_flat
    from davinci.placement import can_flatten_natively, layout_tree
    table = layer.text_array
    if for_boxes and isinstance(rows, _P3Column) and rows.dtype == np.int64:
        index = rows
    else:
        index = np.asarray(rows, dtype=np.int64)
    cdef bint native = for_boxes and index.ndim == 1
    x = _label_take_field(table, "x", index, native)
    y = _label_take_field(table, "y", index, native)
    n = int(index.shape[0])
    source = None if native else facade_sequence(n, increment=True)
    if layer._layout is None or design_is_flat(layer._layout) or not n:
        return (x, y) if native else (x, y, source)
    if not can_flatten_natively(layer._layout):
        return None
    owner = _label_take_field(table, "cell_trans_id", index, native)
    if native:
        source = facade_sequence(n, increment=True, _native=True)
    sizes = facade_sequence(n, value=1, _native=native)
    tree = layout_tree(layer._layout)
    if native:
        from davinci._core import PlacementTree, _p3_project_labels
        if type(tree) is PlacementTree:
            return _p3_project_labels(tree, (x, y, _p3_handle((<_PinnedColumn>source).span),
                                             _p3_handle((<_PinnedColumn>sizes).span), owner))
        source, sizes = source.export(), sizes.export()
    _, px, py, src = tree.expand(np.ascontiguousarray(x), np.ascontiguousarray(y),
                                 source, sizes, np.ascontiguousarray(owner), with_source=True, host=True)
    return px, py, src


def _require_label_placement(layer, got):
    if got is None:
        raise NotImplementedError(
            f"texts: placing the labels of layer {layer._layer}/"
            f"{layer._datatype} in a hierarchical layout that is not an "
            f"opened core layout has no answer in this engine")
    return got


def _label_check_columns(columns):
    from davinci._hostforms import COORD_BOUND
    from davinci._command_bodies.labels import _label_window_error
    cdef list held = []
    cdef P8Column view
    cdef int64_t limit
    cdef bint inside
    for name, column in columns.items():  # one entry per named field
        if isinstance(column, _PinnedColumn) and type(COORD_BOUND) is int and 0 <= COORD_BOUND <= INT64_MAX:
            view = _p8_column(column, held)
            limit = COORD_BOUND
            with nogil:
                inside = inside_label_window(view, limit)
            if not inside:
                _label_window_error(name)
        elif _label_outside(_store_export(column), COORD_BOUND):
            _label_window_error(name)


cdef object _sp04_snapshot(value):
    """Capture each supplied field before the iterator advances to the next."""
    array = np.asarray(value)
    if array.ndim == 1 and array.dtype in (np.int32, np.int64, np.uint32):
        return facade_column(array, np.int64, _native=True)
    return array.astype(np.int64)


cdef object _sp04_wide(_P3Column column):
    if column.dtype == np.int64:
        return column
    if column.dtype in (np.int32, np.uint32):
        return facade_column(column, np.int64, _native=True)
    return _sp04_snapshot(column)


cdef void _sp04_grow(Sp04Boxes& boxes, x, y, int64_t left, int64_t bottom,
                     int64_t right, int64_t top) except *:
    cdef list held = []
    cdef P8Column px = _p8_column(x, held), py = _p8_column(y, held)
    with nogil:
        boxes.build(px, py, left, bottom, right, top)


cdef void _sp04_sides(Sp04Boxes& boxes) except *:
    from davinci._hostforms import COORD_BOUND
    from davinci._command_bodies.labels import _label_window_error
    cdef int64_t limit
    cdef int side
    if type(COORD_BOUND) is int and 0 <= COORD_BOUND <= INT64_MAX:
        limit = COORD_BOUND
        with nogil:
            side = first_box_outside(boxes.corners, limit)
        if side >= 0:
            _label_window_error(("x0", "x1", "y0", "y1")[side])
    else:
        xx, yy, _ = _p8_views(boxes.corners)
        _label_check_columns(dict(x0=xx[::4], x1=xx[1::4], y0=yy[::4], y1=yy[2::4]))


def _build_label_boxes(layer, rows, grow):
    from types import MethodType
    from davinci.builders import PolygonBuildMixin
    from davinci.flatness import flatten_labels
    from davinci.layer import Layer
    cdef bint engine = isinstance(layer, Layer)
    placed = (_require_label_placement(layer, _place_label_points(layer, rows, True))
              if engine else flatten_labels(layer, rows))
    if engine and type(placed) is tuple and len(placed) == 2:
        px, py = _sp04_wide(placed[0]), _sp04_wide(placed[1])
    else:
        px, py, source = (_sp04_snapshot(c) for c in placed)
    del placed
    _label_check_columns(dict(x=px, y=py))
    cdef Sp04Boxes boxes
    _sp04_grow(boxes, px, py, -grow, -grow, grow, grow)
    del px, py
    _sp04_sides(boxes)
    table = layer.text_array
    raw = _array_raw(table, "x")
    if isinstance(raw, _PinnedColumn) and (<_PinnedColumn>raw)._exported is None:
        width = _p3_dtype((<_PinnedColumn>raw).span.kind())
    elif type(raw) is _ArrayBufferColumn and (<_ArrayBufferColumn>raw).header() is None:
        width = _array_dtypes[(<_ArrayBufferColumn>raw).buffer.get().type]
    else:
        width = np.asarray(_store_export(raw)).dtype
    cdef HCoordinates tidy
    cdef bint narrow = width == np.int32
    if not narrow and width != np.int64:
        xx, yy, sizes = _p8_views(boxes.corners)
        stream = tidy_rings(xx.astype(width), yy.astype(width), sizes)
        return type(layer).from_rings(layer, *stream)
    with nogil:
        boxes.tidy(narrow, tidy)
    build = type(layer).from_rings
    if type(build) is not MethodType or build.__func__ is not PolygonBuildMixin.from_rings.__func__:
        x, y = _hier_xy(tidy, narrow)
        return build(layer, x, y, _take64(tidy.sizes))
    if narrow:
        x = _p3_handle(p2_take_column[int32_t](tidy.x32, False))
        y = _p3_handle(p2_take_column[int32_t](tidy.y32, False))
    else:
        x = _p3_handle(p3_take_column(tidy.x64), numpy_dtype=True)
        y = _p3_handle(p3_take_column(tidy.y64), numpy_dtype=True)
    return build(layer, x, y, _p3_handle(p3_take_column(tidy.sizes), numpy_dtype=True))
