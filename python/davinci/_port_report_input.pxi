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
"""Admit report sources in their owning extension and return pinned writer columns."""

def _report_rows_handle(rows, size):
    if rows is None:
        return None
    if isinstance(rows, (list, tuple)) and not rows:
        return facade_sequence(0, _native=True)
    if not isinstance(rows, _PinnedColumn):
        rows = np.asarray(rows.cpu().numpy() if hasattr(rows, "cpu") else rows)
        if rows.ndim != 1:
            raise ValueError("output: rows must be a 1-D index array")
    if _placement_dtype(rows).kind not in "iu":
        raise TypeError("output: rows must use an integer dtype (integer index positions)")
    try:
        return facade_checked_rows(rows, size, _native=True)
    except (IndexError, OverflowError) as exc:
        raise ValueError("rows must lie inside the layer") from exc


def _report_stored_rows(layer, rows):
    from davinci.layer import Layer

    index = layer._reference_index() if isinstance(layer, Layer) else layer.index_ref
    idx = facade_column(_p2_current_column(index), "uint64", _native=True)
    chosen = _report_rows_handle(rows, len(idx))
    return idx if chosen is None else facade_column(idx, "uint64", chosen, _native=True)


cdef object _report_coordinate(layer, name):
    # User callbacks can mutate both the data and the shape of an existing export.
    value = _placement_slot(layer, name)
    cdef _PinnedColumn token
    cdef CheckedView admitted
    if isinstance(value, _PinnedColumn):
        token = value
        if token._exported is not None:
            return token._exported
        admitted = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if admitted.stride == 1:
            return pinned_column_v1(token, foreign_span(admitted_column(admitted),
                                                       store_exporter_pin(token), admitted.writable))
    return value


cdef tuple _report_rings(layer, bint public_coordinates=False):
    from davinci.layer import Layer
    if getattr(type(layer), "_host_row_vertices", None) is not Layer._host_row_vertices:
        return layer._host_row_vertices()
    layer._require_kind("polygon")
    base = layer._refbase()
    if base is not None:
        return facade_gather_rings(_placement_slot(base, "x"), _placement_slot(base, "y"),
                                   _placement_slot(base, "sizes"), _placement_slot(layer, "_index_ref"), _native=True)
    x = layer._x if public_coordinates else _report_coordinate(layer, "_x")
    y = layer._y if public_coordinates else _report_coordinate(layer, "_y")
    return (x, y,
            facade_column(_placement_slot(layer, "_sizes"), "int64", _native=True),
            _placement_slot(layer, "_offsets"))


def _report_cells(core, variants):
    from davinci._core import Layout
    cells = core._variant_cells(_native=True) if type(core) is Layout else core.cell_trans_columns()["cell"]
    try:
        return facade_column(cells, "uint32", variants, _native=True)
    except (IndexError, OverflowError) as exc:
        raise ValueError("polygon variant id lies outside the layout registry") from exc


def _report_polygon_fields(layer, rows, bint public_coordinates=False):
    from davinci._core import _top_cell_index

    x, y, sizes, offsets = _report_rings(layer, public_coordinates)
    count = len(sizes) if isinstance(sizes, _PinnedColumn) else sizes.size
    chosen = _report_rows_handle(rows, count)
    if chosen is not None:
        x, y, sizes, offsets = facade_gather_rings(x, y, sizes, chosen, _native=True)
        count = len(sizes)
    if _report_owner_flag(layer, True):
        cells = facade_sequence(count, "uint32", _top_cell_index(layer.layout), _native=True)
    else:
        variants = _placement_slot(layer.polygon_array, "cell_trans_id")
        if chosen is not None:
            variants = facade_column(variants, rows=chosen, _native=True)
        cells = _report_cells(layer.layout, variants)
    return (cells, facade_sequence(count + 1, "uint64", increment=True, _native=True),
            facade_column(offsets, "uint64", _native=True), x, y)


def _report_polygon_input(layer, rows, category, notes, layout):
    from davinci.writer.notes import DEFAULT
    callbacks = ((notes is not DEFAULT and notes is not None) or type(category) not in (str, type(None)) or
                 (rows is not None and type(rows) not in (list, tuple, np.ndarray)))
    fields = _report_polygon_fields(layer, rows, callbacks)
    name = category or f"layer_{layer.layer}_{layer.datatype}"
    packed = _report_notes(layer, rows, notes, int(layout.dbu), fields)
    # The array writer admitted both coordinates after notes. A foreign shape,
    # endian, or dtype can change in a callback during either argument conversion.
    x = fields[3] if isinstance(fields[3], _PinnedColumn) else np.ascontiguousarray(fields[3])
    y = fields[4] if isinstance(fields[4], _PinnedColumn) else np.ascontiguousarray(fields[4])
    dtype = _placement_dtype(x)
    if dtype not in (np.int32, np.int64) or dtype != _placement_dtype(y):
        raise TypeError("xs/ys must both be int32 or both int64")
    if len(fields[1]) != len(fields[0]) + 1:
        raise ValueError("ring_off must have n_poly + 1 entries")
    for column in (x, y):
        if not isinstance(column, _PinnedColumn) and column.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {column.ndim})")
    return (*fields[:3], _ring_pin(x), _ring_pin(y)), name, packed


cdef object _report_edge_field(array, name, chosen):
    return facade_column(_placement_slot(array, name), rows=chosen, _native=True)


cdef tuple _edge_columns(array, chosen):
    cdef _P4EdgeColumns owner
    from davinci.arrays import EdgeArray
    if type(array) is EdgeArray and type(array._native_edges) is _P4EdgeColumns:
        owner = array._native_edges
        return tuple(facade_column(_p8_view(owner.buffers[i], True), rows=chosen, _native=True) for i in range(5))
    return tuple(_report_edge_field(array, name, chosen) for name in _edge_names)


cdef tuple _implicit_report_edges(base, rows):
    cdef list keep = []
    cdef P8Column x = _p8_column(_placement_slot(base, "x"), keep)
    cdef P8Column y = _p8_column(_placement_slot(base, "y"), keep)
    cdef P8Column offsets = _p8_column(_placement_slot(base, "offsets"), keep)
    cdef P8Column indices = _p8_column(rows, keep)
    cdef vector[shared_ptr[P8Buffer]] result
    with nogil:
        result = p8_implicit(x, y, offsets, indices)
    return _p8_views(result, True)


cdef object _report_edge_table(layer):
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    if type(layer) is Layer and layer.is_ref and layer._ref_base_id is not None:
        layer._require_kind("edge")
        base = layer._refbase()
        rows = _placement_slot(layer, "_index_ref")
        fields = (_implicit_report_edges(base, rows) if base.edge_array is None else
                  _edge_columns(base.edge_array, rows))
        return EdgeArray(*fields)
    return layer.edge_array


cdef tuple _report_edge_input(layer, rows):
    array = _report_edge_table(layer)
    chosen = _report_rows_handle(rows, array.size)
    return _edge_columns(array, chosen)


def _report_edges(layer, rows):
    from davinci._core import _top_cell_index
    from davinci._port_p8_cmds import report_owner

    ids, x1, y1, x2, y2 = _report_edge_input(layer, rows)
    source = report_owner(layer)
    if source.lay_type != "edge":
        _report_validate_provenance(ids, source.size, source.lay_type)
    if source.lay_type in ("edge", "edge_pair") or (not source.is_original and not source.deep_rows):
        cells = facade_sequence(len(ids), "uint32", _top_cell_index(layer.layout), _native=True)
    else:
        cells = _report_cells(layer.layout, _placement_slot(source.polygon_array, "cell_trans_id"))
        cells = facade_column(cells, rows=ids, _native=True)
    return cells, x1, y1, x2, y2


def _report_owner_flag(layer, bint flat):
    from davinci.store import StoredLayer

    if layer.layout is None:
        return True
    if flat and getattr(layer, "_deep_rows", False):
        return False
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    if owner is None:
        return True
    record = layer.layout.store.base(owner)
    cdef _StoredLayerPayload native
    if type(record) is StoredLayer:
        native = record
        if flat and (native.exceptions is None or "deep_rows" not in native.exceptions):
            return flat_generated_rows(native.payload[0])
        if not flat and not native.payload.original.dynamic:
            return owns_generated(native.payload[0])
    return not getattr(record, "deep_rows", False) if flat else not record.is_original


def _report_validate_provenance(value, int64_t size, kind):
    cdef list keep = []
    cdef P8Column column = _p8_column(value, keep)
    try:
        with nogil:
            check_ids(column, size)
    except (IndexError, OverflowError) as exc:
        raise ValueError(f"edge poly_id lies outside its {kind} owner") from exc


cdef tuple _report_packed_pair(PairRows owner, chosen):
    cdef list keep = []
    cdef P8Column selection
    cdef bint subset = chosen is not None
    if subset:
        selection = _p8_column(chosen, keep)
    cdef int dtype = _P8_TYPES[owner.dtype.name]
    cdef vector[shared_ptr[P8Buffer]] result
    with nogil:
        result = pair_columns(owner._coords, owner.size, dtype, selection, subset)
    return _p8_views(result, True)


cdef object _report_pair_table(layer):
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer
    if type(layer) is Layer and layer.is_ref and layer._ref_base_id is not None:
        layer._require_kind("edge_pair")
        array = layer._refbase().edge_pair_array
        rows = _placement_slot(layer, "_index_ref")
        owner = _p8_packed_pair_owner(array)
        if owner is not None:
            return EdgePairArray(*_report_packed_pair(owner, rows))
        endpoints = tuple(_report_edge_field(array, name, rows) for name in _PAIR_NAMES)
        flags = _placement_slot(array, "symmetric")
        return EdgePairArray(*endpoints, symmetric=None if flags is None else facade_column(flags, rows=rows, _native=True))
    return layer.edge_pair_array


def _report_pairs(layer, rows):
    from davinci._core import _top_cell_index

    array = _report_pair_table(layer)
    chosen = _report_rows_handle(rows, array.size)
    owner = _p8_packed_pair_owner(array)
    if owner is not None:
        fields = _report_packed_pair(owner, chosen)
    else:
        cols = tuple(_report_edge_field(array, name, chosen) for name in _PAIR_NAMES)
        symmetric = _placement_slot(array, "symmetric")
        flags = (facade_sequence(len(cols[0]), "uint8", _native=True) if symmetric is None else
                 facade_column(symmetric, "uint8", chosen, _native=True))
        fields = (*cols, flags)
    cells = facade_sequence(len(fields[0]), "uint32", _top_cell_index(layer.layout), _native=True)
    return (cells, *fields)


cdef bint _report_needs_projection(layer, bint edges) except *:
    from davinci._port_p8_cmds import is_flat_rows
    if edges:
        return layer._lay_type.removesuffix("_ref") == "edge" and not is_flat_rows(layer)
    if layer.layout is None:
        return False
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    rec = layer.layout.store.base(owner) if owner is not None else None
    if not (rec.deep_rows if rec is not None else layer._deep_rows):
        return False
    if not layer.is_ref and rec is not None and rec.in_cells:
        return not placement_identity(layer, _placement_slot(rec.polygon_array, "cell_trans_id"))
    return True


cdef object _report_expand(tree, x, y, offsets, sizes, variants, bint edges, bint source):
    from davinci._core import PlacementTree, _report_projection
    from davinci.placement import _memory_box_bytes
    from davinci.settings import settings

    first = _ring_starts(offsets)
    threads = settings.threads or 1
    if type(tree) is not PlacementTree:
        args = tuple(_store_export(v) for v in (x, y, first, sizes, variants))
        options = {"edge_rows": True} if edges else {}
        return tree.expand(*args, host=True, with_source=source, threads=threads,
                           budget=_memory_box_bytes(), **options)
    if _foreign_dimensions((x, y, first, sizes, variants)):
        _refuse_schema(tree, (x, y, first, sizes, variants), "expand", None)
    pins = _projection_pins(x, y, first, sizes, variants)
    return _report_projection(tree, pins, edges, source, threads, _memory_box_bytes())


cdef object _report_project_edges(src):
    from davinci._port_p8_cmds import row_variants
    from davinci.layer import Layer
    from davinci.arrays import EdgeArray
    from davinci.placement import layout_tree

    variants = row_variants(src, _native=True)
    if variants is None:
        return None
    table = _report_edge_table(src)
    x = _report_zip(_placement_slot(table, "x1"), _placement_slot(table, "x2"))
    y = _report_zip(_placement_slot(table, "y1"), _placement_slot(table, "y2"))
    sizes = facade_sequence(table.size, value=2, _native=True)
    offsets = facade_offsets(sizes, _native=True)
    counts, px, py, sources = _report_expand(layout_tree(src._layout), x, y, offsets, sizes, variants, True, True)
    x1, y1, x2, y2, order = _report_order_edges(px, py, sources)
    ids = facade_sequence(len(counts), increment=True, _native=True)
    out = Layer("edge", src.layer, src.datatype, layout=src._layout, edge_array=EdgeArray(ids, x1, y1, x2, y2))
    out._register(src._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    if src._props is not None:
        out._props = facade_props(src._props, facade_column(sources, rows=order, _native=True))
    return out


cdef object _report_project_polygons(src):
    from davinci._port_p8_cmds import is_flat_rows, retain_read_lifetime
    from davinci.layer import Layer
    from davinci.arrays import PolygonArray
    from davinci.placement import layout_tree

    src._check()
    if src._lay_type not in ("polygon", "polygon_ref"):
        raise TypeError("flatten() needs a polygon layer")
    x, y, sizes, offsets = _report_rings(src)
    shared = is_flat_rows(src)
    sources = None
    if not shared:
        tree = layout_tree(src._layout)
        variants = _placement_slot(src.polygon_array, "cell_trans_id")
        projected = _report_expand(tree, x, y, offsets, sizes, variants, False, src._props is not None)
        sizes, x, y = projected[:3]
        sources = projected[3] if len(projected) == 4 else None
    counts = facade_column(sizes, "uint32", _native=True)
    variants = facade_sequence(len(counts), "uint32", _native=True)
    out = Layer("polygon", src.layer, src.datatype, polygon_array=PolygonArray(variants, counts))
    out._x, out._y, out._sizes = _ring_pin(x), _ring_pin(y), _ring_pin(sizes, np.int64)
    out._build_polygon_facts()
    out._layout = src._layout
    if out._layout is not None:
        out._register(out._layout.store, is_original=False)
    out._props = facade_props(src._props, sources)
    if shared:
        retain_read_lifetime(out)
    return out


def _report_project_source(layer, rows, bint edges):
    from davinci._port_p8_cmds import select_rows
    if not _report_needs_projection(layer, edges):
        return None
    cdef _PinnedColumn chosen = _report_rows_handle(rows, layer.size)
    src = layer if chosen is None else select_rows(layer, _p3_handle(chosen.span))
    return _report_project_edges(src) if edges else _report_project_polygons(src)


cdef _PinnedColumn _report_zip(first, second):
    cdef list keep = []
    cdef P8Column a = _p8_column(first, keep), b = _p8_column(second, keep)
    cdef shared_ptr[P8Buffer] result
    with nogil:
        result = p8_zip(a, b)
    return _p8_view(result, True)


cdef tuple _report_order_edges(x, y, sources):
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ids = _p8_column(sources, keep)
    cdef vector[shared_ptr[P8Buffer]] result
    with nogil:
        result = ordered_endpoints(xx, yy, ids)
    return _p8_views(result, True)


def _report_notes(layer, rows, notes, dbu, arrays=None):
    from davinci.writer.notes import output_notes
    packed = output_notes(layer, rows, notes, dbu, arrays)
    if packed is None:
        return None
    return (packed.count, _ring_pin(packed.text), _ring_pin(packed.note_off), _ring_pin(packed.item_off),
            None if packed.kind is None else _ring_pin(packed.kind))


def _note_shape(column):
    """Return (ndim, length) of a note column without exporting a pinned one."""
    if isinstance(column, _PinnedColumn):
        return 1, len(column)
    host = np.asarray(column)
    return host.ndim, host.shape[0]


def _report_note_columns(packed):
    """Pin packed notes for the report writer.

    Parameters
    ----------
    packed : PackedNotes or None
        The notes in the writer's flat form.

    Returns
    -------
    tuple or None
        The item count and the pinned note columns, or None for no notes.
    """
    from davinci.writer.notes import PackedNotes

    if packed is None:
        return None
    fields = packed._writer_fields() if type(packed) is PackedNotes else packed
    shapes = [_note_shape(c) for c in (fields.text, fields.note_off, fields.item_off)]
    for ndim, _ in shapes:
        if ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {ndim})")
    if shapes[1][1] == 0 or shapes[2][1] == 0:
        raise IndexError("Out of bounds on buffer access (axis 0)")
    kind = fields.kind
    if kind is not None:
        ndim, length = _note_shape(kind)
        if length == 0:
            kind = None
        elif ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {ndim})")
    return (packed.count, _ring_pin(fields.text), _ring_pin(fields.note_off), _ring_pin(fields.item_off),
            None if kind is None else _ring_pin(kind))


_report_widths = (np.dtype(np.int32), np.dtype(np.int64))


def _report_pair_refusal(columns):
    """Return the refusal for edge-pair coordinate columns, or None when they are consistent."""
    if any(c.ndim != 1 or c.shape[0] != columns[0].shape[0] for c in columns[1:9]):
        return ValueError("edge-pair report columns must be equal one-dimensional arrays")
    if not any(all(c.dtype == t for c in columns[1:9]) for t in _report_widths):
        return TypeError("edge-pair coordinates must share int32 or int64 width")
    return None


def _report_array_columns(str kind, tuple columns, flags=None):
    """Pin the public array columns of a bulk report write.

    Parameters
    ----------
    kind : str
        "polygon" (cells, ring offsets, vertex offsets, xs, ys), "edge" (cells, x1, y1, x2, y2)
        or "pair" (cells, eight endpoint columns, then the symmetric flags).
    columns : tuple of numpy.ndarray
        The columns after dtype conversion.
    flags : callable, optional
        For "pair": builds the flag column, called only after the coordinate columns pass.

    Returns
    -------
    tuple
        One pinned column per input column, including the flags.

    Raises
    ------
    TypeError, ValueError
        On columns the writer cannot take, in the order the writer checks them.
    """
    if flags is not None:
        refusal = _report_pair_refusal(columns)
        if refusal is not None:
            raise refusal
        columns = (*columns, flags())
    polygon = kind == "polygon"
    coordinates = columns[3:] if polygon else columns[1:9]
    if all(c.ndim == 1 for c in columns) and all(c.dtype in _report_widths for c in coordinates):
        return tuple(_ring_pin(c) for c in columns)
    if polygon:
        cells, ring_off, _, x, y = columns
        if x.dtype != y.dtype or x.dtype not in _report_widths:
            raise TypeError("xs/ys must both be int32 or both int64")
        if ring_off.shape[0] != cells.shape[0] + 1:
            raise ValueError("ring_off must have n_poly + 1 entries")
        for column in columns:
            if column.ndim != 1:
                raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {column.ndim})")
    elif kind == "edge":
        if any(c.ndim != 1 or c.shape[0] != columns[0].shape[0] for c in columns[1:]):
            raise ValueError("edge report columns must be equal one-dimensional arrays")
        raise TypeError("edge coordinates must share int32 or int64 width")
    else:
        raise _report_pair_refusal(columns[:9]) or ValueError("edge-pair symmetric flags must be one per pair")
    raise RuntimeError("report columns refused without a reason")
