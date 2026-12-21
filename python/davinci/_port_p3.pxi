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
"""Compiled selections and measurements over complete native columns."""

include "_port_p3_columns.pxi"


cdef P3Window _p3_window(lo, hi, bint inclusive, bint negate):
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    return window


def port_p3_audited_filter(HierMergeAudit audit, owners, rows, str measure,
                          lo=None, hi=None, bint inclusive=False, bint negate=False, *, bint _owned=False):
    """Select stored rows from native audit columns, or signal mixed image verdicts."""
    cdef _P3Input cells = _p3_input(owners)
    cdef _P3Input selected = _p3_input(rows)
    cdef vector[int64_t] out
    cdef string name = measure.encode()
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    with nogil:
        out = p3_audited_filter(audit._impl[0], cells.data.rows, selected.data.rows, name, window)
    return _p3_result(out, _owned)


def port_p3_audited_ratio(HierMergeAudit audit, rows, bint area, double lo, double hi,
                         bint empty, bint whole, bint negate, *, bint _owned=False):
    """Retain the stored ratio adapter's uncertainty gate in compiled code."""
    cdef _P3Input selected = _p3_input(rows)
    cdef vector[int64_t] out
    with nogil:
        out = p3_audited_ratio(audit._impl[0], selected.data.rows, area, lo, hi, empty, whole, negate)
    return _p3_result(out, _owned)


def port_p3_audited_lengths_any(HierMergeAudit audit, rows, lo, hi,
                               bint inclusive, bint negate):
    """Decide whether any stored rectangle side survives a deferred length window."""
    cdef _P3Input selected = _p3_input(rows)
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    cdef cppbool out
    with nogil:
        out = p3_audited_lengths_any(audit._impl[0], selected.data.rows, window)
    return bool(out)


def port_p3_window_mask(values, lo, hi, bint inclusive=False, bint negate=False, *, bint _owned=False):
    """Compare one integer column against an exact scalar window without array arithmetic."""
    cdef _P3Input column = _p3_input(values)
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    cdef vector[uint8_t] out
    with nogil:
        out = p3_window_mask(column.data.rows, window)
    return _p3_mask(out, _owned)


def port_p3_square_rings(x, y, sizes, *, bint _owned=False):
    """Test raw four-corner rings, retaining degeneracies and redundant vertices."""
    cdef _P3Input xs = _p3_input(x)
    cdef _P3Input ys = _p3_input(y)
    cdef _P3Input counts = _p3_input(sizes)
    cdef vector[uint8_t] out
    with nogil:
        out = p3_square_rings(xs.data.rows, ys.data.rows, counts.data.rows)
    return _p3_mask(out, _owned)


def port_p3_grids_aligned(columns, int64_t gx, int64_t gy):
    """Check every placement offset and array step against both marker grids."""
    cdef _P3Inputs values = _p3_inputs(columns)
    cdef cppbool out
    with nogil:
        out = p3_grids_aligned(values.views, gx, gy)
    return bool(out)


def port_p3_filter(Region region, str measure, lo=None, hi=None,
                   bint inclusive=False, bint negate=False, *, bint _owned=False):
    """Return passing row positions; bounds are exact integer or rational strings."""
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    cdef string name = measure.encode()
    cdef vector[int64_t] out
    with nogil:
        out = p3_filter(region._impl.get()[0], name, window)
    return _p3_result(out, _owned)


def port_p3_keyhole_exports():
    """Return the keyhole-ring exports the p3 filter / total made since load -- scaling tests."""
    return p3_keyhole_export_count()


def port_p3_total(Region region, str measure):
    """Return the exact native total as a small Python integer."""
    cdef string name = measure.encode(), out
    with nogil:
        out = p3_total(region._impl.get()[0], name)
    return int(<bytes>out)


def port_p3_cell_frame_total(Region region, owners, variant_cell, cell_multiplicity, str measure):
    """Exact total of a per-row measure taken in each row's cell frame, once per image."""
    cdef _P3Input o = _p3_input(owners)
    cdef _P3Input vc = _p3_input(variant_cell)
    cdef _P3Input m = _p3_input(cell_multiplicity)
    cdef string name = measure.encode(), out
    with nogil:
        out = p3_cell_frame_total(region._impl.get()[0], o.data.rows, vc.data.rows, m.data.rows, name)
    return int(<bytes>out)


def port_p3_relation(Region primary, Region secondary, str mode,
                     int64_t lo=1, int64_t hi=9223372036854775807,
                     bint negate=False, subject_ids=None, argument_ids=None,
                     bint independent_argument=False, bint _reference=False, *, bint _owned=False,
                     int64_t lane_budget=0, int64_t lane_min_rings=0, int64_t lane_min_join=16384):
    """Select whole receiver polygons, including independent raw rows.

    ``lane_budget`` / ``lane_min_rings`` / ``lane_min_join`` are a relation's
    device lane options (``davinci._cppgpu.relations_request``) for the area
    test ``inside`` starts from (``port::p3::relation_with_lane``); a
    ``lane_min_rings`` of 0 (the default) keeps every step on the CPU. The
    rows are the same either way.
    """
    cdef string name = mode.encode()
    cdef _P3Input ids_a = _P3Input(), ids_b = _P3Input()
    if subject_ids is not None:
        ids_a, ids_b = _p3_input(subject_ids), _p3_input(argument_ids)
    cdef vector[int64_t] out
    with nogil:
        if _reference:
            out = p3_relation_reference(primary._impl.get()[0], secondary._impl.get()[0],
                                       name, lo, hi, negate, ids_a.data.rows, ids_b.data.rows, independent_argument)
        elif lane_min_rings > 0:
            out = p3_relation_with_lane(primary._impl.get()[0], secondary._impl.get()[0],
                                        name, lo, hi, negate, ids_a.data.rows, ids_b.data.rows, independent_argument,
                                        lane_budget, lane_min_rings, lane_min_join)
        else:
            out = p3_relation(primary._impl.get()[0], secondary._impl.get()[0],
                              name, lo, hi, negate, ids_a.data.rows, ids_b.data.rows, independent_argument)
    return _p3_result(out, _owned)


def port_p3_grid(Region region, int64_t gx, int64_t gy, bint raw=False, *, bint _owned=False):
    """Return whole-column off-grid point markers at the run's full width."""
    cdef vector[int64_t] out
    with nogil:
        out = p3_grid(region._impl.get()[0], gx, gy, raw)
    return _p3_result(out, _owned, True)


def port_p3_merged_corners(Region region, double lo, double hi, bint negate=False, *, bint _owned=False):
    """Return a merged layer's corner edge pairs in one walk over its merged rings.

    Parameters
    ----------
    region : Region
        The merged layer (merged first if it is not yet).
    lo, hi : float
        The interior-angle window ``[lo, hi)`` in degrees, clamped to
        ``[0, 360]``; ``hi`` below ``lo`` keeps nothing.
    negate : bool
        Keep the corners outside the window instead.

    Returns
    -------
    tuple of numpy.ndarray
        ``(first, second)``, each ``(n, 4)`` int64: the edge into corner i
        and the edge out of it, clockwise.
    """
    cdef P3CornerRows out
    with nogil:
        out = p3_merged_corners(region._impl.get()[0], lo, hi, negate)
    return _p3_result(out.first, _owned, True), _p3_result(out.second, _owned, True)


def port_p3_corners(Region region, lower, upper, bint negate=False, bint raw=True, *, bint _owned=False):
    """Evaluate exact corner comparisons over an explicitly raw layer's rows (raw must be true)."""
    cdef P3CornerBound lo, hi
    lo.upper, lo.constant, lo.p, lo.q = lower
    hi.upper, hi.constant, hi.p, hi.q = upper
    cdef P3CornerRows out
    with nogil:
        out = p3_corners(region._impl.get()[0], lo, hi, negate, raw)
    return _p3_result(out.first, _owned, True), _p3_result(out.second, _owned, True)


def port_p3_combine(mine, conditions, int mode, *, bint _owned=False):
    """Combine row identities in compiled code; mode is all, any or none."""
    cdef _P3Input a = _p3_input(mine)
    cdef _P3Inputs sets = _p3_inputs(conditions)
    cdef vector[int64_t] out
    with nogil:
        out = p3_combine(a.data.rows, sets.views, mode)
    return _p3_result(out, _owned)


def port_p3_complement(int64_t size, rows, *, bint _owned=False):
    """Return the complement of a checked ascending row index."""
    cdef _P3Input selected = _p3_input(rows)
    cdef vector[int64_t] out
    with nogil:
        out = p3_complement(size, selected.data.rows)
    return _p3_result(out, _owned)


def port_p3_checked(int64_t size, rows, where="select", *, bint _owned=False):
    """Validate the public integer index without Python row arithmetic."""
    if isinstance(rows, str):
        raise TypeError("new(): invalid data type 'str'")
    if rows is None:
        raise RuntimeError("Could not infer dtype of NoneType")
    cdef _P3Input selected
    cdef _PinnedColumn token
    if isinstance(rows, _PinnedColumn):
        token = rows
        if token.span.length() and token.span.kind() in (ColumnKind.Float64, ColumnKind.Bool, ColumnKind.UInt64):
            token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
            raise TypeError(f"{where}: reference indices must use an integer dtype")
        selected = _p3_input(rows)
    else:
        values = np.asarray(_p3_argument(rows))
        if values.ndim != 1:
            raise ValueError(f"{where}: a reference array is one-dimensional, got shape {values.shape}")
        if values.size and (values.dtype.kind not in "iu" or values.dtype == np.dtype("uint64")):
            raise TypeError(f"{where}: reference indices must use an integer dtype")
        selected = _p3_input(values)
    cdef vector[int64_t] out
    try:
        with nogil:
            out = p3_checked(size, selected.data.rows)
    except ValueError as exc:
        raise ValueError(str(exc).replace("select:", f"{where}:")) from exc
    return _p3_result(out, _owned)


def port_p3_agreed(int64_t size, source, rows, *, bint _owned=False):
    """Reduce image verdicts to stored rows, or a disagreement sentinel."""
    cdef _P3Input origins = _p3_input(source)
    cdef _P3Input selected = _p3_input(rows)
    cdef vector[int64_t] out
    with nogil:
        out = p3_agreed(size, origins.data.rows, selected.data.rows)
    return _p3_result(out, _owned)


def port_p3_constant(int64_t size, int64_t value, *, bint _owned=False):
    """Create one native metadata column."""
    cdef vector[int64_t] out
    with nogil:
        out = constant_column(size, value)
    return _p3_result(out, _owned)


def port_p3_occurrence_ids(rows, int64_t stride, *, bint _owned=False):
    """Combine stored-row identity and its placement ordinal."""
    cdef _P3Input source = _p3_input(rows)
    cdef vector[int64_t] out
    with nogil:
        out = p3_occurrence_ids(source.data.rows, stride)
    return _p3_result(out, _owned)


def port_p3_indexed_owners(offsets, owners, rows=None, *, bint _owned=False):
    """Map implicit edge positions to stored polygon variants."""
    cdef _P3Input starts = _p3_input(offsets)
    cdef _P3Input variants = _p3_input(owners)
    cdef bint all_rows = rows is None
    cdef _P3Input selected = _P3Input() if all_rows else _p3_input(rows)
    cdef vector[int64_t] out
    with nogil:
        out = p3_indexed_owners(starts.data.rows, variants.data.rows, selected.data.rows, all_rows)
    return _p3_result(out, _owned)


cdef class _PinnedLabels:
    """The immutable text vector and the layer memory that owns its tables."""

    def __dealloc__(self):
        # LayerMemory trims the retired allocation when its last export goes.
        self.admitted = TextColumn()

    def __call__(self):
        if self.labels == NULL:
            raise ValueError("unbound label source")
        return export_read_strings(self.labels[0])

    cdef void prepare(self) except *:
        if self.ready:
            return
        normalize_read_labels(self.labels[0], self.normalized)
        if not self.normalized.empty():
            self.labels = &self.normalized
        self.ready = True


cdef object pinned_labels(const vector[string]* labels, object owner):
    cdef _PinnedLabels source = _PinnedLabels.__new__(_PinnedLabels)
    source.labels = labels
    source.owner = owner
    return source


cdef object pinned_labels_v1(object owner, const TextColumn& words):
    cdef _PinnedLabels source = _PinnedLabels.__new__(_PinnedLabels)
    source.admitted = words
    source.labels = source.admitted.data()
    source.owner = owner
    return source


cdef _PinnedLabels _pinned_source(array):
    from davinci.arrays import TextArray
    cdef _PinnedLabels source
    if type(array) is TextArray and array._text_cache is None and type(array._strings) is _PinnedLabels:
        source = array._strings
        if source.labels != NULL:
            source.prepare()
            return source
    return None


def _p3_matching_array(array, pattern, glob, negate, *, bint _owned=False):
    """Admit labels before flags or pattern callbacks can expose and edit the list."""
    cdef _PinnedLabels source = _pinned_source(array)
    if source is None:
        return port_p3_matching(array.text, pattern, glob, negate, _owned=_owned)
    return _p3_match(source, pattern, glob, negate, array, _owned)


def port_p3_matching(texts, pattern=None, bint glob=True, bint negate=False, *, bint _owned=False):
    """Match caller-provided strings in their iteration order."""
    return _p3_match(texts, pattern, glob, negate, None, _owned)


cdef object _p3_match(texts, pattern, bint glob, bint negate, array, bint owned):
    if glob and pattern is not None:
        if "{" in pattern or "}" in pattern:
            raise ValueError("texts: brace alternation is unsupported")
        pattern = _p3_glob_regex(pattern)
    cdef vector[string] strings
    cdef const vector[string]* data = &strings
    if array is not None and array._text_cache is None:
        data = (<_PinnedLabels>texts).labels
    else:
        if array is not None:
            texts = array.text
        last = import_label_strings(texts, strings)
    cdef string want = b"" if pattern is None else pattern.encode("utf8")
    cdef bint all_rows = pattern is None
    cdef vector[int64_t] out
    with nogil:
        out = p3_matching(data[0], want, all_rows, glob, negate)
    return _p3_result(out, owned)


def _p3_glob_regex(pattern):
    """Translate one scalar glob to a Unicode C++ regex with newline-safe dots."""
    import fnmatch
    source = fnmatch.translate(pattern)[4:-3].replace("(?>", "(?:")
    result = []
    in_class, first = False, False
    i = 0
    while i < len(source):
        char = source[i]
        if char == "\\":
            result.append(source[i:i+2])
            i += 2
            if in_class:
                first = False
            continue
        if not in_class and char == "[":
            in_class, first = True, True
        elif in_class:
            if char == "]" and not first:
                in_class = False
            elif char == "]":
                char = "\\]"
            if char != "^" or not first:
                first = False
        elif char == ".":
            char = "[\\s\\S]"
        result.append(char)
        i += 1
    return "".join(result)


cdef object _p3_typed_result(vector[int64_t]& values, column, bint owned):
    # A foreign converter may change the source dtype during the gather.
    dtype = _p3_original_dtype(column)
    if owned and dtype.isnative and dtype.name in _column_kinds:
        fmt = _gather_dtype(dtype).char.encode("ascii")
        return _p3_handle(take_as(values, <ColumnKind><int>_column_kinds[dtype.name]), False, fmt)
    return _take64(values).astype(dtype, copy=False)


cdef object _p3_gather_admitted(_P3Input source, column, P3RowView rows, bint owned):
    cdef vector[int64_t] out
    cdef ColumnKind kind
    cdef TypedSpan result
    cdef Py_buffer dest
    if ((type(column) is np.ndarray and (owned or np.empty is _property_empty)) or
            (owned and isinstance(column, (_PinnedColumn, _RecordColumn)))):
        dtype = _p3_original_dtype(column)
        if dtype.isnative and dtype.name in _column_kinds:
            kind = <ColumnKind><int>_column_kinds[dtype.name]
            dtype = _gather_dtype(dtype)
            if not owned:
                array = np.empty(rows.size(), dtype=dtype)
                PyObject_GetBuffer(array, &dest, PyBUF_WRITABLE)
                try:
                    with nogil:
                        export_gather(source.data.rows, rows, kind, dest.buf)
                finally:
                    PyBuffer_Release(&dest)
                return array
            with nogil:
                result = gather_as(source.data.rows, rows, kind)
            return _p3_handle(result, False, dtype.char.encode("ascii"))
    with nogil:
        out = gather_values(source.data.rows, rows)
    return _p3_typed_result(out, column, owned)


cdef object _p3_gather_input(column, P3RowView rows, bint owned):
    return _p3_gather_admitted(_p3_input(column, True), column, rows, owned)


def port_p3_gather(column, rows, *, bint _owned=False):
    """Compose checked row identities or coordinate columns in their source dtype."""
    cdef _P3Input source = _p3_input(column, True)
    cdef _P3Input selected = _p3_input(rows, True)
    return _p3_gather_admitted(source, column, selected.data.rows, _owned)


cdef bint _p3_plain_column(column):
    column = _p3_argument(column)
    return (isinstance(column, _PinnedColumn) or
            (type(column) is np.ndarray and column.dtype.kind in "biuf"))


def port_p3_points(x, y, owners, rows, *, bint _owned=False):
    """Gather selected labels and provide native one-point ring metadata."""
    cdef _P3Input selected = _p3_input(rows, True)
    cdef pair[vector[int64_t], vector[int64_t]] windows
    with nogil:
        windows = point_metadata(selected.data.rows.size())
    if _p3_plain_column(rows) and _p3_plain_column(x) and _p3_plain_column(y) and _p3_plain_column(owners):
        return (_p3_gather_input(x, selected.data.rows, _owned), _p3_gather_input(y, selected.data.rows, _owned),
                _p3_result(windows.first, _owned), _p3_result(windows.second, _owned),
                _p3_gather_input(owners, selected.data.rows, _owned))
    # External converters can supply different selections to each coordinate.
    return (port_p3_gather(x, rows, _owned=_owned), port_p3_gather(y, rows, _owned=_owned),
            _p3_result(windows.first, _owned), _p3_result(windows.second, _owned),
            port_p3_gather(owners, rows, _owned=_owned))


def port_p3_boxes(x, y, int64_t grow, *, bint _owned=False):
    """Box placed label points in their final frame, with exact bounds checks."""
    cdef _P3Input px = _p3_input(x, True)
    cdef _P3Input py = _p3_input(y, True)
    cdef CRingStream out
    cdef TypedSpan boxed_x, boxed_y, counts
    if (_p3_plain_column(x) and _p3_plain_column(y) and
            _p3_original_dtype(x) == np.int32 and _p3_original_dtype(y) == np.int32):
        with nogil:
            label_boxes32(px.data.rows, py.data.rows, grow, boxed_x, boxed_y, counts)
        result = _p3_handle(boxed_x), _p3_handle(boxed_y), _p3_handle(counts, numpy_dtype=True)
        return result if _owned else (result[0].export(), result[1].export(), result[2].export())
    with nogil:
        out = p3_label_boxes(px.data.rows, py.data.rows, grow)
    return _p3_typed_result(out.x, x, _owned), _p3_typed_result(out.y, y, _owned), _p3_result(out.sizes, _owned)


def port_p3_weighted_count(owners, cells, multiplicity):
    """Sum native placement multiplicities without expanding geometry."""
    cdef _P3Input owner = _p3_input(owners, True)
    cdef _P3Input cell = _p3_input(cells, True)
    cdef _P3Input mult = _p3_input(multiplicity, True)
    cdef int64_t total
    with nogil:
        total = count_placements(owner.data.rows, cell.data.rows, mult.data.rows)
    return total


def port_p3_expression_runs(bint reset=False):
    """Predicates evaluated on typed numeric columns and on the general columns since the last reset, for the tests."""
    return {"numeric": p3_expression_runs(True, reset), "general": p3_expression_runs(False, reset)}


cdef PairRows _p3_pairs(object array, bint plain):
    """Borrow an unpublished facade while ordinary scalar bounds are parsed."""
    from davinci.arrays import EdgePairArray
    from davinci._runcontext import coord_width

    cdef PairRows native
    if plain and type(array) is EdgePairArray and type(array._native_pairs) is PairRows:
        native = array._native_pairs
        size = array.size
        dtype = coord_width(array.dtype, "native edge pairs")
        if array._native_pairs is native and size == native.size and dtype == native.dtype:
            return native
    return PairRows.from_array(array)


cdef bint _p3_direction_arguments(value):
    return ((type(value) is tuple or type(value) is list) and len(value) >= 2 and
            type(value[0]) is int and type(value[1]) is int)


def port_p3_pair_length(array, lo, hi, bint inclusive, bint negate, bint both, *, bint _owned=False):
    """Window both edge sides natively; negate each before combining."""
    plain = (lo is None or type(lo) in (str, int, float)) and (hi is None or type(hi) in (str, int, float))
    cdef PairRows pairs = _p3_pairs(array, plain)
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    cdef CP4PairView columns = pairs._coords.view()
    cdef vector[int64_t] out
    if pairs._coords.packed_data() != NULL:
        # A pair facade can expose writable views of a packed block.
        out = p3_pair_length(columns, window, both)
    else:
        with nogil:
            out = p3_pair_length(columns, window, both)
    return _p3_result(out, _owned)


def port_p3_pair_angle_limit(array):
    """Return the run's own rational-direction precision bound."""
    cdef PairRows pairs = _p3_pairs(array, True)
    cdef CP4PairView columns = pairs._coords.view()
    cdef int64_t limit
    if pairs._coords.packed_data() != NULL:
        limit = p3_pair_angle_limit(columns)
    else:
        with nogil:
            limit = p3_pair_angle_limit(columns)
    return int(limit)


def port_p3_pair_angle(array, lower, upper, bint exact, bint negate,
                        bint lower_all, bint upper_all, bint lower_none, bint upper_none, *, bint _owned=False):
    """Test integer direction cross products over every pair row."""
    cdef PairRows pairs = _p3_pairs(array, _p3_direction_arguments(lower) and _p3_direction_arguments(upper))
    cdef int64_t lx = lower[0], ly = lower[1], hx = upper[0], hy = upper[1]
    cdef CP4PairView columns = pairs._coords.view()
    cdef vector[int64_t] out
    if pairs._coords.packed_data() != NULL:
        out = p3_pair_angle(columns, lx, ly, hx, hy, exact, negate,
                            lower_all, upper_all, lower_none, upper_none)
    else:
        with nogil:
            out = p3_pair_angle(columns, lx, ly, hx, hy, exact, negate,
                                lower_all, upper_all, lower_none, upper_none)
    return _p3_result(out, _owned)


def port_p3_implicit(starts, sizes, rows, *, bint _owned=False):
    """Map checked edge positions through the stored polygon windows."""
    cdef _P3Input first = _p3_input(starts, True)
    # The two native passes must use the same sizes across external row admission.
    cdef _P3Input counts = _p3_input(sizes, True, True)
    cdef int64_t total = implicit_size(first.data, counts.data)
    selected = port_p3_checked(total, rows, "select_edges", _owned=True)
    cdef _P3Input picked = _p3_input(selected)
    cdef vector[int64_t] out
    with nogil:
        out = implicit_rows(first.data, counts.data, picked.data)
    return _p3_result(out, _owned)


def port_p3_edge_relation(Edges primary, other, str mode, int64_t lo=1,
                          int64_t hi=9223372036854775807, bint negate=False):
    """Run counted edge relations using the native shared relation engine."""
    cdef int which = 0 if mode == "inside" else 1 if mode == "outside" else 2
    cdef unique_ptr[CEdgeSet] out
    cdef Edges argument_edges
    cdef Region argument_region
    if isinstance(other, Edges):
        argument_edges = other
        with nogil:
            out = p3_edges_edges(primary._impl.get()[0], argument_edges._impl.get()[0], which, lo, hi, negate)
    else:
        argument_region = other
        with nogil:
            out = p3_edges_polygons(primary._impl.get()[0], argument_region._impl.get()[0], which, lo, hi, negate)
    return Edges.wrap(move(out), primary.layer_key)


def port_p3_pair_edges(array, uint32_t key):
    """Export both pair sides as native edges without Python row expansion."""
    cdef PairRows pairs = _p3_pairs(array, True)
    cdef CP4PairView columns = pairs._coords.view()
    cdef unique_ptr[CEdgeSet] out
    if pairs._coords.packed_data() != NULL:
        out = p4_pair_edges(key, columns)
    else:
        with nogil:
            out = p4_pair_edges(key, columns)
    return Edges.wrap(move(out), key)


def port_p3_region_edge_relation(Region primary, Edges secondary,
                                 int64_t lo=1, int64_t hi=9223372036854775807, bint negate=False, *, bint _owned=False):
    """Select polygons by counted edge contacts using native owner masks."""
    cdef vector[int64_t] out
    with nogil:
        out = p3_polygons_edges(primary._impl.get()[0], secondary._impl.get()[0], lo, hi, negate)
    return _p3_result(out, _owned)


def port_p3_edge_angle_limit(Edges edges):
    """Return the native normalized direction's scalar precision budget."""
    cdef int64_t out
    with nogil:
        out = p3_edge_angle_limit(edges._impl.get()[0])
    return int(out)


def port_p3_edge_angle(Edges edges, lower, upper, bint exact=False,
                        bint negate=False, bint absolute=False, int family=0, *, bint _owned=False):
    """Select exact normalized directions with integer cross/dot products."""
    cdef int64_t lx = lower[0], ly = lower[1], hx = upper[0], hy = upper[1]
    cdef vector[int64_t] out
    with nogil:
        out = p3_edge_angle(edges._impl.get()[0], lx, ly, hx, hy, exact, negate, absolute, family)
    return _p3_result(out, _owned)


def port_p3_raw_area(x, y, sizes, starts, bint guard_total=True):
    """Apply the scalar area's native ring guards before any geometry conversion."""
    cdef _P3Input px = _p3_input(x, True), py = _p3_input(y, True)
    cdef _P3Input count = _p3_input(sizes, True), first = _p3_input(starts, True)
    cdef int width = _p3_original_dtype(x).itemsize * 8
    cdef pair[string, cppbool] out
    with nogil:
        out = p3_raw_area(px.data.rows, py.data.rows, first.data.rows, count.data.rows, width, guard_total)
    return int(<bytes>out.first), bool(out.second)


def port_p3_image_totals(Region region):
    """Reduce count and doubled area from rounded image vertices in C++."""
    cdef pair[string, string] out
    with nogil:
        out = p3_image_totals(region._impl.get()[0])
    return int(<bytes>out.first), int(<bytes>out.second)


cdef P3RowView _p3_weight_column(value, list held) except *:
    cdef _P3Input column = _p3_input(value)
    held.append(column)
    return column.data.rows


cdef void _p3_magnitudes(P3WeightPlan& plan, value, CheckedView& pin, vector[double]& saved) except *:
    cdef _PinnedColumn token
    if isinstance(value, _PinnedColumn):
        token = value
        pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        plan.bind_magnitudes(pin.data, pin.length, pin.stride * <ptrdiff_t>pin.width,
                             _pin_buffer_types[<int>pin.kind])
    else:
        if type(value) is np.ndarray and value.ndim == 1 and value.dtype.kind in "buif":
            saved = _p1_doubles(value)
        else:
            saved = value
        plan.bind_magnitudes(saved.data(), saved.size(), sizeof(double), _pin_buffer_types[<int>ColumnKind.Float64])


def port_p3_weighted_totals(Region region, owners, plan):
    """Reduce stored row counts and magnification-weighted doubled area in C++."""
    cdef list held = []
    cdef P3WeightPlan p
    p.cell = _p3_weight_column(plan["cell_of"], held)
    p.level = _p3_weight_column(plan["level"], held)
    p.mult = _p3_weight_column(plan["_flat_multiplicity"], held)
    p.sp = _p3_weight_column(plan["s_parent"], held)
    p.sr = _p3_weight_column(plan["s_ref_ct"], held)
    p.ap = _p3_weight_column(plan["a_parent"], held)
    p.ar = _p3_weight_column(plan["a_ref_ct"], held)
    p.ac = _p3_weight_column(plan["a_cols"], held)
    p.an = _p3_weight_column(plan["a_rows"], held)
    cdef CheckedView pin
    cdef vector[double] saved_mag
    _p3_magnitudes(p, plan["ct_mag"], pin, saved_mag)
    p.top = plan["top"]
    cdef _P3Input owner = _p3_input(owners)
    cdef pair[string, string] out
    with nogil:
        out = p3_weighted_totals(region._impl.get()[0], owner.data.rows, p)
    return int(<bytes>out.first), int(<bytes>out.second)


def port_p3_payload_map(Region source, Region merged, props=None, nets=None, *, bint _owned=False):
    """Join stored payloads by native components, then align them to merged rows."""
    cdef P3PayloadMap mapping
    cdef bint want_nets = nets is not None
    cdef NumericProps columns, joined, chosen
    with nogil:
        mapping.locate(source._impl.get()[0], merged._impl.get()[0], want_nets)
    merged_props = None
    if props is not None:
        columns = NumericProps.from_props(props, source.count(), numeric_only=False)
        if columns.size != mapping.groups.size():
            raise NotImplementedError("merged payloads require placed source attribution")
        if _plain_property_store(columns):
            chosen = NumericProps(mapping.labels.size())
            mapping.properties(columns._store, source.count(), chosen._store)
            merged_props = _p2_property_wrap(chosen) if type(columns) is P2Props else chosen
        elif type(columns) is NumericProps or type(columns) is P2Props:
            joined = columns._join_groups(mapping.groups.data(), mapping.groups.size(), source.count())
            chosen = _p8_gather_properties(joined, _p8_indices(mapping.labels.data(), mapping.labels.size()), False)
            merged_props = _p2_property_wrap(chosen) if type(columns) is P2Props else chosen
        else:
            merged_props = columns.join_max(_take64(mapping.groups), source.count()).select(_take64(mapping.labels))
    merged_nets = None if not want_nets else _p3_gather_input(nets, mapping.net_indices(), _owned)
    return merged_props, merged_nets


def port_p3_relation_work():
    """Return cumulative index and candidate-ring work for scaling tests."""
    return p3_relation_work_count(), p3_relation_dense_query_count()


def port_p3_inside_exact_pairs():
    """Return the cumulative exact containment pair tests of ``inside`` (scaling tests)."""
    return p3_inside_exact_pair_count()


def port_p3_inside_cut_flag_builds():
    """Return the cumulative merged rings whose cut flags the deep ``inside`` built (scaling tests).

    Once per ring that some candidate pair names, not once per pair: a ring
    met by many copies is read for its keyhole cuts once.
    """
    return p3_inside_cut_flag_build_count()


def port_p3_inside_area_answers():
    """Return how many ``inside`` relations the area test answered (route proof in tests)."""
    return p3_inside_area_answer_count()


def port_p3_relation_whole_answers():
    """Return how many merged relations one whole-layer call answered (route proof in tests)."""
    return p3_relation_whole_answer_count()


def port_p3_deep_inside(x, y, sizes, frame, pid, int64_t subject_rows, bint negate=False, *, bint _owned=False):
    """Deep ``inside`` over resolved combined copies in one compiled call.

    Returns
    -------
    tuple
        (subject copy positions, positions in that list of the passing copies), int64.
    """
    cdef _P3Input xx = _p3_input(x, True), yy = _p3_input(y, True)
    cdef _P3Input ss = _p3_input(sizes, True)
    cdef _P3Input ff = _p3_input(frame, True), pp = _p3_input(pid, True)
    cdef pair[vector[int64_t], vector[int64_t]] got
    with nogil:
        got = p3_deep_inside_copies(xx.data.rows, yy.data.rows, ss.data.rows, ff.data.rows, pp.data.rows,
                                    subject_rows, negate)
    return _p3_result(got.first, _owned), _p3_result(got.second, _owned)
