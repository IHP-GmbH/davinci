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

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    cdef cppclass P3Window "davinci::port::p3::Window":
        string lo
        string hi
        cppbool inclusive
        cppbool negate
    vector[int64_t] p3_filter "davinci::port::p3::filter"(CPolygonSet&, const string&, const P3Window&) except + nogil
    string p3_total "davinci::port::p3::total"(CPolygonSet&, const string&) except + nogil
    string p3_cell_frame_total "davinci::port::p3::cell_frame_total"(
        CPolygonSet&, const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        const string&) except + nogil
    vector[int64_t] p3_relation "davinci::port::p3::relation"(CPolygonSet&, CPolygonSet&, const string&, int64_t, int64_t, cppbool, const vector[int64_t]&, const vector[int64_t]&, cppbool) except + nogil
    vector[int64_t] p3_relation_reference "davinci::port::p3::relation_reference"(CPolygonSet&, CPolygonSet&, const string&, int64_t, int64_t, cppbool, const vector[int64_t]&, const vector[int64_t]&, cppbool) except + nogil
    vector[int64_t] p3_combine "davinci::port::p3::combine"(const vector[int64_t]&, const vector[vector[int64_t]]&, int) except + nogil
    vector[int64_t] p3_complement "davinci::port::p3::complement"(int64_t, const vector[int64_t]&) except + nogil
    vector[int64_t] p3_checked "davinci::port::p3::checked_rows"(int64_t, const vector[int64_t]&) except + nogil
    vector[int64_t] p3_agreed "davinci::port::p3::agreed_rows"(int64_t, const vector[int64_t]&, const vector[int64_t]&) except + nogil
    vector[int64_t] p3_occurrence_ids "davinci::port::p3::occurrence_ids"(const vector[int64_t]&, int64_t) except + nogil
    vector[int64_t] p3_indexed_owners "davinci::port::p3::indexed_owners"(const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&, cppbool) except + nogil
    CRingStream p3_label_boxes "davinci::port::p3::label_boxes"(const int64_t*, const int64_t*, size_t, int64_t) except + nogil
    cdef cppclass P3CornerBound "davinci::port::p3::CornerBound":
        cppbool upper
        int constant
        int64_t p
        int64_t q
    cdef cppclass P3CornerRows "davinci::port::p3::CornerRows":
        vector[int64_t] first
        vector[int64_t] second
    vector[int64_t] p3_grid "davinci::port::p3::grid_points"(CPolygonSet&, int64_t, int64_t, cppbool) except + nogil
    P3CornerRows p3_corners "davinci::port::p3::corners"(CPolygonSet&, const P3CornerBound&, const P3CornerBound&, cppbool, cppbool) except + nogil
    P3CornerRows p3_merged_corners "davinci::port::p3::merged_corners"(CPolygonSet&, double, double, cppbool) except + nogil
    vector[int64_t] p3_audited_filter "davinci::port::p3::audited_filter"(const CMergeAudit&, const vector[int64_t]&, const vector[int64_t]&, const string&, const P3Window&) except + nogil
    vector[int64_t] p3_audited_ratio "davinci::port::p3::audited_ratio"(const CMergeAudit&, const vector[int64_t]&, cppbool, double, double, cppbool, cppbool, cppbool) except + nogil
    cppbool p3_audited_lengths_any "davinci::port::p3::audited_lengths_any"(const CMergeAudit&, const vector[int64_t]&, const P3Window&) except + nogil
    vector[uint8_t] p3_window_mask "davinci::port::p3::window_mask"(const vector[int64_t]&, const P3Window&) except + nogil
    vector[uint8_t] p3_square_rings "davinci::port::p3::square_rings"(const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&) except + nogil
    cppbool p3_grids_aligned "davinci::port::p3::grids_aligned"(const vector[vector[int64_t]]&, int64_t, int64_t) except + nogil


cdef P3Window _p3_window(lo, hi, bint inclusive, bint negate):
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    return window


def port_p3_audited_filter(HierMergeAudit audit, owners, rows, str measure,
                          lo=None, hi=None, bint inclusive=False, bint negate=False):
    """Select stored rows from native audit columns, or signal mixed image verdicts."""
    cdef vector[int64_t] cells = owners, selected = rows, out
    cdef string name = measure.encode()
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    with nogil:
        out = p3_audited_filter(audit._impl[0], cells, selected, name, window)
    return _copy64(out)


def port_p3_audited_ratio(HierMergeAudit audit, rows, bint area, double lo, double hi,
                         bint empty, bint whole, bint negate):
    """Retain the stored ratio adapter's uncertainty gate in compiled code."""
    cdef vector[int64_t] selected = rows, out
    with nogil:
        out = p3_audited_ratio(audit._impl[0], selected, area, lo, hi, empty, whole, negate)
    return _copy64(out)


def port_p3_audited_lengths_any(HierMergeAudit audit, rows, lo, hi,
                               bint inclusive, bint negate):
    """Decide whether any stored rectangle side survives a deferred length window."""
    cdef vector[int64_t] selected = rows
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    cdef cppbool out
    with nogil:
        out = p3_audited_lengths_any(audit._impl[0], selected, window)
    return bool(out)


def port_p3_window_mask(values, lo, hi, bint inclusive=False, bint negate=False):
    """Compare one integer column against an exact scalar window without array arithmetic."""
    cdef vector[int64_t] column = values
    cdef P3Window window = _p3_window(lo, hi, inclusive, negate)
    cdef vector[uint8_t] out
    with nogil:
        out = p3_window_mask(column, window)
    return _copy8(out).view(bool)


def port_p3_square_rings(x, y, sizes):
    """Test raw four-corner rings, retaining degeneracies and redundant vertices."""
    cdef vector[int64_t] xs = x, ys = y, counts = sizes
    cdef vector[uint8_t] out
    with nogil:
        out = p3_square_rings(xs, ys, counts)
    return _copy8(out).view(bool)


def port_p3_grids_aligned(columns, int64_t gx, int64_t gy):
    """Check every placement offset and array step against both marker grids."""
    cdef vector[vector[int64_t]] values = columns
    cdef cppbool out
    with nogil:
        out = p3_grids_aligned(values, gx, gy)
    return bool(out)


def port_p3_filter(Region region, str measure, lo=None, hi=None,
                   bint inclusive=False, bint negate=False):
    """Return passing row positions; bounds are exact integer or rational strings."""
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    cdef string name = measure.encode()
    cdef vector[int64_t] out
    with nogil:
        out = p3_filter(region._impl.get()[0], name, window)
    return _copy64(out)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_keyhole_export_count "davinci::port::p3::p3_keyhole_exports"()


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
    cdef vector[int64_t] o = owners, vc = variant_cell, m = cell_multiplicity
    cdef string name = measure.encode(), out
    with nogil:
        out = p3_cell_frame_total(region._impl.get()[0], o, vc, m, name)
    return int(<bytes>out)


def port_p3_relation(Region primary, Region secondary, str mode,
                     int64_t lo=1, int64_t hi=9223372036854775807,
                     bint negate=False, subject_ids=None, argument_ids=None,
                     bint independent_argument=False, bint _reference=False):
    """Select whole receiver polygons, including independent raw rows."""
    cdef string name = mode.encode()
    cdef vector[int64_t] ids_a, ids_b
    if subject_ids is not None:
        ids_a, ids_b = subject_ids, argument_ids
    cdef vector[int64_t] out
    with nogil:
        if _reference:
            out = p3_relation_reference(primary._impl.get()[0], secondary._impl.get()[0],
                                       name, lo, hi, negate, ids_a, ids_b, independent_argument)
        else:
            out = p3_relation(primary._impl.get()[0], secondary._impl.get()[0],
                              name, lo, hi, negate, ids_a, ids_b, independent_argument)
    return _copy64(out)


def port_p3_grid(Region region, int64_t gx, int64_t gy, bint raw=False):
    """Return whole-column off-grid point markers at the run's full width."""
    cdef vector[int64_t] out
    with nogil:
        out = p3_grid(region._impl.get()[0], gx, gy, raw)
    return _copy64(out).reshape(-1, 4)


def port_p3_merged_corners(Region region, double lo, double hi, bint negate=False):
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
    return _copy64(out.first).reshape(-1, 4), _copy64(out.second).reshape(-1, 4)


def port_p3_corners(Region region, lower, upper, bint negate=False, bint raw=True):
    """Evaluate exact corner comparisons over an explicitly raw layer's rows (raw must be true)."""
    cdef P3CornerBound lo, hi
    lo.upper, lo.constant, lo.p, lo.q = lower
    hi.upper, hi.constant, hi.p, hi.q = upper
    cdef P3CornerRows out
    with nogil:
        out = p3_corners(region._impl.get()[0], lo, hi, negate, raw)
    return _copy64(out.first).reshape(-1, 4), _copy64(out.second).reshape(-1, 4)


def port_p3_combine(mine, conditions, int mode):
    """Combine row identities in compiled code; mode is all, any or none."""
    cdef vector[int64_t] a = mine
    cdef vector[vector[int64_t]] sets = conditions
    cdef vector[int64_t] out
    with nogil:
        out = p3_combine(a, sets, mode)
    return _copy64(out)


def port_p3_complement(int64_t size, rows):
    """Return the complement of a checked ascending row index."""
    cdef vector[int64_t] selected = rows, out
    with nogil:
        out = p3_complement(size, selected)
    return _copy64(out)


def port_p3_checked(int64_t size, rows, where="select"):
    """Validate the public integer index without Python row arithmetic."""
    if isinstance(rows, str):
        raise TypeError("new(): invalid data type 'str'")
    if rows is None:
        raise RuntimeError("Could not infer dtype of NoneType")
    values = np.asarray(rows)
    if values.ndim != 1:
        raise ValueError(f"{where}: a reference array is one-dimensional, got shape {values.shape}")
    if values.size and (values.dtype.kind not in "iu" or values.dtype == np.dtype("uint64")):
        raise TypeError(f"{where}: reference indices must use an integer dtype")
    cdef vector[int64_t] selected = values, out
    try:
        with nogil:
            out = p3_checked(size, selected)
    except ValueError as exc:
        raise ValueError(str(exc).replace("select:", f"{where}:")) from exc
    return _copy64(out)


def port_p3_agreed(int64_t size, source, rows):
    """Reduce image verdicts to stored rows, or a disagreement sentinel."""
    cdef vector[int64_t] origins = source, selected = rows, out
    with nogil:
        out = p3_agreed(size, origins, selected)
    return _copy64(out)


def port_p3_constant(int64_t size, int64_t value):
    """Create one native metadata column without Python row arithmetic."""
    cdef vector[int64_t] out = vector[int64_t](size, value)
    return _copy64(out)


def port_p3_occurrence_ids(rows, int64_t stride):
    """Combine stored-row identity and its placement ordinal in compiled code."""
    cdef vector[int64_t] source = rows, out
    with nogil:
        out = p3_occurrence_ids(source, stride)
    return _copy64(out)


def port_p3_indexed_owners(offsets, owners, rows=None):
    """Map implicit edge positions to stored polygon variants as one native column."""
    cdef vector[int64_t] starts = offsets, variants = owners, selected, out
    cdef bint all_rows = rows is None
    if not all_rows:
        selected = rows
    with nogil:
        out = p3_indexed_owners(starts, variants, selected, all_rows)
    return _copy64(out)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    vector[int64_t] p3_matching "davinci::port::p3::matching"(const vector[string]&, const string&, cppbool, cppbool, cppbool) except + nogil


def port_p3_matching(texts, pattern=None, bint glob=True, bint negate=False):
    """Copy string parameters into native storage and match all rows in C++."""
    if glob and pattern is not None:
        if "{" in pattern or "}" in pattern:
            raise ValueError("texts: brace alternation is unsupported")
        pattern = _p3_glob_regex(pattern)
    cdef vector[string] strings
    for value in texts:
        strings.push_back(value.encode("utf8"))
    cdef string want = b"" if pattern is None else pattern.encode("utf8")
    cdef bint all_rows = pattern is None
    cdef vector[int64_t] out
    with nogil:
        out = p3_matching(strings, want, all_rows, glob, negate)
    return _copy64(out)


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


def port_p3_gather(column, rows):
    """Compose integer row identities or coordinate columns in compiled code."""
    cdef const int64_t[::1] source = np.ascontiguousarray(column, dtype=np.int64)
    cdef const int64_t[::1] selected = np.ascontiguousarray(rows, dtype=np.int64)
    cdef vector[int64_t] out
    cdef Py_ssize_t k
    out.resize(selected.shape[0])
    with nogil:
        for k in range(selected.shape[0]):
            if selected[k] < 0 or selected[k] >= source.shape[0]:
                with gil:
                    raise ValueError("row index outside column")
            out[k] = source[selected[k]]
    return _copy64(out).astype(np.asarray(column).dtype, copy=False)


def port_p3_points(x, y, owners, rows):
    """Gather selected labels and provide native one-point ring metadata."""
    cdef const int64_t[::1] selected = np.ascontiguousarray(rows, dtype=np.int64)
    cdef vector[int64_t] starts, sizes
    cdef Py_ssize_t k
    starts.resize(selected.shape[0])
    sizes.resize(selected.shape[0], 1)
    with nogil:
        for k in range(selected.shape[0]):
            starts[k] = k
    return (port_p3_gather(x, rows), port_p3_gather(y, rows),
            _copy64(starts), _copy64(sizes), port_p3_gather(owners, rows))


def port_p3_boxes(x, y, int64_t grow):
    """Box placed label points in their final frame, with exact bounds checks."""
    cdef const int64_t[::1] px = np.ascontiguousarray(x, dtype=np.int64)
    cdef const int64_t[::1] py = np.ascontiguousarray(y, dtype=np.int64)
    cdef CRingStream out
    cdef const int64_t* xp = NULL
    cdef const int64_t* yp = NULL
    if px.shape[0] != py.shape[0]:
        raise ValueError("label columns differ in length")
    if px.shape[0]:
        xp, yp = &px[0], &py[0]
    with nogil:
        out = p3_label_boxes(xp, yp, px.shape[0], grow)
    return _copy64(out.x).astype(np.asarray(x).dtype, copy=False), _copy64(out.y).astype(np.asarray(y).dtype, copy=False), _copy64(out.sizes)


def port_p3_weighted_count(owners, cells, multiplicity):
    """Sum native placement multiplicities without expanding geometry."""
    cdef const int64_t[::1] owner = np.ascontiguousarray(owners, dtype=np.int64)
    cdef const int64_t[::1] cell = np.ascontiguousarray(cells, dtype=np.int64)
    cdef const int64_t[::1] mult = np.ascontiguousarray(multiplicity, dtype=np.int64)
    cdef uint64_t total = 0
    cdef int64_t v, c, m
    cdef Py_ssize_t k
    with nogil:
        for k in range(owner.shape[0]):
            v = owner[k]
            if v < 0 or v >= cell.shape[0]:
                with gil:
                    raise ValueError("count: owner is no variant")
            c = cell[v]
            if c < 0 or c >= mult.shape[0]:
                with gil:
                    raise ValueError("count: variant is no cell")
            m = mult[c]
            if m < 0 or total > <uint64_t>9223372036854775807 - <uint64_t>m:
                with gil:
                    raise OverflowError("count exceeds int64")
            total += m
    return int(total)


cdef extern from "port/p3/expression.hpp" namespace "davinci::port::p3":
    cdef cppclass P3ExprNode "davinci::port::p3::ExprNode":
        string kind
        string text
        double number
        vector[int] children
    vector[int64_t] p3_expression "davinci::port::p3::expression"(CPolygonSet&, const vector[P3ExprNode]&, int, double,
        const vector[string]&, const vector[vector[double]]&, const vector[vector[string]]&,
        const vector[uint8_t]&, const vector[vector[uint8_t]]&) except + nogil


cdef extern from "port/p3/expression.hpp" namespace "davinci::port::p3":
    int64_t p3_expression_runs "davinci::port::p3::expression_runs"(cppbool, cppbool) nogil


def port_p3_expression_runs(bint reset=False):
    """Predicates evaluated on typed numeric columns and on the general columns since the last reset, for the tests."""
    return {"numeric": p3_expression_runs(True, reset), "general": p3_expression_runs(False, reset)}


def port_p3_expression(Region region, code, int root, props, double dbu):
    """Execute parsed scalar syntax over complete native property/shape columns."""
    cdef NumericProps columns = NumericProps.from_props(props, polygon_count(region._impl.get()[0]), numeric_only=False)
    cdef vector[P3ExprNode] nodes
    cdef P3ExprNode node
    cdef vector[string] names
    cdef vector[uint8_t] flags
    cdef size_t p
    cdef vector[int64_t] out
    names.resize(columns._values.size())
    flags.resize(columns._values.size(), 0)
    for name, pos in columns._positions.items():
        p = pos
        names[p] = name.encode("utf8")
        flags[p] = name in columns._string_names
    for kind, text, value, children in code:
        node.kind = kind.encode()
        node.text = text.encode("utf8")
        node.number = value
        node.children = children
        nodes.push_back(node)
    with nogil:
        out = p3_expression(region._impl.get()[0], nodes, root, dbu, names,
                            columns._values, columns._text, flags, columns._present)
    return _copy64(out)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    vector[int64_t] p3_pair_length "davinci::port::p3::pair_length"(const vector[vector[int64_t]]&, const P3Window&, cppbool) except + nogil
    int64_t p3_pair_angle_limit "davinci::port::p3::pair_angle_limit"(const vector[vector[int64_t]]&) except + nogil
    vector[int64_t] p3_pair_angle "davinci::port::p3::pair_angle"(const vector[vector[int64_t]]&, int64_t, int64_t, int64_t, int64_t, cppbool, cppbool, cppbool, cppbool, cppbool, cppbool) except + nogil


def port_p3_pair_length(array, lo, hi, bint inclusive, bint negate, bint both):
    """Window both edge sides natively; negate each before combining."""
    cdef PairRows pairs = PairRows.from_array(array)
    cdef P3Window window
    window.lo = b"" if lo is None else str(lo).encode()
    window.hi = b"" if hi is None else str(hi).encode()
    window.inclusive, window.negate = inclusive, negate
    cdef vector[int64_t] out
    with nogil:
        out = p3_pair_length(pairs._coords, window, both)
    return _copy64(out)


def port_p3_pair_angle_limit(array):
    """Return the run's own rational-direction precision bound."""
    cdef PairRows pairs = PairRows.from_array(array)
    cdef int64_t limit
    with nogil:
        limit = p3_pair_angle_limit(pairs._coords)
    return int(limit)


def port_p3_pair_angle(array, lower, upper, bint exact, bint negate,
                        bint lower_all, bint upper_all, bint lower_none, bint upper_none):
    """Test integer direction cross products over every pair row."""
    cdef PairRows pairs = PairRows.from_array(array)
    cdef int64_t lx = lower[0], ly = lower[1], hx = upper[0], hy = upper[1]
    cdef vector[int64_t] out
    with nogil:
        out = p3_pair_angle(pairs._coords, lx, ly, hx, hy, exact, negate,
                            lower_all, upper_all, lower_none, upper_none)
    return _copy64(out)


def port_p3_implicit(starts, sizes, rows):
    """Map implicit edge positions through stored polygon windows natively."""
    cdef const int64_t[::1] first = np.ascontiguousarray(starts, dtype=np.int64)
    cdef const int64_t[::1] counts = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef int64_t total = 0, at = 0, row = 0
    cdef Py_ssize_t k
    if first.shape[0] < counts.shape[0]:
        raise ValueError("implicit edge windows differ in length")
    for k in range(counts.shape[0]):
        if counts[k] < 0 or total > 9223372036854775807 - counts[k]:
            raise ValueError("invalid implicit edge count")
        total += counts[k]
    selected = port_p3_checked(total, rows, "select_edges")
    cdef const int64_t[::1] picked = selected
    cdef vector[int64_t] out
    out.resize(picked.shape[0])
    with nogil:
        for k in range(picked.shape[0]):
            while row < counts.shape[0] and picked[k] >= at + counts[row]:
                at += counts[row]
                row += 1
            out[k] = first[row] + picked[k] - at
    return _copy64(out)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    unique_ptr[CEdgeSet] p3_edges_edges "davinci::port::p3::edge_relation"(CEdgeSet&, CEdgeSet&, int, int64_t, int64_t, cppbool) except + nogil
    unique_ptr[CEdgeSet] p3_edges_polygons "davinci::port::p3::edge_region_relation"(CEdgeSet&, CPolygonSet&, int, int64_t, int64_t, cppbool) except + nogil
    vector[int64_t] p3_polygons_edges "davinci::port::p3::region_edge_relation"(CPolygonSet&, CEdgeSet&, int64_t, int64_t, cppbool) except + nogil

cdef extern from "bridge/rings.hpp" namespace "davinci::bridge":
    unique_ptr[CEdgeSet] p3_edge_set_from_rows "davinci::bridge::edge_set_from_rows"(uint32_t, const int64_t*, size_t, cppbool) except + nogil
    void p3_rings "davinci::bridge::rings_from_polygon_set"(CPolygonSet&, CRingStream&) except + nogil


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
    cdef PairRows pairs = PairRows.from_array(array)
    cdef vector[int64_t] rows
    cdef Py_ssize_t r, side, c
    rows.resize(pairs.size * 8)
    with nogil:
        for r in range(pairs.size):
            for side in range(2):
                for c in range(4):
                    rows[(2*r+side)*4+c] = pairs._coords[4*side+c][r]
    cdef unique_ptr[CEdgeSet] out
    cdef int64_t dummy = 0
    cdef const int64_t* data = rows.data() if rows.size() else &dummy
    with nogil:
        out = p3_edge_set_from_rows(key, data, pairs.size * 2, True)
    return Edges.wrap(move(out), key)



def port_p3_region_edge_relation(Region primary, Edges secondary,
                                 int64_t lo=1, int64_t hi=9223372036854775807, bint negate=False):
    """Select polygons by counted edge contacts using native owner masks."""
    cdef vector[int64_t] out
    with nogil:
        out = p3_polygons_edges(primary._impl.get()[0], secondary._impl.get()[0], lo, hi, negate)
    return _copy64(out)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_edge_angle_limit "davinci::port::p3::edge_angle_limit"(CEdgeSet&) except + nogil
    vector[int64_t] p3_edge_angle "davinci::port::p3::edge_angle"(CEdgeSet&, int64_t, int64_t, int64_t, int64_t, cppbool, cppbool, cppbool, int) except + nogil


def port_p3_edge_angle_limit(Edges edges):
    """Return the native normalized direction's scalar precision budget."""
    cdef int64_t out
    with nogil:
        out = p3_edge_angle_limit(edges._impl.get()[0])
    return int(out)


def port_p3_edge_angle(Edges edges, lower, upper, bint exact=False,
                        bint negate=False, bint absolute=False, int family=0):
    """Select exact normalized directions with integer cross/dot products."""
    cdef int64_t lx = lower[0], ly = lower[1], hx = upper[0], hy = upper[1]
    cdef vector[int64_t] out
    with nogil:
        out = p3_edge_angle(edges._impl.get()[0], lx, ly, hx, hy, exact, negate, absolute, family)
    return _copy64(out)



cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    pair[string, cppbool] p3_raw_area "davinci::port::p3::raw_area"(const int64_t*, const int64_t*, const int64_t*, const int64_t*, size_t, size_t, int, cppbool) except + nogil


def port_p3_raw_area(x, y, sizes, starts, bint guard_total=True):
    """Apply the scalar area's native ring guards before any geometry conversion."""
    cdef const int64_t[::1] px = np.ascontiguousarray(x, dtype=np.int64)
    cdef const int64_t[::1] py = np.ascontiguousarray(y, dtype=np.int64)
    cdef const int64_t[::1] count = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef const int64_t[::1] first = np.ascontiguousarray(starts, dtype=np.int64)
    cdef int width = np.asarray(x).dtype.itemsize * 8
    if px.shape[0] != py.shape[0] or first.shape[0] < count.shape[0]:
        raise ValueError("area: mismatched columns")
    cdef int64_t dummy = 0
    cdef const int64_t* ax = &px[0] if px.shape[0] else &dummy
    cdef const int64_t* ay = &py[0] if py.shape[0] else &dummy
    cdef const int64_t* a = &first[0] if first.shape[0] else &dummy
    cdef const int64_t* n = &count[0] if count.shape[0] else &dummy
    cdef pair[string, cppbool] out
    with nogil:
        out = p3_raw_area(ax, ay, a, n, count.shape[0], px.shape[0], width, guard_total)
    return int(<bytes>out.first), bool(out.second)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    cdef cppclass P3WeightPlan "davinci::port::p3::WeightPlan":
        vector[int64_t] cell, level, mult, sp, sr, ap, ar, ac, an
        vector[double] mag
        int64_t top
    pair[string, string] p3_weighted_totals "davinci::port::p3::weighted_totals"(CPolygonSet&, const vector[int64_t]&, const P3WeightPlan&) except + nogil
    pair[string, string] p3_image_totals "davinci::port::p3::image_totals"(CPolygonSet&) except + nogil


def port_p3_image_totals(Region region):
    """Reduce count and doubled area from rounded image vertices in C++."""
    cdef pair[string, string] out
    with nogil:
        out = p3_image_totals(region._impl.get()[0])
    return int(<bytes>out.first), int(<bytes>out.second)


def port_p3_weighted_totals(Region region, owners, plan):
    """Reduce stored row counts and magnification-weighted doubled area in C++."""
    cdef P3WeightPlan p
    p.cell, p.level, p.mult = plan["cell_of"], plan["level"], plan["_flat_multiplicity"]
    p.sp, p.sr = plan["s_parent"], plan["s_ref_ct"]
    p.ap, p.ar, p.ac, p.an = plan["a_parent"], plan["a_ref_ct"], plan["a_cols"], plan["a_rows"]
    p.mag, p.top = plan["ct_mag"], plan["top"]
    cdef vector[int64_t] owner = owners
    cdef pair[string, string] out
    with nogil:
        out = p3_weighted_totals(region._impl.get()[0], owner, p)
    return int(<bytes>out.first), int(<bytes>out.second)


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    vector[int64_t] p3_payload_groups "davinci::port::p3::payload_groups"(CPolygonSet&) except + nogil


def port_p3_payload_map(Region source, Region merged, props=None, nets=None):
    """Join stored payloads by native components, then align them to merged rows."""
    cdef vector[int64_t] groups, labels
    cdef vector[int64_t] first, net_rows
    cdef size_t r
    cdef CRingStream stream
    cdef int64_t dummy = 0
    cdef const int64_t* px
    cdef const int64_t* py
    cdef const int64_t* ps
    cdef const int64_t* pg
    with nogil:
        groups = p3_payload_groups(source._impl.get()[0])
        p3_rings(source._impl.get()[0], stream)
        px = stream.x.data() if stream.x.size() else &dummy
        py = stream.y.data() if stream.y.size() else &dummy
        ps = stream.sizes.data() if stream.sizes.size() else &dummy
        pg = groups.data() if groups.size() else &dummy
        labels = polygon_labels_from_rings(merged._impl.get()[0], px, py, ps,
                                            stream.sizes.size(), stream.x.size(), pg)
        first.resize(groups.size(), -1)
        for r in range(groups.size()):
            if first[groups[r]] < 0:
                first[groups[r]] = r
        net_rows.resize(labels.size())
        for r in range(labels.size()):
            net_rows[r] = first[labels[r]]
    root = _copy64(groups)
    selected = _copy64(labels)
    merged_props = None
    if props is not None:
        columns = NumericProps.from_props(props, source.count(), numeric_only=False)
        if columns.size != groups.size():
            raise NotImplementedError("merged payloads require placed source attribution")
        merged_props = columns.join_max(root, source.count()).select(selected)
    merged_nets = None if nets is None else port_p3_gather(nets, _copy64(net_rows))
    return merged_props, merged_nets


cdef extern from "filtering/polygon_relation.hpp" namespace "davinci::filtering":
    int64_t p3_relation_work_count "davinci::filtering::polygon_relation_work_count"() nogil
    int64_t p3_relation_dense_query_count "davinci::filtering::polygon_relation_dense_query_count"() nogil


def port_p3_relation_work():
    """Return cumulative index and candidate-ring work for scaling tests."""
    return p3_relation_work_count(), p3_relation_dense_query_count()


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_inside_exact_pair_count "davinci::port::p3::inside_exact_pair_count"() nogil
    int64_t p3_inside_cut_flag_build_count "davinci::port::p3::inside_cut_flag_build_count"() nogil
    int64_t p3_inside_area_answer_count "davinci::port::p3::inside_area_answer_count"() nogil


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


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_relation_whole_answer_count "davinci::port::p3::relation_whole_answer_count"() nogil


def port_p3_relation_whole_answers():
    """Return how many merged relations one whole-layer call answered (route proof in tests)."""
    return p3_relation_whole_answer_count()


cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    pair[vector[int64_t], vector[int64_t]] p3_deep_inside_copies "davinci::port::p3::deep_inside_copies"(
        const int64_t*, const int64_t*, size_t, const int64_t*, size_t, const int64_t*, const int64_t*,
        int64_t, cppbool) except + nogil


def port_p3_deep_inside(x, y, sizes, frame, pid, int64_t subject_rows, bint negate=False):
    """Deep ``inside`` over resolved combined copies in one compiled call.

    Returns
    -------
    tuple
        (subject copy positions, positions in that list of the passing copies), int64.
    """
    cdef const int64_t[::1] xx = np.ascontiguousarray(x, dtype=np.int64)
    cdef const int64_t[::1] yy = np.ascontiguousarray(y, dtype=np.int64)
    cdef const int64_t[::1] ss = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef const int64_t[::1] ff = np.ascontiguousarray(frame, dtype=np.int64)
    cdef const int64_t[::1] pp = np.ascontiguousarray(pid, dtype=np.int64)
    cdef int64_t dummy = 0
    if xx.shape[0] != yy.shape[0] or ff.shape[0] != ss.shape[0] or pp.shape[0] != ss.shape[0]:
        raise ValueError("deep inside: column lengths disagree")
    cdef size_t vertices = xx.shape[0], rings = ss.shape[0]
    cdef const int64_t* px = &xx[0] if vertices else &dummy
    cdef const int64_t* py = &yy[0] if vertices else &dummy
    cdef const int64_t* ps = &ss[0] if rings else &dummy
    cdef const int64_t* pf = &ff[0] if rings else &dummy
    cdef const int64_t* pi = &pp[0] if rings else &dummy
    cdef pair[vector[int64_t], vector[int64_t]] got
    with nogil:
        got = p3_deep_inside_copies(px, py, vertices, ps, rings, pf, pi, subject_rows, negate)
    return _copy64(got.first), _copy64(got.second)
