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
cdef extern from "connectivity/net_components.hpp" namespace "davinci::connectivity":
    int64_t p5_edge_components "davinci::connectivity::edge_components"(
        size_t, const int64_t*, const int64_t*, size_t, int64_t,
        cppbool, cppbool, int, int64_t*) except + nogil

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5GraphResult "davinci::port::p5::GraphResult":
        vector[int64_t] indptr, indices, labels, ptr, members, top_cell, top_level
        int64_t groups
    cdef cppclass P5Rings "davinci::port::p5::Rings":
        vector[int64_t] x, y, sizes, ids
    cdef cppclass P5SparseGraph "davinci::port::p5::SparseGraph":
        vector[int64_t] ptr, indices, data
    vector[int64_t] p5_pairs_ptr "davinci::port::p5::pairs_ptr"(
        P5View, P5View, int64_t) except + nogil
    void p5_group_csr "davinci::port::p5::group_csr"(
        P5View, int64_t, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] p5_segment "davinci::port::p5::segment"(
        P5View, P5View, cppbool, int64_t) except + nogil
    void p5_dominators "davinci::port::p5::dominators"(
        P5View, P5View, P5View,
        int64_t, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] p5_lca "davinci::port::p5::lca"(
        P5View, P5View, P5View,
        P5View) except + nogil
    vector[int64_t] p5_group_dominators "davinci::port::p5::group_dominators"(
        P5View, P5View, P5View,
        P5View) except + nogil
    vector[int64_t] p5_combine_dominators "davinci::port::p5::combine_dominators"(
        P5View, P5View, int64_t,
        P5View, P5View) except + nogil
    P5GraphResult p5_interaction_groups "davinci::port::p5::interaction_groups"(
        P5View, P5View, int64_t,
        P5View, P5View, int64_t,
        P5View, P5View, P5View,
        cppbool, cppbool, cppbool, int) except + nogil
    P5SparseGraph p5_sparse_graph "davinci::port::p5::sparse_graph"(
        P5View, P5View, int64_t) except + nogil
    vector[int64_t] p5_graph_depth "davinci::port::p5::graph_depth"(
        P5View, P5View, int64_t,
        P5View) except + nogil
    vector[int64_t] p5_ring_starts "davinci::port::p5::ring_starts"(
        P5View) except + nogil
    P5Rings p5_take_rings "davinci::port::p5::take_rings"(
        P5View, P5View, P5View,
        P5View, int) except + nogil
    vector[int64_t] p5_ring_areas "davinci::port::p5::ring_areas"(
        P5View, P5View, P5View, int) except + nogil
    vector[int64_t] p5_rows_and_forks "davinci::port::p5::rows_and_forks"(
        P5View, P5View, int64_t,
        cppbool, vector[uint8_t]&) except + nogil
    vector[int64_t] p5_first_ring_order "davinci::port::p5::first_ring_order"(
        P5View, P5View, int64_t) except + nogil


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5View "davinci::port::p5::ColumnView":
        P5View()
        P5View(const int64_t*, size_t)
        P5View(const int32_t*, size_t)
        P5View(const uint8_t*, size_t)
        size_t size() nogil
        int64_t operator[](size_t) nogil
    uint64_t p5_bytes_widened "davinci::port::p5::column_bytes_widened_read"(cppbool) nogil


#: Bytes the binding copied: into native storage (an input that was neither
#: int32 nor int64, or not contiguous; a struct member the kernels own) and
#: out of it (an answer copied back). W324: ~0 for int32 / int64 input.
cdef uint64_t _p5_bytes_in = 0
cdef uint64_t _p5_bytes_out = 0


def port_p5_bytes_copied(bint reset=False):
    """Bytes the p5 binding copied in and out, and the kernels widened.

    Returns
    -------
    dict
        ``into``, ``out_of`` and ``widened`` byte counts since the last reset.
    """
    global _p5_bytes_in, _p5_bytes_out
    got = {"into": _p5_bytes_in, "out_of": _p5_bytes_out, "widened": p5_bytes_widened(reset)}
    if reset:
        _p5_bytes_in = 0
        _p5_bytes_out = 0
    return got


cdef object _p5_array(values):
    """One input column as a contiguous int64, int32 or uint8 (bool) array, copied only when it is none (counted)."""
    global _p5_bytes_in
    arr = np.asarray(values)
    if arr.dtype == np.bool_ and arr.ndim == 1:
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
            _p5_bytes_in += arr.nbytes
        return arr.view(np.uint8)
    arr = _integers("graph column", arr, 1)
    if arr.dtype in _P5_IN_PLACE and arr.flags.c_contiguous:
        return arr
    out = np.ascontiguousarray(arr, dtype=np.int64)
    _p5_bytes_in += out.nbytes
    return out


_P5_IN_PLACE = (np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.uint8))


cdef P5View _p5_column(values, list hold) except *:
    """A read-only view of one input column IN PLACE, at its own width (int32 stays int32).

    ``hold`` keeps the array alive for the compiled call. 1.2.0's numpy bodies
    read their arrays in place; this binding had copied each into a vector
    (int32 widened to int64) and copied every answer back.
    """
    cdef const int64_t[::1] wide
    cdef const int32_t[::1] narrow
    cdef const uint8_t[::1] bits
    if values is None:
        return P5View()
    arr = _p5_array(values)
    if arr.shape[0] == 0:
        return P5View()
    hold.append(arr)
    if arr.dtype == np.int32:
        narrow = arr
        return P5View(&narrow[0], <size_t>narrow.shape[0])
    if arr.dtype == np.uint8:
        bits = arr
        return P5View(&bits[0], <size_t>bits.shape[0])
    wide = arr
    return P5View(&wide[0], <size_t>wide.shape[0])


cdef P5View _p5_of(vector[int64_t]& values):
    """A view of a native column the binding owns."""
    return P5View(values.data(), values.size())


cdef vector[int64_t] _p5_copy(values) except *:
    """One column COPIED into a native vector, for a struct member the kernels own (counted)."""
    global _p5_bytes_in
    cdef vector[int64_t] out
    cdef P5View view
    cdef list hold = []
    cdef size_t i
    view = _p5_column(values, hold)
    out.resize(view.size())
    for i in range(view.size()):
        out[i] = view[i]
    _p5_bytes_in += view.size() * sizeof(int64_t)
    return out


cdef class _P5Owned:
    """A native answer column, owned; numpy views it in place."""
    cdef vector[int64_t] values
    cdef vector[uint8_t] flags


cdef object _p5_take(vector[int64_t]& values):
    """One native answer as a numpy array over its own buffer: no copy back (the vector moves into the owner)."""
    if values.size() == 0:
        return np.empty(0, dtype=np.int64)
    cdef _P5Owned owner = _P5Owned.__new__(_P5Owned)
    owner.values.swap(values)
    return _p5_buffer_view(owner, owner.values.data(), owner.values.size(), 8, b"q")


cdef object _p5_take_as(vector[int64_t]& values, dtype):
    """One native answer narrowed to ``dtype`` (bool flags, int32 coordinates): a copy back, counted."""
    global _p5_bytes_out
    arr = _p5_take(values)
    if arr.dtype == np.dtype(dtype):
        return arr
    out = arr.astype(dtype)
    _p5_bytes_out += out.nbytes
    return out


cdef object _p5_take_flags(vector[uint8_t]& flags):
    """One native flag column as a numpy bool array over its own buffer (no copy back)."""
    if flags.size() == 0:
        return np.empty(0, dtype=bool)
    cdef _P5Owned owner = _P5Owned.__new__(_P5Owned)
    owner.flags.swap(flags)
    return _p5_buffer_view(owner, owner.flags.data(), owner.flags.size(), 1, b"?")


def port_p5_components(a, b, int64_t nodes, int64_t offset_b=0,
                       bint active_only=False, bint dense=True, int threads=0):
    """Label an edge list with the net join's union-find.

    Returns
    -------
    tuple
        Labels and component count; isolated nodes are optional.
    """
    if nodes < 0:
        raise ValueError("components: negative node count")
    cdef const int64_t[::1] av = np.ascontiguousarray(_integers("a", a, 1), dtype=np.int64)
    cdef const int64_t[::1] bv = np.ascontiguousarray(_integers("b", b, 1), dtype=np.int64)
    if av.shape[0] != bv.shape[0]:
        raise ValueError("components: endpoint column lengths differ")
    out = np.empty(nodes, dtype=np.int64)
    cdef int64_t[::1] dest = out
    cdef int64_t count
    with nogil:
        count = p5_edge_components(nodes, &av[0] if av.shape[0] else NULL,
            &bv[0] if bv.shape[0] else NULL, av.shape[0], offset_b,
            active_only, dense, threads, &dest[0] if nodes else NULL)
    return out, count


def port_p5_pairs_ptr(a, b, int64_t nodes):
    """Validate and cast sorted pairs to CSR offsets.

    Returns
    -------
    array
        Offsets; edge columns remain owned by the caller.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_pairs_ptr(av, bv, nodes)
    return _p5_take(out)


def port_p5_group_csr(labels, int64_t groups):
    """Stable counting sort of nodes by label.

    Returns
    -------
    tuple
        Group offsets and members.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View lv = _p5_column(labels, hold)
    cdef vector[int64_t] ptr, members
    with nogil:
        p5_group_csr(lv, groups, ptr, members)
    return _p5_take(ptr), _p5_take(members)


def port_p5_segment(ptr, values, bint maximum=False, int64_t fill=9223372036854775807):
    """Reduce a whole column by CSR segments.

    Returns
    -------
    array
        One integer value per segment.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(ptr, hold), vv = _p5_column(values, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_segment(pv, vv, maximum, fill)
    return _p5_take(out)


def port_p5_dominators(parent, child, level, int64_t root):
    """Build the immediate dominator tree of a placement DAG.

    Returns
    -------
    tuple
        Immediate dominator and tree depth per cell.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(parent, hold), cv = _p5_column(child, hold)
    cdef P5View lv = _p5_column(level, hold)
    cdef vector[int64_t] idom, depth
    with nogil:
        p5_dominators(pv, cv, lv, root, idom, depth)
    return _p5_take(idom), _p5_take(depth)


def port_p5_lca(a, b, idom, depth):
    """Find common dominators for entire columns of cell pairs.

    Returns
    -------
    array
        A cell per pair.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_lca(av, bv, iv, dv)
    return _p5_take(out)


def port_p5_group_dominators(ptr, cells, idom, depth):
    """Reduce each member group to its common dominator.

    Returns
    -------
    array
        A cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View pv = _p5_column(ptr, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_group_dominators(pv, cv, iv, dv)
    return _p5_take(out)


def port_p5_combine_dominators(gid, cells, int64_t groups, idom, depth):
    """Fold additional cell constraints into group dominators.

    Returns
    -------
    array
        A cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View gv = _p5_column(gid, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_combine_dominators(gv, cv, groups, iv, dv)
    return _p5_take(out)


def port_p5_interaction_groups(a, b, int64_t nodes, level=None, cell=None,
                               top=None, cell_level=None, idom=None, depth=None,
                               int threads=0):
    """Build the complete interaction partition in one compiled call.

    Returns
    -------
    dict
        Adjacency, partition, and optional group frames.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View av = _p5_column(a, hold), bv = _p5_column(b, hold)
    cdef P5View lv = _p5_column(level, hold), cv = _p5_column(cell, hold)
    cdef P5View clv = _p5_column(cell_level, hold), iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef bint hl = level is not None, hc = cell is not None and top is not None
    cdef bint hcl = cell_level is not None
    cdef int64_t top_id = 0 if top is None else top
    cdef P5GraphResult out
    with nogil:
        out = p5_interaction_groups(av, bv, nodes, lv, cv, top_id, clv, iv, dv,
                                     hl, hc, hcl, threads)
    return {"indptr": _p5_take(out.indptr), "indices": b,
            "group_ptr": _p5_take(out.ptr), "members": _p5_take(out.members),
            "group_of": _p5_take(out.labels),
            "top_cell": _p5_take(out.top_cell) if hc else None,
            "top_level": _p5_take(out.top_level) if hl or (hc and hcl) else None}


def port_p5_sparse_graph(row, col, int64_t nodes):
    """Build a duplicate-counting CSR in C++.

    Returns
    -------
    tuple
        Offsets, column indices, and integer multiplicities.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View rv = _p5_column(row, hold), cv = _p5_column(col, hold)
    cdef P5SparseGraph out
    with nogil:
        out = p5_sparse_graph(rv, cv, nodes)
    return _p5_take(out.ptr), _p5_take(out.indices), _p5_take(out.data)


def port_p5_graph_depth(child, parent, int64_t nodes, roots):
    """Breadth-first hierarchy depths from selected tops.

    Returns
    -------
    array
        Depth per cell, -1 when unreachable.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View cv = _p5_column(child, hold), pv = _p5_column(parent, hold)
    cdef P5View rv = _p5_column(roots, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_graph_depth(cv, pv, nodes, rv)
    return _p5_take(out)


def port_p5_ring_starts(sizes):
    """Compute checked ring offsets in C++.

    Returns
    -------
    array
        One more offset than rings.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sv = _p5_column(sizes, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_starts(sv)
    return _p5_take(out)


def port_p5_take_rings(x, y, sizes, ids, int threads=0):
    """Gather whole rings in the supplied row order.

    Returns
    -------
    tuple
        X, Y and sizes columns.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), iv = _p5_column(ids, hold)
    cdef P5Rings out
    with nogil:
        out = p5_take_rings(xv, yv, sv, iv, threads)
    return _p5_take(out.x), _p5_take(out.y), _p5_take(out.sizes)


def port_p5_ring_areas(x, y, sizes, int threads=0):
    """Measure ring areas with exact wide integer products.

    Returns
    -------
    array
        Floored absolute shoelace area per ring.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_areas(xv, yv, sv, threads)
    return _p5_take(out)


def port_p5_rows_and_forks(labels, source, int64_t rows, bint force=False):
    """Map copy labels to stored rows and detect torn rows.

    Returns
    -------
    tuple
        Last-copy label and split flag per stored row.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View lv = _p5_column(labels, hold), sv = _p5_column(source, hold)
    cdef vector[int64_t] out
    cdef vector[uint8_t] split
    with nogil:
        out = p5_rows_and_forks(lv, sv, rows, force, split)
    return _p5_take(out), _p5_take_flags(split)


def port_p5_first_ring_order(roots, new_roots, int64_t groups):
    """Number merged components by first global ring.

    Returns
    -------
    array
        Dense rank per component.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View rv = _p5_column(roots, hold), nv = _p5_column(new_roots, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_first_ring_order(rv, nv, groups)
    return _p5_take(out)


cdef extern from "port/p5/antenna.hpp" namespace "davinci::port::p5":
    cdef cppclass P5Fraction "davinci::port::p5::Fraction":
        string numerator, denominator
        double value
    cdef cppclass P5Operand "davinci::port::p5::Operand":
        vector[int64_t] area, perimeter
        P5Fraction af, pf
    cdef cppclass P5Diode "davinci::port::p5::Diode":
        vector[int64_t] area
        P5Fraction factor
    cdef cppclass P5ValueColumn "davinci::port::p5::ValueColumn":
        string name
        vector[double] values
        vector[string] text
        vector[int64_t] present
        cppbool textual
    vector[int64_t] p5_antenna_verdict "davinci::port::p5::antenna_verdict"(
        const P5Fraction&, const P5Operand&, const P5Operand&,
        const vector[P5Diode]&, int64_t, int) except + nogil
    vector[P5ValueColumn] p5_antenna_values "davinci::port::p5::antenna_values"(
        const P5Fraction&, const P5Operand&, const P5Operand&,
        const vector[P5Diode]&, int64_t, P5View, cppbool) except + nogil


cdef P5Fraction _p5_fraction(value):
    cdef P5Fraction out
    out.numerator = str(value.numerator).encode("ascii")
    out.denominator = str(value.denominator).encode("ascii")
    try:
        out.value = float(value)
    except OverflowError:
        out.value = float("inf") if value.numerator >= 0 else -float("inf")
    return out


cdef P5Operand _p5_operand(spec):
    cdef P5Operand out
    out.area = _p5_copy(spec[0])
    out.perimeter = _p5_copy(spec[1])
    out.af = _p5_fraction(spec[2])
    out.pf = _p5_fraction(spec[3])
    return out


cdef vector[P5Diode] _p5_diodes(specs):
    cdef vector[P5Diode] out
    cdef P5Diode diode
    for area, factor in specs:  # loop-ok: argument specs
        diode.area = _p5_copy(area)
        diode.factor = _p5_fraction(factor)
        out.push_back(diode)
    return out


def port_p5_antenna_verdict(ratio, gate, metal, diodes, int64_t dbu, int threads=0):
    """Decide a whole antenna column using exact rational integers in C++.

    Returns
    -------
    array
        Boolean violation per net.
    """
    cdef P5Fraction r = _p5_fraction(ratio)
    cdef P5Operand g = _p5_operand(gate), m = _p5_operand(metal)
    cdef vector[P5Diode] d = _p5_diodes(diodes)
    cdef vector[int64_t] out
    with nogil:
        out = p5_antenna_verdict(r, g, m, d, dbu, threads)
    return _p5_take_as(out, bool)


def port_p5_antenna_values(ratio, gate, metal, diodes, int64_t dbu, selected=None):
    """Compute antenna report values with the reference's double order.

    Returns
    -------
    dict
        Property names to value and presence columns.
    """
    cdef P5Fraction r = _p5_fraction(ratio)
    cdef P5Operand g = _p5_operand(gate), m = _p5_operand(metal)
    cdef vector[P5Diode] d = _p5_diodes(diodes)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View ids = _p5_column(selected, hold)
    cdef bint has_selected = selected is not None
    cdef vector[P5ValueColumn] out
    cdef size_t i, j
    cdef double[::1] numeric
    with nogil:
        out = p5_antenna_values(r, g, m, d, dbu, ids, has_selected)
    result = {}
    for i in range(out.size()):  # loop-ok: property columns
        if out[i].textual:
            column = np.empty(out[i].text.size(), dtype=object)
            for j in range(out[i].text.size()):
                column[j] = out[i].text[j].decode("utf-8")
        else:
            column = np.empty(out[i].values.size(), dtype=np.float64)
            numeric = column
            for j in range(out[i].values.size()):
                numeric[j] = out[i].values[j]
        result[out[i].name.decode("utf-8")] = (column, _p5_take_as(out[i].present, bool))
    return result


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5ExtensionResult "davinci::port::p5::ExtensionResult":
        vector[int64_t] labels, remap
        int64_t groups
    P5ExtensionResult p5_extend_components "davinci::port::p5::extend_components"(
        P5View, P5View, int64_t,
        P5View, P5View, P5View,
        P5View, int) except + nogil
    vector[int64_t] p5_sparse_rows "davinci::port::p5::sparse_rows"(const P5SparseGraph&) except + nogil
    vector[int64_t] p5_sparse_dense "davinci::port::p5::sparse_dense"(const P5SparseGraph&, int64_t) except + nogil
    P5SparseGraph p5_sparse_compare "davinci::port::p5::sparse_compare"(
        const P5SparseGraph&, const P5SparseGraph&) except + nogil


def port_p5_extend_components(old_dense, old_bounds, int64_t old_nets, sub,
                               sub_layers, sub_starts, new_counts, int threads=0):
    """Extend a stack's component labels without Python graph operations.

    Returns
    -------
    tuple
        All-copy labels, earlier-net remap, and net count.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View od = _p5_column(old_dense, hold), ob = _p5_column(old_bounds, hold)
    cdef P5View sv = _p5_column(sub, hold), sl = _p5_column(sub_layers, hold)
    cdef P5View ss = _p5_column(sub_starts, hold), nc = _p5_column(new_counts, hold)
    cdef P5ExtensionResult out
    with nogil:
        out = p5_extend_components(od, ob, old_nets, sv, sl, ss, nc, threads)
    return _p5_take(out.labels), _p5_take(out.remap), out.groups


cdef class PortP5CellGraph:
    """The layout's native CSR, with NumPy buffer accessors.

    Parameters
    ----------
    row, col : array
        Child and parent cells per edge; duplicate edges add multiplicity.
    nodes : int
        Cell count.
    """
    cdef P5SparseGraph _graph
    cdef int64_t _nodes

    def __init__(self, row, col, int64_t nodes):
        cdef list hold = []  # the input arrays, alive for the compiled call
        cdef P5View rv = _p5_column(row, hold), cv = _p5_column(col, hold)
        self._nodes = nodes
        with nogil:
            self._graph = p5_sparse_graph(rv, cv, nodes)

    @property
    def shape(self):
        return self._nodes, self._nodes

    @property
    def dtype(self):
        return np.dtype(np.int64)

    @property
    def nnz(self):
        return self._graph.indices.size()

    @property
    def indptr(self):
        return _p5_buffer_view(self, self._graph.ptr.data(), self._graph.ptr.size(), 8, b"q")

    @property
    def indices(self):
        return _p5_buffer_view(self, self._graph.indices.data(), self._graph.indices.size(), 8, b"q")

    @property
    def data(self):
        return _p5_buffer_view(self, self._graph.data.data(), self._graph.data.size(), 8, b"q")

    def toarray(self):
        cdef vector[int64_t] values
        with nogil:
            values = p5_sparse_dense(self._graph, self._nodes)
        return _p5_take(values).reshape(self._nodes, self._nodes)

    def tocsr(self):
        return self

    def tocoo(self):
        from types import SimpleNamespace
        cdef vector[int64_t] rows
        with nogil:
            rows = p5_sparse_rows(self._graph)
        return SimpleNamespace(row=_p5_take(rows), col=self.indices, data=self.data,
                               nnz=self.nnz, shape=self.shape, dtype=self.dtype)

    def __ne__(self, PortP5CellGraph other):
        cdef PortP5CellGraph out = PortP5CellGraph.__new__(PortP5CellGraph)
        out._nodes = self._nodes
        with nogil:
            out._graph = p5_sparse_compare(self._graph, other._graph)
        return out


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5NetGeometry "davinci::port::p5::NetGeometry":
        P5Rings rings
        vector[int64_t] net, area, boundary
    P5NetGeometry p5_net_geometry "davinci::port::p5::net_geometry"(
        P5View, P5View, P5View,
        P5View, int64_t, cppbool, cppbool, int) except + nogil
    P5NetGeometry p5_net_geometry_of "davinci::port::p5::net_geometry_of"(
        P5View, P5View, P5View,
        P5View, int64_t, P5View, cppbool, cppbool, int) except + nogil
    vector[int64_t] p5_gather "davinci::port::p5::gather"(
        P5View, P5View) except + nogil
    vector[int64_t] p5_net_remap "davinci::port::p5::net_remap"(
        int64_t, const vector[vector[int64_t]]&, int) except + nogil
    vector[int64_t] p5_nonzero "davinci::port::p5::nonzero"(P5View) except + nogil
    vector[int64_t] p5_ring_order "davinci::port::p5::ring_order"(
        P5View, P5View, P5View,
        P5View) except + nogil


def port_p5_net_geometry(x, y, sizes, net, int64_t nets, bint perimeter=True,
                         bint geometry=True, int threads=0, bint own=False, wanted=None):
    """Merge and measure all net components in one compiled call.

    Parameters
    ----------
    wanted : array, optional
        One flag a net: only the flagged nets are merged and measured (the
        others' totals are zero). None merges every net.

    Returns
    -------
    tuple
        Ring stream, net per ring, area per net, perimeter per net.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), nv = _p5_column(net, hold)
    cdef P5View wv = _p5_column(wanted, hold)
    if wanted is not None and <int64_t>wv.size() != nets:
        raise ValueError("nets: the wanted mask needs one flag a net")
    cdef P5NetGeometry out
    with nogil:
        if wanted is None:
            out = p5_net_geometry(xv, yv, sv, nv, nets, perimeter, geometry, threads)
        else:
            out = p5_net_geometry_of(xv, yv, sv, nv, nets, wv, perimeter, geometry, threads)
    if own:
        return PortP5Geometry.wrap(move(out))
    return ((_p5_take(out.rings.x), _p5_take(out.rings.y), _p5_take(out.rings.sizes)),
            _p5_take(out.net), _p5_take(out.area), _p5_take(out.boundary))


def port_p5_gather(values, indices):
    """Gather an integer column in C++.

    Returns
    -------
    array
        Selected values.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold), iv = _p5_column(indices, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_gather(vv, iv)
    return _p5_take(out)


def port_p5_net_remap(int64_t nets, groups, int threads=0):
    """Join declared net-id groups to their smallest roots.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef vector[vector[int64_t]] gv
    cdef vector[int64_t] out
    for group in groups:  # loop-ok: declarations
        gv.push_back(_p5_copy(group))
    with nogil:
        out = p5_net_remap(nets, gv, threads)
    return _p5_take(out)


def port_p5_nonzero(values):
    """Select nonzero rows of a compiled result column.

    Returns
    -------
    array
        Row indices.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_nonzero(vv)
    return _p5_take(out)


def port_p5_ring_order(x, y, sizes, frame):
    """Sort ring rows by frame and bounding box in C++.

    Returns
    -------
    array
        Stable row order.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5View sv = _p5_column(sizes, hold), fv = _p5_column(frame, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_ring_order(xv, yv, sv, fv)
    return _p5_take(out)


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    vector[int64_t] p5_net_remap_columns "davinci::port::p5::net_remap_columns"(
        int64_t, const vector[vector[vector[int64_t]]]&, int) except + nogil


def port_p5_join_columns(int64_t nets, groups, int threads=0):
    """Join global declarations over whole layer columns.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef vector[vector[vector[int64_t]]] gv
    cdef vector[vector[int64_t]] columns
    cdef vector[int64_t] out
    for group in groups:  # loop-ok: declarations
        columns.clear()
        for column in group:  # loop-ok: layers
            columns.push_back(_p5_copy(column))
        gv.push_back(columns)
    with nogil:
        out = p5_net_remap_columns(nets, gv, threads)
    return _p5_take(out)


from libcpp.map cimport map as cppmap

cdef extern from "port/p5/expression.hpp" namespace "davinci::port::p5":
    cdef cppclass P5Expr "davinci::port::p5::Expr":
        string kind, text
        double number
        vector[P5Expr] children
    cdef cppclass P5Value "davinci::port::p5::Value":
        vector[double] numbers
        vector[string] strings
        cppbool textual, object_kind
        vector[int64_t] string_mask
    cdef cppclass P5NetMeasure "davinci::port::p5::NetMeasure":
        string name
        vector[int64_t] area, boundary
    cdef cppclass P5ExpressionResult "davinci::port::p5::ExpressionResult":
        cppmap[string, P5Value] written
        vector[int64_t] skipped
    P5ExpressionResult p5_evaluate_nets "davinci::port::p5::evaluate_nets"(
        const P5Expr&, P5View, P5View,
        P5View, const vector[P5NetMeasure]&, int64_t,
        const cppmap[string, P5Value]&) except + nogil
    vector[int64_t] p5_lookup_keys "davinci::port::p5::lookup_keys"(
        P5View, P5View) except + nogil
    cppbool p5_same_rings "davinci::port::p5::same_rings"(
        P5View, P5View, P5View,
        P5View, P5View, P5View) except + nogil


cdef P5Expr _p5_expr(node):
    cdef P5Expr out
    kind = node[0]
    out.kind = kind.encode("utf-8")
    children = ()
    if kind == "num":
        out.number = node[1]
    elif kind in ("str", "name"):
        out.text = node[1].encode("utf-8")
    elif kind == "seq":
        children = node[1]
    elif kind in ("var", "un", "bin", "call"):
        out.text = node[1].encode("utf-8")
        children = node[2] if kind == "call" else node[2:]
    elif kind == "if":
        children = node[1:]
    elif kind == "attr":
        out.text = node[2].encode("utf-8")
        children = (node[1],)
    else:
        raise ValueError("expression: unsupported syntax node")
    for child in children:  # loop-ok: syntax nodes
        out.children.push_back(_p5_expr(child))
    return out


cdef P5Value _p5_value(value):
    cdef P5Value out
    cdef const double[::1] numeric
    cdef size_t i
    if isinstance(value, str):
        out.textual = True
        out.strings.push_back(value.encode("utf-8"))
    else:
        arr = np.asarray(value)
        if arr.ndim > 1:
            raise ValueError("expression variable must be scalar or one-dimensional")
        numeric = np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
        out.numbers.resize(numeric.shape[0])
        for i in range(out.numbers.size()):
            out.numbers[i] = numeric[i]
    return out


cdef object _p5_value_array(const P5Value& value):
    cdef size_t i
    cdef double[::1] numeric
    if value.object_kind:
        out = np.empty(value.numbers.size(), dtype=object)
        for i in range(value.numbers.size()):
            out[i] = (value.strings[i].decode("utf-8") if value.string_mask[i] else value.numbers[i])
        return out
    if value.textual:
        out = np.empty(value.strings.size(), dtype=object)
        for i in range(value.strings.size()):
            out[i] = value.strings[i].decode("utf-8")
    else:
        out = np.empty(value.numbers.size(), dtype=np.float64)
        numeric = out
        for i in range(value.numbers.size()):
            numeric[i] = value.numbers[i]
    return out


def port_p5_evaluate_nets(tree, net, area, boundary, secondary, int64_t dbu,
                          variables=None):
    """Execute a parsed net program over whole compiled columns.

    Returns
    -------
    tuple
        Written property columns and the skip mask.
    """
    cdef P5Expr program = _p5_expr(tree)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View nv = _p5_column(net, hold), av = _p5_column(area, hold), bv = _p5_column(boundary, hold)
    cdef vector[P5NetMeasure] measures
    cdef P5NetMeasure measure
    cdef cppmap[string, P5Value] params
    cdef P5ExpressionResult out
    cdef pair[string, P5Value] entry
    for name, totals in secondary.items():  # loop-ok: secondary layers
        measure.name = str(name).encode("utf-8")
        measure.area = _p5_copy(totals[0])
        measure.boundary = _p5_copy(totals[1])
        measures.push_back(measure)
    for name, value in (variables or {}).items():  # loop-ok: arguments
        params[str(name).encode("utf-8")] = _p5_value(value)
    with nogil:
        out = p5_evaluate_nets(program, nv, av, bv, measures, dbu, params)
    written = {}
    for entry in out.written:  # loop-ok: property columns
        written[entry.first.decode("utf-8")] = _p5_value_array(entry.second)
    return written, _p5_take_as(out.skipped, bool)


def port_p5_property_rows(column, present, net, keys=None):
    """Wrap selected native property values as final output columns.

    Returns
    -------
    array
        Per-ring numeric or text values, with absent entries blanked.
    """
    arr = np.asarray(column)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View ids = _p5_column(net, hold), kv = _p5_column(keys, hold)
    cdef P5View mask = _p5_column(present, hold)
    cdef size_t i
    cdef int64_t j
    cdef const double[::1] numeric
    cdef double[::1] dest
    cdef double absent = float("nan")
    cdef object[:] texts, target
    cdef vector[int64_t] looked
    if keys is not None:
        with nogil:
            looked = p5_lookup_keys(kv, ids)
        ids = _p5_of(looked)
    if arr.ndim != 1 or arr.shape[0] != mask.size():
        raise ValueError("property: value and presence column lengths differ")
    for i in range(ids.size()):
        if ids[i] < 0 or ids[i] >= arr.shape[0]:
            raise ValueError("property: row index outside value column")
    if arr.dtype == object or arr.dtype.kind in ("U", "S"):
        texts = np.ascontiguousarray(arr, dtype=object)
        out = np.empty(ids.size(), dtype=object)
        target = out
        for i in range(ids.size()):
            j = ids[i]
            target[i] = texts[j] if mask[j] else None
    else:
        numeric = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty(ids.size(), dtype=np.float64)
        dest = out
        with nogil:
            for i in range(ids.size()):
                j = ids[i]
                dest[i] = numeric[j] if mask[j] else absent
    return out


def port_p5_same_rings(a, b):
    """Compare complete ring streams in C++.

    Returns
    -------
    bool
        True when the streams have identical rows and vertices.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View ax = _p5_column(a[0], hold), ay = _p5_column(a[1], hold), az = _p5_column(a[2], hold)
    cdef P5View bx = _p5_column(b[0], hold), by = _p5_column(b[1], hold), bz = _p5_column(b[2], hold)
    cdef cppbool result
    with nogil:
        result = p5_same_rings(ax, ay, az, bx, by, bz)
    return result


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5NamedColumn "davinci::port::p5::NamedColumn":
        vector[string] names
        vector[int64_t] labels
    cdef cppclass P5NameRule "davinci::port::p5::NameRule":
        string cell
        cppbool has_cell
        vector[string] names
    vector[int64_t] p5_name_remap "davinci::port::p5::name_remap"(
        int64_t, const vector[P5NamedColumn]&, const vector[P5NameRule]&,
        const vector[P5NameRule]&, const string&, int) except + nogil
    P5Rings p5_text_markers "davinci::port::p5::text_markers"(
        P5View, P5View) except + nogil
    vector[string] p5_take_texts "davinci::port::p5::take_texts"(
        const vector[string]&, P5View) except + nogil
    vector[int64_t] p5_keep_rows "davinci::port::p5::keep_rows"(P5View) except + nogil
    vector[int64_t] p5_carry_totals "davinci::port::p5::carry_totals"(
        P5View, P5View, int64_t) except + nogil


cdef vector[P5NameRule] _p5_name_rules(rules, bint implicit):
    cdef vector[P5NameRule] out
    cdef P5NameRule rule
    for cell, names in rules:  # loop-ok: declarations
        rule.has_cell = cell is not None
        rule.cell = str(cell).encode("utf-8") if cell is not None else b""
        rule.names = _text_list([names] if implicit else names)
        out.push_back(rule)
    return out


def port_p5_name_remap(int64_t nets, columns, implicit, explicit, top, int threads=0):
    """Apply implicit and explicit joins over complete label columns.

    Returns
    -------
    array
        Root per original net id.
    """
    cdef vector[P5NamedColumn] names
    cdef P5NamedColumn column
    cdef vector[P5NameRule] ir = _p5_name_rules(implicit, True), er = _p5_name_rules(explicit, False)
    cdef string top_name = str(top).encode("utf-8")
    cdef vector[int64_t] out
    for strings, labels in columns:  # loop-ok: text layers
        column.names = (<PortP5TextColumn>strings)._data if isinstance(strings, PortP5TextColumn) else _text_list(strings)
        column.labels = _p5_copy(labels)
        names.push_back(column)
    with nogil:
        out = p5_name_remap(nets, names, ir, er, top_name, threads)
    return _p5_take(out)


def port_p5_text_markers(x, y):
    """Make two-dbu square markers around placed label points.

    Returns
    -------
    tuple
        Marker ring stream.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold)
    cdef P5Rings out
    with nogil:
        out = p5_text_markers(xv, yv)
    return _p5_take(out.x), _p5_take(out.y), _p5_take(out.sizes)


def port_p5_take_texts(names, source, bint own=False):
    """Expose placed label strings in the same order as their markers.

    Returns
    -------
    list
        Output string interface.
    """
    cdef vector[string] values = _text_list(names), out
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View src = _p5_column(source, hold)
    cdef size_t i
    with nogil:
        out = p5_take_texts(values, src)
    if own:
        return PortP5TextColumn.wrap(move(out))
    return [out[i].decode("utf-8") for i in range(out.size())]


def port_p5_keep_rows(skip):
    """Return rows retained by a compiled skip mask.

    Returns
    -------
    array
        Kept row ids.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sv = _p5_column(skip, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_keep_rows(sv)
    return _p5_take(out)


def port_p5_carry_totals(values, remap, int64_t nets):
    """Carry exact totals through an incremental extraction's net join.

    Returns
    -------
    array
        Per-net integer totals.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold), rv = _p5_column(remap, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_carry_totals(vv, rv, nets)
    return _p5_take(out)


cdef extern from "port/p5/interactions.hpp" namespace "davinci::port::p5":
    cdef cppclass P5InteractionMap "davinci::port::p5::InteractionMap":
        vector[int64_t] first, second, ptr, mirror, dx, dy
        vector[double] angle, mag
        vector[int64_t] lp, lq, la, lc, lr, lcell
        cppbool refused
    P5InteractionMap p5_interaction_map "davinci::port::p5::interaction_map"(
        const CHierarchyView&, const CRowsView&, int64_t, int64_t, int,
        CSharedPlacements, P5View) except + nogil
    P5InteractionMap p5_retained_interaction_map "davinci::port::p5::retained_interaction_map"(
        const CResolvePlan64&, const CRowsView&, P5View,
        P5View, const vector[double]&, const vector[double]&,
        P5View, int64_t, int, P5View, cppbool) except + nogil
    cppbool p5_unit_magnification "davinci::port::p5::unit_magnification"(
        const double*, size_t) noexcept nogil
    vector[int64_t] p5_raise_groups "davinci::port::p5::raise_groups"(
        P5View, P5View, P5View,
        P5View, P5View, P5View,
        P5View) except + nogil
    cdef cppclass P5GroupGeometry "davinci::port::p5::GroupGeometry":
        P5Rings rings
        vector[int64_t] group, variant
        cppbool refused
    P5GroupGeometry p5_merge_groups "davinci::port::p5::merge_groups"(
        P5View, P5View, P5View,
        P5View, P5View, P5View,
        P5View, P5View, cppbool, int64_t, int, cppbool) except + nogil
    int64_t p5_group_union_calls "davinci::port::p5::group_union_calls"()


def port_p5_group_union_calls():
    """Return the union / coverage engine calls merge_groups made since load -- scaling tests."""
    return p5_group_union_calls()


def port_p5_interaction_map(dict hier, dict rows, int64_t top, int64_t halo=0,
                            int threads=0, PlacementTable placements=None, side=None):
    """Find hierarchical pairs, lattice contacts and relative frames in C++.

    Returns
    -------
    tuple or None
        Pair columns, lattice columns and frame CSR; None for a refused map.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView r = _rows_view(rows, keep)
    cdef CSharedPlacements shared
    cdef P5InteractionMap out
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View sides = _p5_column(side, hold)
    if side is not None and len(side) != len(rows["sizes"]):
        raise ValueError("interaction map: side column length differs from rows")
    if placements is not None:
        shared = placements._impl
    if halo < 0:
        raise ValueError("halo must be a non-negative dbu distance")
    with nogil:
        out = p5_interaction_map(h, r, top, halo, threads, shared, sides)
    return _p5_map_result(out, np.asarray(rows["x"]).dtype)


cdef object _p5_map_result(P5InteractionMap& out, object width):
    if out.refused:
        return None
    angles = _copy_double(out.angle)
    return ((_p5_take(out.first), _p5_take(out.second)),
            (_p5_take(out.lp), _p5_take(out.lq), _p5_take(out.la),
             _p5_take(out.lc), _p5_take(out.lr), _p5_take(out.lcell)),
            {"ptr": _p5_take(out.ptr), "angle": angles,
             "mag": _copy_double(out.mag) if out.mag.size() else facade_sequence(len(angles), "float64", 1),
             "mirror": _p5_take_as(out.mirror, bool),
             "dx": _p5_take_as(out.dx, width),
             "dy": _p5_take_as(out.dy, width)})


def port_p5_raise_groups(top_cell, group_of, first, second, cells, idom, depth):
    """Raise group frames to every lattice contact's common ancestor.

    Returns
    -------
    array
        One resolution cell per group.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View tv = _p5_column(top_cell, hold), gv = _p5_column(group_of, hold)
    cdef P5View fv = _p5_column(first, hold), sv = _p5_column(second, hold), cv = _p5_column(cells, hold)
    cdef P5View iv = _p5_column(idom, hold), dv = _p5_column(depth, hold)
    cdef vector[int64_t] out
    with nogil:
        out = p5_raise_groups(tv, gv, fv, sv, cv, iv, dv)
    return _p5_take(out)


def port_p5_merge_groups(x, y, sizes, pid, group_of, top_cell, ident,
                         selected=None, int64_t overlap=1, int threads=0):
    """Merge lifted rows per interaction group in compiled columns.

    Returns
    -------
    dict
        Ring coordinates, sizes, frame variants and group ids.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold), sv = _p5_column(sizes, hold)
    cdef P5View pv = _p5_column(pid, hold), gv = _p5_column(group_of, hold), tv = _p5_column(top_cell, hold)
    cdef P5View iv = _p5_column(ident, hold), selectedv = _p5_column(selected, hold)
    cdef bint has_selection = selected is not None, narrow = np.asarray(x).dtype == np.int32
    cdef P5GroupGeometry out
    with nogil:
        out = p5_merge_groups(xv, yv, sv, pv, gv, tv, iv, selectedv, has_selection, overlap, threads, narrow)
    if out.refused:
        return None
    return {"x": _p5_take(out.rings.x), "y": _p5_take(out.rings.y), "sizes": _p5_take(out.rings.sizes),
            "group": _p5_take(out.group), "cell_trans_id": _p5_take(out.variant)}


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cppbool p5_all_equal "davinci::port::p5::all_equal"(P5View, int64_t) except + nogil


def port_p5_all_equal(values, int64_t value):
    """Test an entire integer column against one value in C++.

    Returns
    -------
    bool
        Whether every item equals the scalar.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef cppbool result
    with nogil:
        result = p5_all_equal(vv, value)
    return result


def port_p5_concat(columns, bint boolean=False):
    """Marshal several native columns into a single output buffer.

    Returns
    -------
    array
        Concatenated output, with the requested interface dtype.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef vector[P5View] views
    cdef vector[int64_t] out
    cdef vector[uint8_t] flags
    cdef size_t total = 0, at = 0, i, j
    for column in columns:  # loop-ok: layer columns
        views.push_back(_p5_column(column, hold))
        total += views.back().size()
    with nogil:
        if boolean:
            flags.resize(total)
            for i in range(views.size()):
                for j in range(views[i].size()):
                    flags[at] = views[i][j] != 0
                    at += 1
        else:
            out.resize(total)
            for i in range(views.size()):
                for j in range(views[i].size()):
                    out[at] = views[i][j]
                    at += 1
    return _p5_take_flags(flags) if boolean else _p5_take(out)


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5StackEdge "davinci::port::p5::StackEdge":
        int64_t a, b
        P5View first, second
    cdef cppclass P5StackLabels "davinci::port::p5::StackLabels":
        vector[vector[int64_t]] labels
        int64_t groups
    P5StackLabels p5_stack_components "davinci::port::p5::stack_components"(
        P5View, const vector[P5StackEdge]&, int) except + nogil


def port_p5_stack_labels(counts, edges, int threads=0):
    """Label a stack from declared edge columns in a single C++ call.

    Returns
    -------
    tuple
        One component column per layer and the net count.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View cv = _p5_column(counts, hold)
    cdef vector[P5StackEdge] ev
    cdef P5StackEdge edge
    cdef P5StackLabels out
    cdef size_t i
    for a, b, first, second in edges:  # loop-ok: declared layer pairs
        edge.a, edge.b = a, b
        edge.first, edge.second = _p5_column(first, hold), _p5_column(second, hold)
        ev.push_back(edge)
    with nogil:
        out = p5_stack_components(cv, ev, threads)
    return [_p5_take(out.labels[i]) for i in range(out.labels.size())], out.groups


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    size_t p5_unique_count "davinci::port::p5::unique_count"(P5View) except + nogil


def port_p5_unique_count(values):
    """Count distinct integer ids in C++.

    Returns
    -------
    int
        Number of distinct values.
    """
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(values, hold)
    cdef size_t result
    with nogil:
        result = p5_unique_count(vv)
    return result


cdef class _P5Buffer:
    """Interface buffer pinning its owning C++ column."""
    cdef object _owner
    cdef void* _data
    cdef Py_ssize_t _shape, _stride
    cdef bytes _format

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        buffer.buf = self._data
        buffer.obj = self
        buffer.len = self._shape * self._stride
        buffer.readonly = 0
        buffer.itemsize = self._stride
        buffer.format = self._format
        buffer.ndim = 1
        buffer.shape = &self._shape
        buffer.strides = &self._stride
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer* buffer):
        pass


cdef object _p5_buffer_view(object owner, const void* data, size_t count,
                             Py_ssize_t itemsize, bytes fmt):
    cdef _P5Buffer buffer = _P5Buffer.__new__(_P5Buffer)
    buffer._owner = owner
    buffer._data = <void*>data
    buffer._shape = count
    buffer._stride = itemsize
    buffer._format = fmt
    return np.asarray(buffer)


_P5_HELD = (np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.uint32), np.dtype(np.bool_))


cdef class PortP5Column:
    """A retained engine column: the array itself, HELD, not copied.

    1.2.0's extraction records and label tables held their numpy arrays; the
    port had copied each into native storage (and every stream's coordinates
    into ``CopyStreams``). An engine column is written once and then only read.

    Parameters
    ----------
    values : array-like
        A contiguous int64, int32, uint32 or bool column is held as it is; a
        broadcast constant stays one int64 value; any other integer column is
        copied once to int64 (counted in ``port_p5_bytes_copied``).
    """
    cdef object _array

    def __init__(self, values):
        global _p5_bytes_in
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError("native column must be one-dimensional")
        if arr.shape[0] and arr.strides[0] == 0:
            arr = np.broadcast_to(np.asarray(int(arr[0]), dtype=np.int64), (arr.shape[0],))
        elif arr.dtype not in _P5_HELD:
            arr = np.ascontiguousarray(_integers("graph column", arr, 1), dtype=np.int64)
            _p5_bytes_in += arr.nbytes
        elif not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
            _p5_bytes_in += arr.nbytes
        self._array = arr

    def __len__(self):
        return self._array.shape[0]

    @property
    def shape(self):
        return self._array.shape

    @property
    def size(self):
        return self._array.shape[0]

    @property
    def dtype(self):
        return self._array.dtype

    def __array__(self, dtype=None, copy=None):
        held = self._array
        if dtype is not None and np.dtype(dtype) != held.dtype:
            return held.astype(dtype)
        return held.copy() if copy else held

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __iter__(self):
        return iter(np.asarray(self))

    def tolist(self):
        return np.asarray(self).tolist()

    def astype(self, dtype, copy=True):
        return np.asarray(self).astype(dtype, copy=copy)


cdef class PortP5Columns:
    """A small tuple of compiled buffer handles, with lazy interface views.

    Parameters
    ----------
    columns : iterable
        Layer columns to own; None entries are metadata sentinels.
    """
    cdef list _columns

    def __init__(self, columns):
        self._columns = [column if column is None or isinstance(column, PortP5Column)
                         else PortP5Column(column) for column in columns]

    def __len__(self):
        return len(self._columns)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(None if c is None else np.asarray(c) for c in self._columns[key])
        column = self._columns[key]
        return None if column is None else np.asarray(column)

    def __iter__(self):
        return iter(tuple(None if c is None else np.asarray(c) for c in self._columns))

    def column(self, key):
        """Return an owning handle without exposing a NumPy view.

        Returns
        -------
        PortP5Column or None
            The retained buffer.
        """
        return self._columns[key]


cdef class PortP5Geometry:
    """Immutable per-net geometry and totals owned by the compiled core."""
    cdef P5NetGeometry _data

    @staticmethod
    cdef PortP5Geometry wrap(P5NetGeometry value):
        cdef PortP5Geometry out = PortP5Geometry.__new__(PortP5Geometry)
        out._data = move(value)
        return out

    def __len__(self):
        return 4

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(4)))
        if key == 0:
            return (_p5_buffer_view(self, self._data.rings.x.data(), self._data.rings.x.size(), 8, b"q"),
                    _p5_buffer_view(self, self._data.rings.y.data(), self._data.rings.y.size(), 8, b"q"),
                    _p5_buffer_view(self, self._data.rings.sizes.data(), self._data.rings.sizes.size(), 8, b"q"))
        if key == 1:
            return _p5_buffer_view(self, self._data.net.data(), self._data.net.size(), 8, b"q")
        if key == 2:
            return _p5_buffer_view(self, self._data.area.data(), self._data.area.size(), 8, b"q")
        if key == 3:
            return _p5_buffer_view(self, self._data.boundary.data(), self._data.boundary.size(), 8, b"q")
        raise IndexError(key)

    def __iter__(self):
        return iter((self[0], self[1], self[2], self[3]))


from libcpp.algorithm cimport count as _p5_count


cdef class PortP5TextColumn:
    """Placed label names retained by the compiled extraction."""
    cdef vector[string] _data

    @staticmethod
    cdef PortP5TextColumn wrap(vector[string] values):
        cdef PortP5TextColumn out = PortP5TextColumn.__new__(PortP5TextColumn)
        out._data = move(values)
        return out

    def __len__(self):
        return self._data.size()

    def __getitem__(self, Py_ssize_t key):
        if key < 0:
            key += self._data.size()
        if key < 0 or <size_t>key >= self._data.size():
            raise IndexError(key)
        return self._data[key].decode("utf-8")


    def count(self, value):
        """Count a label name in the owning compiled column.

        Returns
        -------
        int
            Occurrences of the supplied string.
        """
        if not isinstance(value, str):
            return 0
        cdef string key = value.encode("utf-8")
        cdef Py_ssize_t result
        with nogil:
            result = _p5_count(self._data.begin(), self._data.end(), key)
        return result

    def __contains__(self, value):
        return self.count(value) != 0


def port_p5_unit_magnification(values):
    """Check a complete magnification column without a Python reduction.

    Returns
    -------
    bool
        Whether every retained variant has unit magnification.
    """
    cdef const double[::1] data = np.ascontiguousarray(values, dtype=np.float64)
    cdef const double* ptr = NULL
    cdef cppbool result
    if data.shape[0]:
        ptr = &data[0]
    with nogil:
        result = p5_unit_magnification(ptr, data.shape[0])
    return result


cdef extern from "port/p5/interactions.hpp" namespace "davinci::port::p5":
    cdef cppclass P5GroupLift "davinci::port::p5::GroupLift":
        P5Rings rings
        vector[int64_t] pid
    P5GroupLift p5_lift_groups "davinci::port::p5::lift_groups"(
        const CResolvePlan64&, P5View, P5View,
        P5View, P5View, P5View,
        const vector[double]&, const vector[double]&, P5View,
        P5View, P5View, P5View,
        cppbool, cppbool, int) except + nogil


cdef vector[double] _p5_doubles(values):
    cdef const double[::1] data = np.ascontiguousarray(values, dtype=np.float64)
    cdef vector[double] out
    out.resize(data.shape[0])
    if data.shape[0]:
        memcpy(out.data(), &data[0], data.shape[0]*sizeof(double))
    return out


cdef CResolvePlan64 _p5_lift_plan(dict plan, list keep, int64_t* dummy):
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    for names in (("s_parent", "s_ref_cell", "s_ref_ct", "s_dx", "s_dy"),
                  ("a_parent", "a_ref_cell", "a_ref_ct", "a_x", "a_y", "a_cols", "a_rows", "a_csx", "a_csy", "a_rsx", "a_rsy")):
        if any(len(plan[name]) != len(plan[names[0]]) for name in names):
            raise ValueError("interaction groups: invalid placement columns")
    if p.n_cells < 0 or len(plan["level"]) != p.n_cells:
        raise ValueError("interaction groups: invalid cell levels")
    p.level = _i64_ptr(plan["level"], keep, dummy)
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, dummy)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, dummy)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, dummy)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, dummy)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, dummy)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, dummy)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, dummy)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, dummy)
    p.a_x = _i64_ptr(plan["a_x"], keep, dummy)
    p.a_y = _i64_ptr(plan["a_y"], keep, dummy)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, dummy)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, dummy)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, dummy)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, dummy)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, dummy)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, dummy)
    return p


def port_p5_retained_interaction_map(dict plan, x, y, sizes, variant,
                                    int64_t halo=0, int threads=0, side=None,
                                    bint original_array_ids=True):
    """Find a stored operand's map, including general placement frames.

    Returns
    -------
    tuple or None
        Pair, lattice and relative-frame columns; None for unusable row
        attribution or a scaled halo query.
    """
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef CResolvePlan64 p = _p5_lift_plan(plan, keep, &dummy)
    p.top = int(plan["top"])
    if p.top < 0 or p.top >= p.n_cells or len(plan["e_parent"]) != len(plan["e_child"]):
        raise ValueError("interaction map: invalid top or graph columns")
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &dummy)
    p.e_child = _i64_ptr(plan["e_child"], keep, &dummy)
    p.n_edges = len(plan["e_parent"])
    # The row-cell pointer is replaced by the compiled variant gather.
    cdef CRowsView r = _rows_view(dict(x=x, y=y, sizes=sizes, cell=variant), keep)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View vv = _p5_column(variant, hold), cv = _p5_column(plan["cell_of"], hold)
    cdef P5View mv = _p5_column(plan["ct_mirror"], hold), sides = _p5_column(side, hold)
    cdef vector[double] av = _p5_doubles(plan["ct_angle"]), mag = _p5_doubles(plan["ct_mag"])
    cdef P5InteractionMap out
    if halo < 0:
        raise ValueError("halo must be a non-negative dbu distance")
    if side is not None and len(side) != len(sizes):
        raise ValueError("interaction map: side column length differs from rows")
    with nogil:
        out = p5_retained_interaction_map(p, r, vv, cv, av, mag, mv,
                                         halo, threads, sides, original_array_ids)
    return _p5_map_result(out, np.asarray(x).dtype)


def port_p5_lift_groups(dict plan, x, y, sizes, variant, group_of, top_cell,
                         selected=None, int threads=0):
    """Lift whole interaction groups, including general placement transforms.

    Returns
    -------
    tuple
        Coordinates, sizes and original stored-row ids, owned by C++ buffers.
    """
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef CResolvePlan64 p = _p5_lift_plan(plan, keep, &dummy)
    cdef list hold = []  # the input arrays, alive for the compiled call
    cdef P5View xv = _p5_column(x, hold), yv = _p5_column(y, hold), sv = _p5_column(sizes, hold)
    cdef P5View vv = _p5_column(variant, hold), cv = _p5_column(plan["cell_of"], hold)
    cdef P5View mv = _p5_column(plan["ct_mirror"], hold)
    cdef P5View gv = _p5_column(group_of, hold), tv = _p5_column(top_cell, hold), sel = _p5_column(selected, hold)
    cdef vector[double] av = _p5_doubles(plan["ct_angle"]), mag = _p5_doubles(plan["ct_mag"])
    cdef bint has_selection = selected is not None, narrow = np.asarray(x).dtype == np.int32
    cdef P5GroupLift out
    with nogil:
        out = p5_lift_groups(p, xv, yv, sv, vv, cv, av, mag, mv, gv, tv, sel, has_selection, narrow, threads)
    width = np.asarray(x).dtype
    return (_p5_take_as(out.rings.x, width),
            _p5_take_as(out.rings.y, width), _p5_take(out.rings.sizes), _p5_take(out.pid))


cdef extern from "port/p5/run_context.hpp" namespace "davinci::port::p5":
    cdef cppclass NativeRunContext "davinci::port::p5::RunContext":
        int threads, coordinate_bits
        double memory_gb
        cppbool accelerated
        void configure(int, int, const string&, cppbool, double) except +
        const char* device()
        int width(const string&) except +
    NativeRunContext& native_run_context "davinci::port::p5::run_context"()

    cdef cppclass NativeThreadResources "davinci::port::p5::ThreadResources":
        int machine_cores, usable_cores, idle_cores, reserve_cores, default_threads
    NativeThreadResources native_thread_resources "davinci::port::p5::thread_resources"() except +
    NativeThreadResources native_plan_threads "davinci::port::p5::plan_threads"(int, int, int, int) except +
    int native_parse_cpu_quota "davinci::port::p5::parse_cpu_quota"(const string&) except +


def run_context_resources():
    """Read the cached native resource observation as small scalars."""
    cdef NativeThreadResources value = native_thread_resources()
    return {"machine_cores": value.machine_cores, "usable_cores": value.usable_cores,
            "idle_cores": value.idle_cores, "reserve_cores": value.reserve_cores}


def _thread_plan(int machine, int usable, int idle, int host_team):
    """Evaluate the native default rule with supplied resource observations."""
    cdef NativeThreadResources value = native_plan_threads(machine, usable, idle, host_team)
    return value.default_threads, value.reserve_cores


def _parse_cpu_quota(str text):
    """Parse cpu.max text: rounded-up CPUs, or zero for unlimited."""
    return native_parse_cpu_quota(text.encode())


def configure_run_context(int threads, int ceiling, str device, bint native,
                          double memory_gb):
    """Set the scalar settings of this thread's compiled run context."""
    native_run_context().configure(threads, ceiling, device.encode(), native, memory_gb)


def run_context_threads():
    """Read the resolved native team size."""
    return native_run_context().threads


def run_context_device():
    """Read the effective device without importing a tensor backend."""
    return native_run_context().device().decode()


def run_context_width(str dtype):
    """Validate coordinate metadata and retain its width in the context."""
    return native_run_context().width(dtype.encode())


def run_context_memory():
    """Read the configured ceiling, or None for no explicit ceiling."""
    cdef double value = native_run_context().memory_gb
    return None if value < 0 else value


def run_context_accelerated(value=None):
    """Read or set the native accelerated-block state; return its old value."""
    cdef cppbool before = native_run_context().accelerated
    if value is not None:
        native_run_context().accelerated = bool(value)
    return bool(before)


cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    uint64_t p5_ring_starts_read "davinci::port::p5::ring_starts_read"() nogil


def port_p5_ring_starts_read():
    """How many ring sizes the ring-offset prefix has read in this process.

    Returns
    -------
    int
        A whole-layer prefix rebuilt per group or net adds rings x groups;
        one shared by a call adds about the call's rings.
    """
    return int(p5_ring_starts_read())
