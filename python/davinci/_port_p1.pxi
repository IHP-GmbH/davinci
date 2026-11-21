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
# Whole-column shape and edge generators.
from libc.stdlib cimport malloc

cdef extern from "port/p1/generators.hpp" namespace "davinci::port::p1":
    cdef cppclass P1VariantSelection "davinci::port::p1::VariantSelection":
        vector[int64_t] orthogonal, quarter, nonorthogonal, mirror
        vector[double] angles, magnifications
    P1VariantSelection p1_variant_selection "davinci::port::p1::variant_selection"(
        const vector[double]&, const vector[double]&, const vector[int64_t]&) except + nogil
    vector[vector[int64_t]] p1_rings "davinci::port::p1::rings"(
        const vector[vector[int64_t]]&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_edges "davinci::port::p1::edges"(
        const vector[vector[int64_t]]&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_pairs "davinci::port::p1::pairs"(
        const vector[vector[int64_t]]&, const vector[int64_t]&, int) except + nogil
    vector[vector[int64_t]] p1_gather "davinci::port::p1::gather"(
        const vector[vector[int64_t]]&, const vector[int64_t]&) except + nogil
    vector[int64_t] p1_parity "davinci::port::p1::parity"(
        const CHierarchyView&, const vector[int64_t]&) except + nogil
    cppbool p1_regular "davinci::port::p1::regular"(
        const vector[double]&, const vector[double]&) except + nogil
    cppbool p1_unmagnified "davinci::port::p1::unmagnified"(const vector[double]&) except + nogil
    cppbool p1_quarter_turns "davinci::port::p1::quarter_turns"(const vector[double]&) except + nogil
    cppbool p1_isolated_frames "davinci::port::p1::isolated_frames"(
        const CRingSpan&, const CRingSpan&, const int64_t*, const int64_t*, int64_t,
        const int64_t*, int64_t, int) except + nogil
    cppbool p1_isolated_cell_rows "davinci::port::p1::isolated_cell_rows"(
        const CRingSpan&, const int64_t*, const int64_t*, int64_t,
        const int64_t*, int64_t, int) except + nogil
    cppbool p1_any_mirrored "davinci::port::p1::any_mirrored"(const vector[int64_t]&) except + nogil
    cppbool p1_simple_rings "davinci::port::p1::simple_rings"(
        const vector[vector[int64_t]]&) except + nogil
    vector[vector[int64_t]] p1_corner_frames "davinci::port::p1::corner_frames"(
        uint32_t, const vector[vector[int64_t]]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[double]&) except + nogil
    int64_t p1_corner_frame_tidy_call_count "davinci::port::p1::corner_frame_tidy_call_count"() nogil
    vector[vector[int64_t]] p1_generator_frames "davinci::port::p1::generator_frames"(
        uint32_t, const vector[vector[int64_t]]&, const vector[int64_t]&,
        const vector[int64_t]&, int, const vector[int64_t]&) except + nogil
    cppbool p1_generator_commutes "davinci::port::p1::generator_commutes"(
        const vector[vector[int64_t]]&, const vector[double]&,
        const vector[double]&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_select "davinci::port::p1::select"(
        const vector[vector[int64_t]]&, const vector[int64_t]&) except + nogil
    vector[vector[int64_t]] p1_metadata "davinci::port::p1::metadata"(
        const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_curved "davinci::port::p1::curved"(
        CPolygonSet&, uint32_t, int, const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_curved_columns "davinci::port::p1::curved_columns"(
        uint32_t, const vector[vector[int64_t]]&, int, const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_hulls "davinci::port::p1::hulls"(
        CPolygonSet&) except + nogil


cdef object _p1_column(vector[int64_t]& src, int width):
    """A C++ allocated column exposed as a NumPy view, with checked narrowing."""
    cdef size_t i, n=src.size()
    cdef view.array owner
    cdef int32_t* narrow
    cdef int64_t* wide
    cdef uint32_t* unsigned_col
    cdef uint8_t* bits
    if width == 8 or width == 9:
        bits=<uint8_t*>malloc(max(n, 1))
        if bits == NULL:
            raise MemoryError()
        for i in range(n):
            bits[i]=bool(src[i]) if width == 8 else <uint8_t>src[i]
        owner=<uint8_t[:max(n, 1)]>bits
    elif width == 33:
        unsigned_col=<uint32_t*>malloc(max(n, 1)*sizeof(uint32_t))
        if unsigned_col == NULL:
            raise MemoryError()
        for i in range(n):
            if src[i] < 0 or src[i] > 4294967295:
                free(unsigned_col)
                raise OverflowError("row metadata exceeds uint32")
            unsigned_col[i]=<uint32_t>src[i]
        owner=<uint32_t[:max(n, 1)]>unsigned_col
    elif width == 32:
        narrow=<int32_t*>malloc(max(n, 1)*sizeof(int32_t))
        if narrow == NULL:
            raise MemoryError()
        for i in range(n):
            if src[i] < -2147483648 or src[i] > 2147483647:
                free(narrow)
                raise OverflowError("generated coordinate leaves the run's 32-bit width")
            narrow[i]=<int32_t>src[i]
        owner=<int32_t[:max(n, 1)]>narrow
    else:
        wide=<int64_t*>malloc(max(n, 1)*sizeof(int64_t))
        if wide == NULL:
            raise MemoryError()
        if n:
            memcpy(wide, src.data(), n*sizeof(int64_t))
        owner=<int64_t[:max(n, 1)]>wide
    owner.callback_free_data=free
    return np.asarray(owner)[:n].view(bool) if width == 8 else np.asarray(owner)[:n]



from libc.stdint cimport int16_t, uint16_t
from cython cimport boundscheck, wraparound

ctypedef fused _P1Integer:
    int8_t
    uint8_t
    int16_t
    uint16_t
    int32_t
    uint32_t
    int64_t
    uint64_t


@boundscheck(False)
@wraparound(False)
cdef void _p1_copy(const _P1Integer[:] column, vector[int64_t]& out) except *:
    """Copy or widen a strided integer buffer in compiled code."""
    cdef size_t n=column.shape[0], i
    out.resize(n)
    with nogil:
        for i in range(n):
            out[i]=<int64_t>column[i]


cdef void _p1_load(vector[int64_t]& out, values) except *:
    """Transport an integer interface column without NumPy dtype computation."""
    if hasattr(values, "shape") and len(values.shape) == 1 and values.shape[0] == 0:
        out.clear()
        return
    if hasattr(values, "detach"):
        values=values.detach().cpu().numpy()
    column=np.asarray(values)
    if column.ndim != 1:
        raise ValueError("native columns must be one-dimensional")
    if not column.size:
        out.clear()
        return
    if column.dtype == np.bool_:
        column=column.view(np.uint8)
    if column.dtype == np.int64:
        _p1_copy[int64_t](column,out)
    elif column.dtype == np.int32:
        _p1_copy[int32_t](column,out)
    elif column.dtype == np.uint32:
        _p1_copy[uint32_t](column,out)
    elif column.dtype == np.uint8:
        _p1_copy[uint8_t](column,out)
    elif column.dtype == np.int8:
        _p1_copy[int8_t](column,out)
    elif column.dtype == np.int16:
        _p1_copy[int16_t](column,out)
    elif column.dtype == np.uint16:
        _p1_copy[uint16_t](column,out)
    elif column.dtype == np.uint64:
        _p1_copy[uint64_t](column,out)
    else:
        raise TypeError("native columns must hold integers")


cdef vector[vector[int64_t]] _p1_input(columns):
    cdef vector[vector[int64_t]] data
    data.resize(len(columns))
    cdef size_t k
    for k in range(len(columns)):
        if columns[k] is None:
            data[k].resize(data[0].size(), 0)
        else:
            _p1_load(data[k], columns[k])
    return data


cdef vector[double] _p1_doubles(values):
    """Transport floating variant columns with compiled buffer reads."""
    cdef const double[:] column=np.asarray(values,dtype=np.float64)
    cdef vector[double] out
    cdef size_t i, n=column.shape[0]
    out.resize(n)
    with nogil:
        for i in range(n):
            out[i]=column[i]
    return out


cdef object _p1_double_column(vector[double]& src):
    """Expose a native floating buffer as a view, including empty columns."""
    cdef size_t n=src.size()
    cdef double* data=<double*>malloc(max(n, 1)*sizeof(double))
    cdef view.array owner
    if data == NULL:
        raise MemoryError()
    if n:
        memcpy(data, src.data(), n*sizeof(double))
    owner=<double[:max(n, 1)]>data
    owner.callback_free_data=free
    return np.asarray(owner)[:n]


def port_p1_variant_matrix(columns):
    """Classify and gather whole variant columns, reusing the core's entries."""
    from davinci._core import linear_entries

    cdef vector[double] angles=_p1_doubles(columns["angle"])
    cdef vector[double] magnifications=_p1_doubles(columns["mag"])
    cdef vector[int64_t] mirrors
    _p1_load(mirrors, columns["mirror"])
    cdef P1VariantSelection selected
    with nogil:
        selected=p1_variant_selection(angles, magnifications, mirrors)
    a, b, c, d=linear_entries(_p1_double_column(selected.angles),
                              _p1_double_column(selected.magnifications),
                              _p1_column(selected.mirror, 9))
    return {"a": a, "b": b, "c": c, "d": d,
            "nvid": _p1_column(selected.nonorthogonal, 64),
            "ortho": _p1_column(selected.orthogonal, 8),
            "q": _p1_column(selected.quarter, 9),
            "m": np.ascontiguousarray(columns["mirror"])}


cdef object _p1_output(vector[vector[int64_t]]& data, int width, int kind):
    cdef size_t k
    answer=[]
    for k in range(data.size()):
        answer.append(_p1_column(data[k], width if (kind == 0 and k < 2) or
                                 (kind == 1 and k > 0) or kind == 2 else 64))
    return tuple(answer)


def port_p1_rings(columns, int op=0, args=(), values=(), int width=64):
    """Execute a whole-ring generator with the interpreter lock released."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef vector[double] v=values
    with nogil:
        out=p1_rings(data,op,a,v)
    return _p1_output(out,width,1 if op in (7, 9) or (op == 1 and len(args) > 9 and args[9]) else 0)


cdef extern from "port/p1/generators.hpp" namespace "davinci::port::p1":
    int64_t p1_extend_edge_count "davinci::port::p1::extend_edge_count"(cppbool, cppbool) nogil


def port_p1_extend_counts(bint reset=False):
    """Edges ``extended`` took with an exact integer length and with the exact search, since the last reset."""
    return {"exact": p1_extend_edge_count(True, reset), "searched": p1_extend_edge_count(False, reset)}


def port_p1_edges(columns, int op=0, args=(), values=(), int width=64):
    """Execute a whole-edge generator with the interpreter lock released."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef vector[double] v=values
    with nogil:
        out=p1_edges(data,op,a,v)
    return _p1_output(out,width,0 if op == 2 or (op == 1 and not (len(args)>9 and args[9])) else 1)


def port_p1_pairs(columns, rows=None, int side=0, int width=64):
    """Split symmetric pair sides and preserve their original row provenance."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] a
    if rows is not None:
        _p1_load(a,rows)
        side += 2
    with nogil:
        out=p1_pairs(data,a,side)
    return _p1_output(out,width,1)


def port_p1_gather(columns, rows, int width=64):
    """Gather ring rows without Python vertex work."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] a
    _p1_load(a,rows)
    with nogil:
        out=p1_gather(data,a)
    return _p1_output(out,width,0)


def port_p1_metadata(sizes):
    """Build offsets, variant ids and vertex counts in C++."""
    cdef vector[int64_t] a
    _p1_load(a,sizes)
    cdef vector[vector[int64_t]] out
    with nogil:
        out=p1_metadata(a)
    return _p1_column(out[0],64), _p1_column(out[1],33), _p1_column(out[2],33)


def port_p1_hulls(Region region):
    """Read outer boundaries directly from the native polygon set."""
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_hulls(deref(region._impl))
    return Region.wrap(move(out),region.layer_key)


def port_p1_region(uint32_t key, columns, bint merge=True, bint spans=False, bint clockwise=False):
    """Build a native region without NumPy geometry validation or computation."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), checked
    cdef vector[int64_t] args
    cdef vector[double] values
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        checked=p1_rings(data,0,args,values)
        if spans:
            out=polygon_set_from_spans(key,checked[0].data(),checked[1].data(),
                                       checked[2].data(),checked[2].size(),
                                       checked[0].size(),clockwise,NULL)
        else:
            out=polygon_set_from_rings(key,checked[0].data(),checked[1].data(),
                                       checked[2].data(),checked[2].size(),merge)
    return Region.wrap(move(out),key)


def port_p1_vertices(columns):
    """Interleave one native ring as an output container."""
    cdef vector[vector[int64_t]] data=_p1_input(columns)
    cdef vector[int64_t] out
    cdef size_t i, n=data[0].size()
    out.resize(n*2)
    for i in range(n):
        out[2*i]=data[0][i]
        out[2*i+1]=data[1][i]
    return _p1_column(out,32 if np.asarray(columns[0]).dtype.itemsize == 4 else 64).reshape(n,2)



def port_p1_curved(Region region, int op, args):
    """Smooth or round native contours and perform the signed union in C++."""
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_curved(deref(region._impl),region.layer_key,op,a)
    return Region.wrap(move(out),region.layer_key)


def port_p1_curve_columns(uint32_t key, columns, int op, args):
    """Preserve isolated contour starts before the native curve operation."""
    cdef vector[vector[int64_t]] data=_p1_input(columns)
    cdef vector[int64_t] a
    _p1_load(a,args)
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out=p1_curved_columns(key,data,op,a)
    return Region.wrap(move(out),key)



def port_p1_store_pairs(columns, int width=64):
    """Own the eight endpoint columns and optional symmetric flags in native buffers."""
    cdef vector[vector[int64_t]] data=_p1_input(columns)
    cdef size_t k, n=data[0].size()
    for k in range(9):
        if data[k].size() != n:
            raise ValueError("edge-pair columns must have equal lengths")
    return tuple(_p1_column(data[k],width if k < 8 else 8) for k in range(9))



def port_p1_select(columns, rows, int width=64, int kind=2):
    """Gather table rows in native code, retaining their order and duplicates."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] a
    _p1_load(a,rows)
    with nogil:
        out=p1_select(data,a)
    return _p1_output(out,width,kind)



def port_p1_parity(dict hierarchy, cells):
    """Propagate mirror classes through native placements, without expanding arrays."""
    cdef list keep=[]
    cdef CHierarchyView h=_hierarchy_view(hierarchy,keep)
    cdef vector[int64_t] c, out
    _p1_load(c,cells)
    with nogil:
        out=p1_parity(h,c)
    return _p1_column(out,64)


def port_p1_store_columns(columns, int width=64):
    """Own supplied metadata columns in native buffers without array computation."""
    cdef vector[vector[int64_t]] data=_p1_input(columns)
    cdef size_t k
    for k in range(data.size()):
        if data[k].size() != data[0].size():
            raise ValueError("metadata columns must have equal lengths")
    return _p1_output(data,width,2)


def port_p1_regular(angles, magnifications):
    """Classify whole variant columns in native code."""
    cdef vector[double] a=_p1_doubles(angles), m=_p1_doubles(magnifications)
    cdef cppbool out
    with nogil:
        out=p1_regular(a,m)
    return bool(out)


cdef object _p1_ring_span(CRingSpan& span, rings, held):
    """Point a native ring span at one (x, y, sizes) stream, in place.

    The arrays are converted at most once (to contiguous int32 or int64 and
    int64 sizes) and appended to ``held``, which the caller keeps alive for
    the native call. Raises for unequal or negative columns.
    """
    x, y, sizes = rings
    xs, ys = _integers("x", x, 1), _integers("y", y, 1)
    if xs.shape[0] != ys.shape[0] or (xs.size and xs.dtype != ys.dtype):
        raise ValueError("isolated frames: x and y must share one length and width")
    wide = not (xs.size and xs.dtype == np.int32)
    xs = np.ascontiguousarray(xs, dtype=np.int64 if wide else np.int32)
    ys = np.ascontiguousarray(ys, dtype=xs.dtype)
    sz = np.ascontiguousarray(_integers("sizes", sizes, 1), dtype=np.int64)
    if sz.size and (int(sz.min()) < 0 or int(sz.sum()) != xs.shape[0]):
        raise ValueError("isolated frames: ring sizes do not cover the vertices")
    held.extend((xs, ys, sz))
    cdef const int64_t[::1] s64 = sz
    cdef const int32_t[::1] x32
    cdef const int64_t[::1] x64
    span.wide = wide
    span.rings = sz.shape[0]
    span.vertices = xs.shape[0]
    span.sizes = &s64[0] if sz.shape[0] else NULL
    if xs.shape[0] == 0:
        span.x = span.y = NULL
    elif wide:
        x64 = xs
        span.x = &x64[0]
        x64 = ys
        span.y = &x64[0]
    else:
        x32 = xs
        span.x = &x32[0]
        x32 = ys
        span.y = &x32[0]


def port_p1_unmagnified(magnifications):
    """Whether no variant of the plan magnifies, decided in native code."""
    cdef vector[double] m=_p1_doubles(magnifications)
    cdef cppbool out
    with nogil:
        out=p1_unmagnified(m)
    return bool(out)


def port_p1_quarter_turns(angles):
    """Whether every variant of the plan turns by a multiple of 90 degrees, decided in native code."""
    cdef vector[double] a=_p1_doubles(angles)
    cdef cppbool out
    with nogil:
        out=p1_quarter_turns(a)
    return bool(out)


def port_p1_any_mirrored(mirrors):
    """Whether any variant of the plan mirrors, decided in native code (``any_mirrored``)."""
    cdef vector[int64_t] m
    _p1_load(m, np.ascontiguousarray(mirrors, dtype=np.int64))
    cdef cppbool out
    with nogil:
        out = p1_any_mirrored(m)
    return bool(out)


def port_p1_simple_rings(rings):
    """Whether every ring of ``(x, y, sizes)`` has three vertices or more and repeats none (``simple_rings``)."""
    cdef vector[vector[int64_t]] data = _p1_input(rings)
    cdef cppbool out
    with nogil:
        out = p1_simple_rings(data)
    return bool(out)


def port_p1_isolated_frames(images, stored, row_variant, variant_cell, cell_identity, int threads=0):
    """Whether a deep layer's polygons may be measured in their cells' frames.

    Parameters
    ----------
    images : tuple
        ``(x, y, sizes)`` of the layer's projected rings, top frame.
    stored : tuple
        ``(x, y, sizes)`` of its stored rings, cell frames.
    row_variant : array
        Variant id per stored row.
    variant_cell, cell_identity : array
        The plan's cell per variant and identity variant per cell.
    threads : int
        OpenMP team size; 0 for the runtime's default.

    Returns
    -------
    bool
        True when every row sits in its cell's identity frame, no two images
        share a point and no two rows of one cell share a point
        (``src/kernel/port/p1/generators.hpp``, ``isolated_frames``).
    """
    return _p1_isolated(images, stored, row_variant, variant_cell, cell_identity, threads)


def port_p1_isolated_cell_rows(stored, row_variant, variant_cell, cell_identity, int threads=0):
    """The stored-row half of :func:`port_p1_isolated_frames`, with no projection.

    Parameters
    ----------
    stored, row_variant, variant_cell, cell_identity, threads
        As :func:`port_p1_isolated_frames`.

    Returns
    -------
    bool
        True when every row sits in its cell's identity frame and no two rows
        of one cell share a point (``isolated_cell_rows``). False refuses the
        certificate without the projection; True leaves the images to check.
    """
    return _p1_isolated(None, stored, row_variant, variant_cell, cell_identity, threads)


def _p1_isolated(images, stored, row_variant, variant_cell, cell_identity, int threads):
    """Prepare the certificate's columns once; ``images`` None asks the stored-row half only."""
    cdef CRingSpan a, b
    held = []
    if images is not None:
        _p1_ring_span(a, images, held)
    _p1_ring_span(b, stored, held)
    rv = np.ascontiguousarray(row_variant, dtype=np.int64)
    vc = np.ascontiguousarray(variant_cell, dtype=np.int64)
    ci = np.ascontiguousarray(cell_identity, dtype=np.int64)
    if rv.shape[0] != b.rings:
        raise ValueError("isolated frames: one variant per stored row")
    cdef const int64_t[::1] rvv = rv
    cdef const int64_t[::1] vcv = vc
    cdef const int64_t[::1] civ = ci
    cdef int64_t dummy = 0
    cdef const int64_t* rp = &rvv[0] if rv.shape[0] else &dummy
    cdef const int64_t* vp = &vcv[0] if vc.shape[0] else &dummy
    cdef const int64_t* cp = &civ[0] if ci.shape[0] else &dummy
    cdef int64_t nv = vc.shape[0], nc = ci.shape[0]
    cdef cppbool rows_only = images is None
    cdef cppbool out
    with nogil:
        if rows_only:
            out = p1_isolated_cell_rows(b, rp, vp, nv, cp, nc, threads)
        else:
            out = p1_isolated_frames(a, b, rp, vp, nv, cp, nc, threads)
    return bool(out)


def port_p1_corner_frames(uint32_t key, columns, frames, identities, angles, int width=64):
    """Build, tidy and attribute all deep corner markers in one compiled call."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] f, ids
    cdef vector[double] a=angles
    _p1_load(f,frames)
    _p1_load(ids,identities)
    with nogil:
        out=p1_corner_frames(key,data,f,ids,a)
    return (_p1_column(out[0],width),_p1_column(out[1],width),
            _p1_column(out[2],64),_p1_column(out[3],33))


def port_p1_corner_frame_tidies():
    """Return the ring tidies port_p1_corner_frames has made (scaling tests): one per call, any frame count."""
    return p1_corner_frame_tidy_call_count()


def port_p1_generator_frames(uint32_t key, columns, frames, identities, int op, args=(), int width=64):
    """Evaluate independent cell frames and retain their native attribution."""
    cdef vector[vector[int64_t]] data=_p1_input(columns), out
    cdef vector[int64_t] f, ids, a
    _p1_load(f,frames)
    _p1_load(ids,identities)
    _p1_load(a,args)
    with nogil:
        out=p1_generator_frames(key,data,f,ids,op,a)
    return (_p1_column(out[0],width),_p1_column(out[1],width),
            _p1_column(out[2],64),_p1_column(out[3],33))


def port_p1_generator_commutes(dict plan, int op, args=(), values=()):
    """Certify a local generator against the symbolic placement columns."""
    cdef vector[vector[int64_t]] data=_p1_input((
        plan["ct_mirror"], (), plan["s_dx"], plan["s_dy"],
        plan["a_x"], plan["a_y"], plan["a_csx"], plan["a_csy"],
        plan["a_rsx"], plan["a_rsy"]))
    cdef vector[double] angles=_p1_doubles(plan["ct_angle"])
    cdef vector[double] mags=_p1_doubles(plan["ct_mag"]), v=values
    cdef vector[int64_t] a
    cdef cppbool out
    _p1_load(a,args)
    with nogil:
        out=p1_generator_commutes(data,angles,mags,op,a,v)
    return bool(out)
