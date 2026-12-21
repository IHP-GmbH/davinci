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
# Bindings of the shape generator's attribution columns (src/kernel/port/commands/generate.cpp).


cdef object _gen_array(object value):
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value)


cdef bint _gen_exact(object arr, object dtype):
    # A column already of the target dtype, one-dimensional and contiguous is handed back as is.
    return arr.ndim == 1 and arr.dtype == dtype and arr.flags.c_contiguous


def generate_top_variant(ident, int64_t top):
    """The identity variant ``ident[top]`` of the settled top cell."""
    cdef list keep = []
    cdef P8Column col = _p8_column(ident, keep)
    cdef int64_t answer
    with nogil:
        answer = gen_top_variant(col, top)
    return answer


def generate_attributed(sizes, variants, ident, int64_t top):
    """Row sizes and variants as int64 columns (the input itself when already int64), or None on a mismatch."""
    cdef list keep = []
    sizes = _gen_array(sizes)
    cdef bint generated = variants is None
    cdef bint cast_s = not _gen_exact(sizes, np.dtype(np.int64)), cast_v = True
    if not generated:
        variants = _gen_array(variants)
        cast_v = not _gen_exact(variants, np.dtype(np.int64))
    cdef P8Column ss = _p8_column(sizes, keep), vv, ii
    if generated:
        ii = _p8_column(ident, keep)
    else:
        vv = _p8_column(variants, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = gen_attributed(ss, vv, ii, top, generated, cast_s, cast_v)
    if answer.size() == 0:
        return None
    return (_p8_view(answer[0]) if cast_s else sizes,
            _p8_view(answer[1]) if (generated or cast_v) else variants)


def generate_owner_columns(sizes, variants):
    """The uint32 variant and count columns of an owner's polygon array (inputs already uint32 are returned).

    A value outside uint32 raises OverflowError naming its column (``variants`` checked first).
    """
    cdef list keep = []
    sizes = _gen_array(sizes)
    variants = _gen_array(variants)
    cdef bint cast_s = not _gen_exact(sizes, np.dtype(np.uint32)), cast_v = not _gen_exact(variants, np.dtype(np.uint32))
    cdef P8Column ss = _p8_column(sizes, keep), vv = _p8_column(variants, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = gen_owner(ss, vv, cast_s, cast_v)
    return (_p8_view(answer[0]) if cast_v else variants,
            _p8_view(answer[1]) if cast_s else sizes)


def generate_drawn_edges(x, y, sizes, index_ref=None):
    """Owner and endpoint columns of the edges of polygon rows as drawn (one per stored vertex)."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep), rr
    cdef bint has_ref = index_ref is not None
    if has_ref:
        rr = _p8_column(index_ref, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = gen_drawn(xx, yy, ss, rr, has_ref)
    return _p8_views(answer)
