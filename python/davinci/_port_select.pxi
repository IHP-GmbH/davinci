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
# Bindings of the selection commands' column work (src/kernel/port/commands/selection.cpp).


def selection_decide_meets(P7Rows native not None, rows, bits, bint negate, double share):
    """Stored rows, rows to project and the refusal flag of a meeting relation's answer, in one native call.

    ``bits`` is the relation's byte per audit row; it is gathered at ``rows`` and decided with twin groups closed.
    """
    cdef list pending = []
    cdef _HierColumn r = _p7_word(rows, pending)
    cdef _HierColumn b = _p7_admit(bits, _h_byte)
    cdef P7Split out
    if pending:
        _p7_finish(pending)
    with nogil:
        out = sel_decide_meets(native._rows[0], r.native.words(), r.count,
                               <const uint8_t*>b.native.data, b.count, negate, share)
    return _p7_view(out.stored), _p7_view(out.flat), out.refused


def selection_ring_boundary_edges(x, y, sizes, bint narrow):
    """Edge ids and endpoint columns of a ring stream's boundary (one edge per vertex), int32 when narrow."""
    cdef list keep = []
    cdef P8Column xx = _p8_column(x, keep), yy = _p8_column(y, keep), ss = _p8_column(sizes, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = sel_ring_boundary(xx, yy, ss, narrow)
    return _p8_views(answer)


def selection_uniform_counts(first, second, int64_t size):
    """The constant column of `size` vertex counts when `first` then `second` hold one count, else None."""
    cdef list keep = []
    cdef P8Column aa = _p8_column(first, keep)
    cdef P8Column bb = _p8_column(np.empty(0, dtype=np.int64) if second is None else second, keep)
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = sel_uniform_counts(aa, bb, size)
    return _p8_views(answer)[0] if answer.size() else None
