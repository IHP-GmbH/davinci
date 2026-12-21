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
"""Copy of the flat view's expanded columns into engine storage."""


def flat_own_columns(*columns, bint _native=False):
    """Copy each column into engine-owned storage of its own type, in one call."""
    cdef list keep = []
    cdef vector[P8Column] cols
    for value in columns:
        cols.push_back(_p8_column(value, keep))
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        answer = flat_owned_buffers(cols)
    return _p8_views(answer, _native)


def flat_weighted_count(cells, variants, weights):
    """Sum ``weights[cells[variants[i]]]`` over every row in one pass, with no intermediate column.

    ``weights`` is a provider called after the first gather is checked, so a refusal of the weights
    follows a refusal of the variants, as when the two gathers ran one after the other.
    """
    cdef list keep = []
    cdef P8Column cc = _p8_column(cells, keep)
    cdef P8Column vv = _p8_column(variants, keep)
    cdef P8Column ww
    cdef int64_t total
    with nogil:
        flat_check_gather(cc, vv)
    ww = _p8_column(weights(), keep)
    with nogil:
        total = flat_weighted_sum(cc, ww, vv)
    return total
