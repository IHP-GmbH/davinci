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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Bindings for the native coordinate and symmetry owner."""


cdef PairRows _p4_adopt_pairs(CP4PairColumns& columns, vector[uint8_t]& flags, bint wide):
    """Transfer the packed distance result and mask into an immutable row owner."""
    cdef PairRows out = PairRows.__new__(PairRows)
    out.size = columns.rows()
    out.dtype = np.dtype(np.int64 if wide else np.int32)
    out._coords.adopt(columns, flags)
    return out


def _p4_export_pair_array(PairRows pairs not None):
    """Expose a packed public command result as independently pinned writable columns."""
    cdef const void* data = pairs._coords.packed_data()
    cdef size_t rows = pairs.size
    cdef bint wide = pairs.dtype == np.int64
    if rows and data == NULL:
        # An imported row owner keeps its ordinary copy-on-export contract.
        return tuple(getattr(pairs, name) for name in _PAIR_NAMES) + (pairs.symmetric,)
    if rows:
        block = _p5_buffer_view(pairs, data, 8 * rows, 8 if wide else 4, b"q" if wide else b"i").reshape(8, rows)
        flags = (_p5_buffer_view(pairs, pairs._coords.symmetry_data(), rows, 1, b"?")
                 if pairs._coords.has_symmetric() else None)
    else:
        block = np.empty((8, 0), dtype=pairs.dtype)
        flags = np.empty(0, dtype=np.bool_) if pairs._coords.has_symmetric() else None
    return tuple(block) + (flags,)
