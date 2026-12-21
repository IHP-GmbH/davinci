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

cdef class _P4RingInputs:
    """Hold admitted ring columns privately across scope and projection calls."""


cdef _P4RingInputs _p4_ring_inputs(object columns):
    if type(columns) is _P4RingInputs:
        if (<_P4RingInputs>columns).x is None:
            raise ValueError("net projection: geometry was not requested")
        return <_P4RingInputs>columns
    x, y, sizes, owners = columns
    cdef _P4RingInputs out = _P4RingInputs.__new__(_P4RingInputs)
    out.x = _p4_input(np.asarray(x), True)
    out.y = _p4_input(np.asarray(y), True)
    out.sizes = _p4_net_input(sizes)
    out.owners = _p4_net_input(owners)
    return out


cdef bint _p4_plain_ring_input(object column):
    """Only admit columns whose conversion cannot run Python or refuse the buffer."""
    return (type(column) is np.ndarray and column.ndim == 1 and column.dtype.kind in "iu"
            and (column.dtype != np.int64 or column.flags.writeable or not column.flags.c_contiguous))


def port_p4_net_columns(layer, *, bint owned=False, bint owners_only=False):
    """Read stored ring columns and gather reference owners in row order."""
    base = layer._refbase()
    array = layer._polygon_array if base is None else base.polygon_array
    if array is None or array.cell_trans_id is None:
        return None
    owners = array.cell_trans_id
    owners = np.asarray(owners.cpu() if hasattr(owners, "cpu") else owners)
    cdef bint plain_owner = owned and _p4_plain_ring_input(owners)
    cdef _P4Words rows
    if base is not None:
        selected = layer._index_ref
        rows = _p4_input(selected.cpu() if hasattr(selected, "cpu") else selected)
        if plain_owner:
            owners = _p4_gather_net(owners, rows.words, True)
        else:
            owners = _p4_take_buffer(owners, rows.words)
    x, y, sizes, _offsets = layer._host_row_vertices()
    if len(sizes) != len(owners):
        raise ValueError("net projection: owners must align with stored rows")
    if not owned or not plain_owner:
        return x, y, sizes, owners
    cdef _P4RingInputs out
    if owners_only:
        out = _P4RingInputs.__new__(_P4RingInputs)
        out.owners = _p4_net_input(owners)
        return out
    if _p4_plain_ring_input(x) and _p4_plain_ring_input(y) and _p4_plain_ring_input(sizes):
        return _p4_ring_inputs((x, y, sizes, owners))
    # Foreign values are converted by the consuming command in its argument order.
    return x, y, sizes, owners
