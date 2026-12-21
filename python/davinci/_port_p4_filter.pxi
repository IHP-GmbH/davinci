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


def port_p4_filter_properties(props):
    """Snapshot distance properties where the command admits its arguments."""
    if props is None:
        return None
    if type(props) is not P2Props or not _p8_string_keys(props):
        return props._cols
    cdef P2Props store = props
    if not store._store.columns_exportable():
        return props._cols
    return store.copy()


cdef object _p4_filtered_properties(object properties, const vector[int64_t]& rows, bint owned):
    cdef P2Props store
    if owned and type(properties) is P2Props:
        store = properties
        if store._store.empty():
            return P2Props(rows.size())
        if not rows.empty() and rows.back() >= store.size:
            textual = (store._store.first_named_column_is_text() if store._foreign is None
                       else store._text_key(min(store._foreign)))
            if textual:
                raise IndexError("property selection row is out of range")
            raise IndexError("selection row is out of range")
        return _p2_property_wrap(_p8_gather_properties(store, _p8_indices(rows.data(), rows.size()), True))
    if properties is None:
        return {}
    return {key: _p4_take_property(column, rows) for key, column in properties.items()}


def port_p4_distance_filter(array, int64_t lo, int64_t hi, bint negate, nets=None, properties=None,
                            *, bint owned=False):
    """Select stable pair rows, symmetry, net IDs and properties by the same native row indices."""
    from davinci.arrays import EdgePairArray

    if type(array) is EdgePairArray and array._native_pairs is not None:
        array = array._native_pairs
    cdef CP4PairView pairs
    cdef const int64_t[:, ::1] legacy
    cdef const uint8_t[::1] flags
    cdef const uint8_t* flag_ptr = NULL
    cdef Py_ssize_t flag_count = 0
    cdef bint native = type(array) is PairRows, has_flags, wide
    if native:
        pairs = (<PairRows>array)._coords.view()
        has_flags = (<PairRows>array)._coords.has_symmetric()
        flag_ptr = (<PairRows>array)._coords.symmetry_data()
        flag_count = (<PairRows>array).size
    else:
        # A foreign symmetry getter can mutate its coordinates. Capture them
        # first and perform the historical buffer rank checks after that getter.
        block = np.ascontiguousarray(tuple(getattr(array, name) for name in _PAIR_NAMES), dtype=np.int64)
        has_flags = array.symmetric is not None
        sym = np.ascontiguousarray(array.symmetric, dtype=np.uint8) if has_flags else np.empty(0, np.uint8)
        legacy = block
        flags = sym
        pairs = packed_pair_view(&legacy[0, 0] if legacy.shape[1] else NULL, legacy.shape[1])
        flag_count = flags.shape[0]
        flag_ptr = &flags[0] if flag_count else NULL
    cdef vector[int64_t] rows
    with nogil:
        rows = p4_pair_distances(pairs, lo, hi, negate)
    wide = np.dtype(array.dtype) == np.dtype("int64")
    cdef CP4PairColumns result
    cdef vector[uint8_t] symmetric
    with nogil:
        p4_gather_pairs(pairs, flag_ptr, flag_count, has_flags, native, rows, wide, result, symmetric)
    selected_nets = None if nets is None else _p4_gather_net(nets, rows, owned)
    selected_props = _p4_filtered_properties(properties, rows, owned)
    if owned:
        return _p4_adopt_pairs(result, symmetric, wide), selected_nets, selected_props
    return (_owned_columns(result.release(), rows.size(), wide), _p5_take_flags(symmetric),
            selected_nets, selected_props)
