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
"""Adapters for the property schema and explicit Python column imports and exports."""

from cpython.pyport cimport PY_SSIZE_T_MAX
from libc.math cimport NAN


cdef object _property_names(NumericProps store):
    cdef vector[string] names
    if store._foreign is not None:
        return sorted(store._foreign)
    names = store._store.keys()
    return [name.decode("utf8", "surrogatepass") for name in names]


cdef NumericProps _import_properties(props, size, numeric_only):
    if isinstance(props, NumericProps):
        if numeric_only and (<NumericProps>props)._store.has_text():
            raise NotImplementedError("native row admission requires numbers")
        return props
    if props is None:
        return NumericProps(size)
    # A foreign carrier can implement each accessor independently. Complete
    # the kind preflight before reading its size or requesting any columns.
    if numeric_only and any(props.kind(name) != "number" for name in props.names()):
        raise NotImplementedError("native row properties require numbers")
    cdef NumericProps out = NumericProps(props.size)
    for name in props.names():
        out.put(name, props.column(name))
    return out


cdef object _property_array(NumericProps store, name):
    cdef Py_ssize_t slot = store._slot(name)
    cdef double[::1] dst
    cdef bint textual
    if slot < 0:
        return None
    if store._foreign is not None or type(name) is not str:
        slot = store._required_slot(name)
        textual = store._text_key(name)
    else:
        textual = store._store.textual(slot)
    if textual:
        out = np.empty(store.size, dtype=object)
        export_property_text(store._store, slot, out, type(out) is np.ndarray)
    else:
        out = np.empty(store.size, dtype=np.float64)
        dst = out
        store._store.export_numbers(slot, &dst[0] if dst.shape[0] else NULL, dst.shape[0])
    return out


cdef object _property_export(NumericProps store, int mode):
    if _plain_property_store(store) and np.empty is _property_empty:
        return export_properties(store._store, mode, np.empty, np.float64, object)
    if mode == PROPERTY_KINDS:
        return {name: store.kind(name) for name in store.names()}
    if mode == PROPERTY_COLUMNS:
        return {name: store.column(name) for name in store.names()}
    from davinci.props import _as_list
    return {name: _as_list(store.column(name)) for name in store.names()}


cdef void _put_property(NumericProps store, name, values, present) except *:
    from davinci.props import _as_column
    cdef Py_ssize_t count = store.size
    cdef double scalar = 0.0
    cdef bint broadcast = not isinstance(values, np.ndarray)
    cdef bint textual
    cdef bint copied = False
    cdef P8Column source
    cdef list keep
    cdef const double[::1] view
    cdef const uint8_t[::1] mask
    cdef const uint8_t* live = NULL
    cdef vector[double] numbers
    cdef vector[string] words
    cdef vector[uint8_t] valid

    if (type(values) is np.ndarray and values.ndim == 1 and values.dtype.isnative
            and values.dtype.kind in "iuf" and values.dtype.name in _P8_TYPES):
        if values.size != count:
            raise ValueError("a property column has one value per row")
        # Snapshot the input before an external mask conversion can mutate it.
        keep = []
        source = _p8_column(values, keep)
        numbers.resize(count)
        import_numbers(source, numbers)
        copied, textual = True, False
    elif broadcast and isinstance(values, str):
        column, textual = values, True
    elif broadcast and isinstance(values, (bool, int, float, np.number)):
        scalar = float(values)
        column, textual = None, False
    else:
        column, kind = _as_column(values, count)
        textual = kind == "string"
        broadcast = False

    if present is not None:
        mask = np.ascontiguousarray(present, dtype=np.uint8)
        if mask.shape[0] != count:
            raise ValueError("property presence length mismatch")
        if count:
            live = &mask[0]
    # Key admission follows column/mask validation and precedes element encoding.
    if type(name) is not str or store._foreign is not None:
        store._slot(name)
    if textual:
        if not broadcast and len(column) != count:
            raise ValueError("property column length differs")
        encode_property(column, broadcast, type(column) is np.ndarray and column.dtype == object,
                        live, count, words, valid)
    elif copied:
        if live != NULL:
            masked_numbers(numbers.data(), live, numbers)
    elif broadcast:
        broadcast_number(scalar, live, count, numbers)
    else:
        view = np.ascontiguousarray(column, dtype=np.float64)
        if view.shape[0] != count:
            raise ValueError("property column length differs")
        prepare_numbers(&view[0] if count else NULL, live, count, numbers)
    if store.size != count:
        raise ValueError("property column length differs")
    store._replace_column(name, numbers, words, valid, textual)


cdef bint _plain_property_store(NumericProps store):
    return store._foreign is None and (type(store) is NumericProps or type(store) is P2Props)


cdef NumericProps _concatenate_properties(NumericProps left, NumericProps right):
    if left.size > PY_SSIZE_T_MAX - right.size:
        raise ValueError("negative property row count")
    cdef NumericProps out = NumericProps(left.size + right.size)
    cdef string conflict
    cdef Py_ssize_t a, b
    cdef size_t dest
    cdef bint textual
    if _plain_property_store(left) and _plain_property_store(right):
        if not left._store.concatenate(right._store, out._store, conflict):
            name = conflict.decode("utf8", "surrogatepass")
            raise TypeError(f"property {name!r} has different kinds on the two sides")
        return out

    for name in sorted(set(left.names()) | set(right.names())):
        if left.kind(name) and right.kind(name) and left.kind(name) != right.kind(name):
            raise TypeError(f"property {name!r} has different kinds on the two sides")
        dest = out._allocate_slot(name, False)
        textual = left._text_key(name) or right._text_key(name)
        a = left._required_slot(name) if left._slot(name) >= 0 else -1
        b = right._required_slot(name) if right._slot(name) >= 0 else -1
        left._store.concat_column(a, right._store, b, out._store, dest, textual)
    return out


cdef bint _property_key_calls_python(object key) except *:
    cdef object kind = type(key)
    if kind is tuple:
        return any(_property_key_calls_python(part) for part in key)
    return not (kind is str or kind is int or kind is bytes or kind is float or kind is bool or key is None)


cdef NumericProps _reduce_properties(NumericProps store, const int64_t* groups, size_t count,
                                     Py_ssize_t n_group, bint borrowed=False):
    if count != <size_t>store.size or n_group < 0:
        raise ValueError("invalid property groups")
    cdef NumericProps out = NumericProps(n_group)
    cdef Py_ssize_t src
    cdef size_t dest
    cdef vector[int64_t] snapshot
    cdef bint plain = _plain_property_store(store)
    # The ordinary reduction holds the GIL and calls no Python after checking
    # the indices. A key or subclass callback needs a private checked snapshot.
    if borrowed and not plain and count:
        snapshot.assign(groups, groups + count)
        groups = snapshot.data()
    store._store.validate_groups(groups, count, n_group)
    if plain:
        store._store.group_max(groups, count, n_group, out._store)
        return out
    cdef dict foreign = store._foreign
    cdef bint callbacks = foreign is not None and any(_property_key_calls_python(key) for key in foreign)
    for name in store.names():
        dest = out._allocate_slot(name, False)
        src = store._slot(name)
        if src < 0:
            if count:
                raise KeyError(name)
            out._store.numbers[dest].assign(n_group, NAN)
            continue
        if store.size != <Py_ssize_t>count:
            raise ValueError("invalid property groups")
        if store._store.textual(src):
            src = store._required_slot(name)
        elif callbacks:
            reduce_keyed_numbers(store._store, foreign, name, groups, count, out._store, dest)
            continue
        store._store.reduce_column(src, groups, out._store, dest)
    return out
