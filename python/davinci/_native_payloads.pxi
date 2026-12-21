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
"""Native row payloads; columns are exported only for existing readers."""

from libc.math cimport isnan


cdef class NumericProps:
    """Owned native property columns with detached public exports."""
    # Arbitrary Python keys retain their hash, equality and ordering protocols.

    def __init__(self, Py_ssize_t size):
        if self._publishing:
            raise RuntimeError("property store changed during publication")
        self._store.reset(size)
        self.size = size
        self._foreign = None

    @staticmethod
    def from_props(props, size=0, numeric_only=True):
        """Import numeric columns once; refuse strings before importing anything."""
        return _import_properties(props, size, numeric_only)

    def __bool__(self):
        return not self._store.empty()

    def names(self):
        return _property_names(self)

    @property
    def _cols(self):
        return _property_export(self, PROPERTY_COLUMNS)

    @property
    def _kinds(self):
        return _property_export(self, PROPERTY_KINDS)

    cdef object _items(self):
        cdef vector[pair[string, size_t]] entries
        if self._foreign is not None:
            return self._foreign.items()
        entries = self._store.items()
        return [(entry.first.decode("utf8", "surrogatepass"), entry.second) for entry in entries]

    cdef Py_ssize_t _slot(self, name) except? -1:
        if self._foreign is not None:
            return self._foreign.get(name, -1)
        if type(name) is str:
            return self._store.find(name.encode("utf8", "surrogatepass"))
        return dict(self._items()).get(name, -1)

    cdef size_t _required_slot(self, name) except *:
        cdef Py_ssize_t slot = self._slot(name)
        if slot < 0:
            raise KeyError(name)
        return <size_t>slot

    cdef bint _text_key(self, name) except *:
        cdef Py_ssize_t slot = self._slot(name)
        return slot >= 0 and self._store.textual(slot)

    def kind(self, name):
        cdef Py_ssize_t slot = self._slot(name)
        if slot < 0:
            return None
        if self._foreign is not None or type(name) is not str:
            return "string" if self._text_key(name) else "number"
        return "string" if self._store.textual(slot) else "number"

    def column(self, name):
        return _property_array(self, name)

    def missing(self, name):
        return _p8_view(p8_missing(self.size))

    def as_dict(self):
        return _property_export(self, PROPERTY_LISTS)

    def put(self, name, values, present=None):
        _put_property(self, name, values, present)

    cdef size_t _claim(self, name) except *:
        if self._foreign is None and type(name) is str:
            return self._store.ensure(name.encode("utf8", "surrogatepass"))
        cdef dict names = dict(self._items()) if self._foreign is None else self._foreign
        cdef size_t end = self._store.numbers.size()
        # Reserve before setdefault can publish an index into the native owner.
        self._store.reserve_slot()
        cdef size_t slot = names.setdefault(name, end)
        if slot == end:
            self._store.append_slot()
        if self._foreign is None:
            self._store.release_names()
            self._foreign = names
        return slot

    cdef void _replace_column(self, name, vector[double]& numbers, vector[string]& texts,
                              vector[uint8_t]& valid, bint textual) except *:
        if self._publishing:
            raise RuntimeError("property store changed during publication")
        self._publishing = True
        try:
            self._store.replace(self._claim(name), numbers, texts, valid, textual)
        finally:
            self._publishing = False

    cdef size_t _allocate_slot(self, name, bint textual) except *:
        cdef vector[double] numbers
        cdef vector[string] texts
        cdef vector[uint8_t] valid
        cdef size_t slot = self._claim(name)
        self._store.replace(slot, numbers, texts, valid, textual)
        return slot

    def drop(self, name):
        if self._publishing:
            raise RuntimeError("property store changed during publication")
        self._publishing = True
        try:
            if self._foreign is None and type(name) is str:
                self._store.drop(name.encode("utf8", "surrogatepass"))
            else:
                names = dict(self._items()) if self._foreign is None else self._foreign
                if name in names:
                    slot = names.pop(name)
                    self._store.erase_slot(slot)
                    self._store.release_names()
                    self._foreign = names if names else None
        finally:
            self._publishing = False

    cdef void _take(self, NumericProps source):
        self._store = move(source._store)
        self._foreign = source._foreign

    def copy(self):
        cdef NumericProps out = NumericProps(self.size)
        self._store.copy_to(out._store)
        if self._foreign is not None:
            out._foreign = self._foreign.copy()
        return out

    cdef NumericProps _gather(self, P8Column rows, bint exact):
        cdef NumericProps out = NumericProps(rows.size)
        self._store.gather(rows, exact, out._store)
        if self._foreign is not None:
            out._foreign = self._foreign.copy()
        return out

    def select(self, rows):
        cdef _P2RowInput admitted
        cdef P2RowSpan native
        if isinstance(rows, _PinnedColumn):
            admitted = _p2_row_input(rows)
            native = admitted.span()
            return self._gather(_p8_indices(native.data(), native.size()), False)
        cdef const int64_t[::1] idx = np.ascontiguousarray(rows, dtype=np.int64)
        return self._gather(_p8_indices(&idx[0] if idx.shape[0] else NULL, idx.shape[0]), False)

    def concat(self, other):
        return _concatenate_properties(self, NumericProps.from_props(other, numeric_only=False))

    def join_max(self, group, Py_ssize_t n_group):
        cdef bint borrowed = (type(group) is np.ndarray and group.dtype == np.int64 and group.ndim == 1
                              and group.flags.c_contiguous and group.flags.aligned)
        cdef const int64_t[::1] gid = group if borrowed else np.array(
            group, dtype=np.int64, order="C", copy=True, ndmin=1)
        return _reduce_properties(self, &gid[0] if gid.shape[0] else NULL, gid.shape[0], n_group, borrowed)

    cdef NumericProps _join_groups(self, const int64_t* groups, size_t count, Py_ssize_t n_group):
        return _reduce_properties(self, groups, count, n_group)


include "_port_p4_pair_rows.pxi"


_PAIR_NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


cdef class PairRows:
    """C++ owned edge-pair rows; legacy accessors export columns on demand."""

    @staticmethod
    def from_array(array):
        from davinci._runcontext import coord_width
        from davinci.arrays import EdgePairArray
        from davinci.cpproute import _host

        cdef PairRows out, source
        cdef const uint8_t[::1] sym
        cdef size_t c
        if isinstance(array, PairRows):
            return array
        out = PairRows()
        out.size = array.size
        out.dtype = coord_width(array.dtype, "native edge pairs")
        if type(array) is EdgePairArray and type(array._native_pairs) is PairRows:
            source = <PairRows>array._native_pairs
            if source.size == out.size and source.dtype == out.dtype:
                out._coords.copy_from(source._coords)
                return out
        if type(array) is EdgePairArray and array._native_pairs is None and _layer_import_pairs(out, array):
            return out
        for c in range(8):
            host = _host(getattr(array, _PAIR_NAMES[c]))
            host = _coordinate_words(host)
            values = np.ascontiguousarray(host, dtype=np.int32 if host.dtype == np.int32 else np.int64)
            if not values.flags.aligned:
                values = values.copy()
            out._coords.import_column(c, _p4_coord(values), out.size, out.dtype == np.int32)
        if array.symmetric is not None:
            sym = np.ascontiguousarray(_host(array.symmetric), dtype=np.uint8)
            out._coords.import_symmetry(&sym[0] if sym.shape[0] else NULL, sym.shape[0], out.size)
        return out

    def __len__(self):
        return self.size

    def __getattr__(self, name):
        global _p4_coordinate_exports
        cdef size_t c
        cdef int32_t[::1] narrow
        cdef int64_t[::1] wide
        cdef uint8_t[::1] flags
        if name == "symmetric":
            if not self._coords.has_symmetric():
                return None
            result = np.empty(self.size, dtype=np.uint8)
            flags = result
            if self.size:
                self._coords.export_symmetry(&flags[0])
            return result.view(np.bool_)
        if name not in _PAIR_NAMES:
            raise AttributeError(name)
        c = _PAIR_NAMES.index(name)
        _p4_coordinate_exports += 1
        result = np.empty(self.size, dtype=self.dtype)
        if self.size and self.dtype == np.int32:
            narrow = result
            self._coords.export_column(c, &narrow[0])
        elif self.size:
            wide = result
            self._coords.export_column(c, &wide[0])
        return result

    def join(self, other):
        cdef PairRows right = PairRows.from_array(other)
        cdef PairRows out = PairRows()
        out.size = self.size + right.size
        out.dtype = np.result_type(self.dtype, right.dtype)
        with nogil:
            out._coords.join(self._coords, right._coords)
        return out
