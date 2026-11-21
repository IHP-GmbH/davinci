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

from libc.math cimport isnan, isinf, NAN


cdef class NumericProps:
    """Numeric properties owned by C++ vectors, with the property-store API."""
    cdef dict _positions
    cdef vector[vector[double]] _values
    cdef vector[vector[string]] _text
    cdef vector[vector[uint8_t]] _present
    cdef set _string_names
    cdef readonly Py_ssize_t size

    def __init__(self, Py_ssize_t size):
        if size < 0:
            raise ValueError("negative property row count")
        self.size = size
        self._positions = {}
        self._string_names = set()

    @staticmethod
    def from_props(props, size=0, numeric_only=True):
        """Import numeric columns once; refuse strings before importing anything."""
        cdef NumericProps out
        if isinstance(props, NumericProps):
            if numeric_only and (<NumericProps>props)._string_names:
                raise NotImplementedError("native row admission requires numbers")
            return props
        if props is None:
            return NumericProps(size)
        if numeric_only and any(props.kind(name) != "number" for name in props.names()):
            raise NotImplementedError("native row properties require numbers")
        out = NumericProps(props.size)
        for name in props.names():
            out.put(name, props.column(name))
        return out

    def __bool__(self):
        return bool(self._positions)

    def names(self):
        return sorted(self._positions)

    @property
    def _cols(self):
        # Compatibility export for a preserved body joining a legacy store.
        return {name: self.column(name) for name in self.names()}

    @property
    def _kinds(self):
        return {name: self.kind(name) for name in self.names()}

    def kind(self, name):
        if name not in self._positions:
            return None
        return "string" if name in self._string_names else "number"

    def column(self, name):
        cdef size_t pos
        cdef Py_ssize_t i
        cdef double[::1] view
        if name not in self._positions:
            return None
        pos = self._positions[name]
        if name in self._string_names:
            out = np.empty(self.size, dtype=object)
            for i in range(self.size):
                out[i] = self._text[pos][i].decode("utf8") if self._present[pos][i] else None
            return out
        out = np.empty(self.size, dtype=np.float64)
        view = out
        if self.size:
            memcpy(&view[0], self._values[pos].data(), self.size * sizeof(double))
        return out

    def missing(self, name):
        return _p8_view(p8_missing(self.size))

    def as_dict(self):
        from davinci.props import _as_list
        return {name: _as_list(self.column(name)) for name in self.names()}

    def put(self, name, values, present=None):
        from davinci.props import _as_column
        column, kind = _as_column(values, self.size)
        cdef const double[::1] view
        cdef const uint8_t[::1] mask = facade_sequence(self.size, "uint8", 1) if present is None else np.ascontiguousarray(present, dtype=np.uint8)
        if mask.shape[0] != self.size:
            raise ValueError("property presence length mismatch")
        cdef size_t pos
        cdef Py_ssize_t i
        if name not in self._positions:
            self._positions[name] = self._values.size()
            self._values.push_back(vector[double]())
            self._text.push_back(vector[string]())
            self._present.push_back(vector[uint8_t]())
        pos = self._positions[name]
        self._string_names.discard(name)
        self._values[pos].clear()
        self._text[pos].clear()
        self._present[pos].clear()
        if kind == "string":
            self._string_names.add(name)
            self._text[pos].resize(self.size)
            self._present[pos].resize(self.size, 0)
            for i in range(self.size):
                if mask[i] and column[i] is not None:
                    self._text[pos][i] = column[i].encode("utf8")
                    self._present[pos][i] = 1
            return
        view = np.ascontiguousarray(column, dtype=np.float64)
        self._values[pos].resize(self.size)
        for i in range(self.size):
            self._values[pos][i] = view[i] if mask[i] else NAN

    def drop(self, name):
        if name in self._positions:
            pos = self._positions.pop(name)
            self._values[<size_t>pos].clear()
            self._text[<size_t>pos].clear()
            self._present[<size_t>pos].clear()
            self._string_names.discard(name)

    def copy(self):
        cdef NumericProps out = NumericProps(self.size)
        out._positions = dict(self._positions)
        out._values = self._values
        out._text = self._text
        out._present = self._present
        out._string_names = set(self._string_names)
        return out

    def select(self, rows):
        cdef const int64_t[::1] idx = np.ascontiguousarray(rows, dtype=np.int64)
        cdef NumericProps out = NumericProps(idx.shape[0])
        cdef size_t pos
        cdef Py_ssize_t i
        for i in range(idx.shape[0]):
            if idx[i] < 0 or idx[i] >= self.size:
                raise IndexError("property row out of range")
        out._positions = dict(self._positions)
        out._string_names = set(self._string_names)
        out._values.resize(self._values.size())
        out._text.resize(self._values.size())
        out._present.resize(self._values.size())
        for pos in range(self._values.size()):
            if not self._text[pos].empty():
                out._text[pos].resize(idx.shape[0])
                out._present[pos].resize(idx.shape[0])
                for i in range(idx.shape[0]):
                    out._text[pos][i] = self._text[pos][idx[i]]
                    out._present[pos][i] = self._present[pos][idx[i]]
            if self._values[pos].empty():
                continue
            out._values[pos].resize(idx.shape[0])
            for i in range(idx.shape[0]):
                out._values[pos][i] = self._values[pos][idx[i]]
        return out

    def concat(self, other):
        cdef NumericProps right = NumericProps.from_props(other, numeric_only=False)
        cdef NumericProps out = NumericProps(self.size + right.size)
        cdef size_t pos, source
        cdef Py_ssize_t i
        for name in sorted(set(self.names()) | set(right.names())):
            if self.kind(name) and right.kind(name) and self.kind(name) != right.kind(name):
                raise TypeError(f"property {name!r} has different kinds on the two sides")
            pos = out._values.size()
            out._positions[name] = pos
            out._values.push_back(vector[double]())
            out._text.push_back(vector[string]())
            out._present.push_back(vector[uint8_t]())
            if name in self._string_names or name in right._string_names:
                out._string_names.add(name)
                out._text[pos].resize(out.size)
                out._present[pos].resize(out.size, 0)
                if name in self._positions:
                    source = self._positions[name]
                    for i in range(self.size):
                        out._text[pos][i] = self._text[source][i]
                        out._present[pos][i] = self._present[source][i]
                if name in right._positions:
                    source = right._positions[name]
                    for i in range(right.size):
                        out._text[pos][self.size + i] = right._text[source][i]
                        out._present[pos][self.size + i] = right._present[source][i]
                continue
            out._values[pos].resize(out.size, NAN)
            if name in self._positions:
                source = self._positions[name]
                for i in range(self.size):
                    out._values[pos][i] = self._values[source][i]
            if name in right._positions:
                source = right._positions[name]
                for i in range(right.size):
                    out._values[pos][self.size + i] = right._values[source][i]
        return out

    def join_max(self, group, Py_ssize_t n_group):
        cdef const int64_t[::1] gid = np.ascontiguousarray(group, dtype=np.int64)
        if gid.shape[0] != self.size or n_group < 0:
            raise ValueError("invalid property groups")
        cdef NumericProps out = NumericProps(n_group)
        cdef size_t pos, source
        cdef Py_ssize_t i, g
        cdef double value, prior
        for i in range(self.size):
            if gid[i] < 0 or gid[i] >= n_group:
                raise ValueError("property group out of range")
        for name in self.names():
            pos = out._values.size()
            out._positions[name] = pos
            out._text.push_back(vector[string]())
            out._present.push_back(vector[uint8_t]())
            if name in self._string_names:
                out._string_names.add(name)
                out._values.push_back(vector[double]())
                out._text[pos].resize(n_group)
                out._present[pos].resize(n_group, 0)
                source = self._positions[name]
                for i in range(self.size):
                    g = gid[i]
                    if self._present[source][i] and (not out._present[pos][g] or self._text[source][i] > out._text[pos][g]):
                        out._text[pos][g] = self._text[source][i]
                        out._present[pos][g] = 1
                continue
            out._values.push_back(vector[double](n_group, NAN))
            for i in range(self.size):
                g = gid[i]
                value = self._values[<size_t>self._positions[name]][i]
                prior = out._values[pos][g]
                if not isnan(value) and (isnan(prior) or value > prior):
                    out._values[pos][g] = value
            for i in range(n_group):
                if isinf(out._values[pos][i]):
                    out._values[pos][i] = NAN
        return out


_PAIR_NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


cdef class PairRows:
    """C++ owned edge-pair rows; legacy accessors export columns on demand."""
    cdef vector[vector[int64_t]] _coords
    cdef vector[uint8_t] _symmetric
    cdef readonly Py_ssize_t size
    cdef readonly object dtype
    cdef bint _has_symmetric

    @staticmethod
    def from_array(array):
        from davinci._runcontext import coord_width
        from davinci.cpproute import _host

        cdef PairRows out
        cdef const int64_t[::1] col
        cdef const uint8_t[::1] sym
        cdef size_t c
        cdef Py_ssize_t i
        if isinstance(array, PairRows):
            return array
        out = PairRows()
        out.size = array.size
        out.dtype = coord_width(array.dtype, "native edge pairs")
        out._coords.resize(8)
        for c in range(8):
            col = np.ascontiguousarray(_host(getattr(array, _PAIR_NAMES[c])), dtype=np.int64)
            if col.shape[0] != out.size:
                raise ValueError("edge-pair column length mismatch")
            out._coords[c].resize(out.size)
            for i in range(out.size):
                out._coords[c][i] = col[i]
        out._has_symmetric = array.symmetric is not None
        out._symmetric.resize(out.size, 0)
        if out._has_symmetric:
            sym = np.ascontiguousarray(_host(array.symmetric), dtype=np.uint8)
            if sym.shape[0] != out.size:
                raise ValueError("edge-pair symmetry length mismatch")
            for i in range(out.size):
                out._symmetric[i] = sym[i]
        return out

    def __len__(self):
        return self.size

    def __getattr__(self, name):
        cdef size_t c
        cdef Py_ssize_t i
        cdef int64_t[::1] col
        cdef uint8_t[::1] sym
        if name == "symmetric":
            if not self._has_symmetric:
                return None
            result = np.empty(self.size, dtype=np.uint8)
            sym = result
            for i in range(self.size):
                sym[i] = self._symmetric[i]
            return result.view(np.bool_)
        if name not in _PAIR_NAMES:
            raise AttributeError(name)
        c = _PAIR_NAMES.index(name)
        result = np.empty(self.size, dtype=np.int64)
        col = result
        for i in range(self.size):
            col[i] = self._coords[c][i]
        return result.astype(self.dtype, copy=False)

    def join(self, other):
        cdef PairRows right = PairRows.from_array(other)
        cdef PairRows out = PairRows()
        cdef size_t c
        out.size = self.size + right.size
        out.dtype = np.result_type(self.dtype, right.dtype)
        out._coords = self._coords
        for c in range(8):
            out._coords[c].insert(out._coords[c].end(), right._coords[c].begin(), right._coords[c].end())
        out._has_symmetric = self._has_symmetric or right._has_symmetric
        out._symmetric = self._symmetric
        out._symmetric.insert(out._symmetric.end(), right._symmetric.begin(), right._symmetric.end())
        return out
