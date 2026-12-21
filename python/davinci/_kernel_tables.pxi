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
# Constant tables and small inline helpers that more than one module of davinci._kernel reads.
# A module-level C variable cannot be cimported, so every module includes this file and holds
# its own copy; nothing here is ever changed after the module is initialised.

# The modules davinci._kernel is compiled from, then davinci._core: an array whose base is one
# of their types is engine memory. davinci._kernel imports the parts in this order.
cdef tuple _engine_modules = ("davinci._core", "davinci._kernel", "davinci._kernel_base", "davinci._kernel_enums", "davinci._kernel_p1", "davinci._kernel_hierarchy", "davinci._kernel_net", "davinci._kernel_p8", "davinci._kernel_machine", "davinci._kernel_layer", "davinci._kernel_store", "davinci._kernel_p3", "davinci._kernel_p7", "davinci._kernel_p2", "davinci._kernel_p5", "davinci._kernel_hier", "davinci._kernel_p4")

cdef dict _column_kinds = {
    "int32": <int>ColumnKind.Int32,
    "int64": <int>ColumnKind.Int64,
    "uint32": <int>ColumnKind.UInt32,
    "uint8": <int>ColumnKind.UInt8,
    "bool": <int>ColumnKind.Bool,
    "float64": <int>ColumnKind.Float64,
    "int8": <int>ColumnKind.Int8,
    "int16": <int>ColumnKind.Int16,
    "uint16": <int>ColumnKind.UInt16,
    "uint64": <int>ColumnKind.UInt64,
}

# Ordered as ColumnKind. The format and extent of an admitted export stay
# valid after the layer is detached or its coordinate width changes.
cdef tuple _pin_buffer_types = (2, 4, 1, 0, 3, 6, 5, 7, 8, 9)
cdef tuple _pin_formats = (b"i", b"q", b"B", b"?", b"I", b"d", b"Q", b"b", b"h", b"H")
cdef tuple _numpy_formats = tuple(np.dtype(code).char.encode("ascii") for code in
                                  (np.int32, np.int64, np.uint8, np.bool_, np.uint32, np.float64,
                                   np.uint64, np.int8, np.int16, np.uint16))


cdef inline bytes _column_format(_PinnedColumn pin):
    if isinstance(pin, _FormattedColumn):
        return (<_FormattedColumn>pin).fmt
    return _pin_formats[<int>pin._export_view.kind] if pin._admitted else _pin_formats[<int>pin.span.kind()]

# Constants several parts read (each holds its own copy).
_P8_TYPES = {"bool": 0, "uint8": 1, "int32": 2, "uint32": 3,
             "int64": 4, "uint64": 5, "float64": 6, "int8": 7,
             "int16": 8, "uint16": 9}
cdef tuple _p8_formats = (b"?", b"B", b"i", b"I", b"q", b"Q", b"d", b"b", b"h", b"H")
cdef tuple _array_dtypes = tuple(np.dtype(name) for name in sorted(_P8_TYPES, key=_P8_TYPES.get))
cdef tuple _edge_names = ("poly_id", "x1", "y1", "x2", "y2")
cdef tuple _hier_dtypes = (np.dtype("i4"), np.dtype("i8"), np.dtype("u1"), np.dtype("?"),
                           np.dtype("u4"), np.dtype("f8"), np.dtype("u8"), np.dtype("i1"),
                           np.dtype("i2"), np.dtype("u2"))
cdef tuple _hier_fields = ("s_parent", "s_child", "s_code", "s_x", "s_y",
                           "a_parent", "a_child", "a_code", "a_x", "a_y",
                           "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")
cdef object _property_empty = np.empty
cdef dict _stream_dtypes = {
    <int>ColumnKind.Int32: np.dtype(np.int32),
    <int>ColumnKind.Int64: np.dtype(np.int64),
    <int>ColumnKind.UInt64: np.dtype(np.uint64),
    <int>ColumnKind.Int8: np.dtype(np.int8),
    <int>ColumnKind.Int16: np.dtype(np.int16),
    <int>ColumnKind.UInt16: np.dtype(np.uint16),
    <int>ColumnKind.UInt32: np.dtype(np.uint32),
    <int>ColumnKind.UInt8: np.dtype(np.uint8),
    <int>ColumnKind.Bool: np.dtype(bool),
    <int>ColumnKind.Float64: np.dtype(np.float64),
}
