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


cdef object _lift_work_column(raw, int target, bint native):
    cdef list held = []
    cdef P8Column column = _array_view(raw, held)
    if column.type < 0:
        column = _p8_column(_store_export(raw), held)
    cdef P8Column rows
    cdef shared_ptr[P8Buffer] result
    with nogil:
        result = p8_convert(column, target, rows, False)
    return _p8_view(result, native)


def _lift_box_work(table, dtype, bint native):
    """Admit the four corners before copying them, then acquire the occupancy mask."""
    corners = tuple(_array_raw(table, name) for name in _box_fields[:4])
    target = _P8_TYPES[dtype]
    return ([_lift_work_column(raw, target, native) for raw in corners],
            _lift_work_column(_array_raw(table, "has"), _P8_TYPES["uint8"], native))
