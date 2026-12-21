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


cdef object _p2_frame_argument(str name, value, bint count):
    cdef _StreamInput source
    cdef vector[int64_t] words
    value = _p2_current_column(value)
    if isinstance(value, _PinnedColumn):
        source = _stream_input(name, value)
        if count and (source.dtype != np.int64 or source.column.stride != 8):
            # As for an external count cast, snapshot before the next converter.
            with nogil:
                stream_fill64(words, source.column)
            return _p3_result(words, True)
        return _p3_buffer(value)
    value = _integers(name, value, 1)
    return np.ascontiguousarray(value, dtype=np.int64) if count else value


cdef object _p2_frame_coordinate(value, dtype):
    if isinstance(value, _PinnedColumn):
        return value
    if value.dtype.kind in "iu" and value.ndim == 1:
        return value
    # Empty non-integer columns and retyped external arrays retain NumPy's cast.
    return np.ascontiguousarray(value, dtype=dtype)


cdef _StreamInput _p2_frame_view(value, bint narrow, bint count):
    cdef const int32_t[::1] check32
    cdef const int64_t[::1] check64
    if not isinstance(value, _PinnedColumn):
        if value.ndim != 1 or (count and (value.dtype != np.int64 or not value.flags.c_contiguous)):
            if narrow:
                check32 = value
            else:
                check64 = value
    return _stream_input("column", value)


cdef object _p2_frame_command(uint32_t key, x, y, sizes, frame, int64_t dx, int64_t dy,
                              int32_t mode, bint owned):
    x = _p2_frame_argument("x", x, False)
    y = _p2_frame_argument("y", y, False)
    sizes = _p2_frame_argument("sizes", sizes, True)
    frame = _p2_frame_argument("frame", frame, True)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"ring stream: x and y have {x.shape[0]} and {y.shape[0]} vertices")
    if frame.shape[0] != sizes.shape[0]:
        raise ValueError(f"ring stream: {frame.shape[0]} frames for {sizes.shape[0]} rings")
    if x.size and x.dtype != y.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    cdef bint narrow = x.dtype == np.int32
    dtype = np.int32 if narrow else np.int64
    x = _p2_frame_coordinate(x, dtype)
    y = _p2_frame_coordinate(y, dtype)
    cdef _StreamInput xi = _p2_frame_view(x, narrow, False), yi = _p2_frame_view(y, narrow, False)
    cdef _StreamInput si = _p2_frame_view(sizes, False, True), fi = _p2_frame_view(frame, False, True)
    cdef P2FrameSizing result
    # The sizer can borrow mutable counts and frames across several native passes.
    result = p2_size_frames(key, xi.column, yi.column, si.column, fi.column, narrow, dx, dy, mode)
    _warn_if_strips_fell_back(result.fallbacks_before, result.fallen_rings_before, si.column.count)
    if result.refusal:
        return None, None, result.refusal
    return _gather_frames(result.answers, result.frames, owned, owned and narrow)
