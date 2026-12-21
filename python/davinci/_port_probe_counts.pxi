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
cdef extern from "hierarchy/probe_count_columns.hpp" namespace "davinci::hierarchy":
    pair[TypedSpan, TypedSpan] probe_point_spans(const LayoutDatabase&) except +
    LayerCountTotals probe_integer_totals(const LayoutDatabase&, const TypedSpan&) except +


cdef dict _probe_point_handles(const LayoutDatabase& db):
    cdef pair[TypedSpan, TypedSpan] cols = probe_point_spans(db)
    return {"cell_offsets": pinned_column_v1(None, cols.first),
            "points": pinned_column_v1(None, cols.second)}


def _probe_multiplicity(tree):
    if type(tree) is not PlacementTree:
        return tree.multiplicity_columns()
    cdef PlacementTree native = tree
    return {"overflow": bool(native._tree.multiplicity_overflowed()),
            "multiplicity": numpy_column_v1(None, tree_multiplicity_column(native._tree[0]))}


cdef dict _probe_layer_totals(const LayoutDatabase& db, object multiplicity):
    cdef _PinnedColumn pin
    cdef LayerCountTotals t
    if isinstance(multiplicity, _PinnedColumn):
        pin = multiplicity
        if pin.span.kind() != ColumnKind.Float64:
            t = probe_integer_totals(db, pin.span)
            return _probe_totals_export(t)
        multiplicity = _deep_column(pin)
    m = _np.ascontiguousarray(multiplicity)
    cdef const int64_t[::1] signed_counts
    cdef uint64_t[::1] mv
    cdef size_t n = m.size
    cdef const uint64_t* data = NULL
    if m.ndim == 1 and m.dtype == _np.int64 and m.flags.aligned:
        signed_counts = m
        if n:
            if has_negative_multiplicity(&signed_counts[0], n):
                raise ValueError("layer totals: multiplicity must be one "
                                 "non-negative count per cell")
            data = <const uint64_t*>&signed_counts[0]
    else:
        # Preserve NumPy conversion and error order for foreign columns.
        if m.ndim != 1 or (m.size and m.dtype != _np.uint64 and m.min() < 0):
            raise ValueError("layer totals: multiplicity must be one "
                             "non-negative count per cell")
        m = m.astype(_np.uint64, copy=False)
        mv = m  # preserves the writable-buffer check for a uint64 input
        if not m.flags.aligned:
            mv = m.copy()
        if n:
            data = &mv[0]
    try:
        t = db.layer_count_totals(data, n)
    except Exception as exc:  # the C++ length check
        raise ValueError(str(exc)) from None
    return _probe_totals_export(t)


cdef dict _probe_totals_export(const LayerCountTotals& t):
    return {
        # Copied while `t` lives: the views below borrow its vectors.
        "keys": _np.array(_view_u32(t.keys, None), dtype=_np.uint32),
        "stored_polygons": _np.array(_view_u64(t.stored_polygons, None)),
        "stored_points": _np.array(_view_u64(t.stored_points, None)),
        "flat_polygons": _np.array(_view_u64(t.flat_polygons, None)),
        "flat_points": _np.array(_view_u64(t.flat_points, None)),
        "estimated_flat_points": _np.array(
            _view_u64(t.estimated_flat_points, None)),
        "single_flat_polygons": _np.array(
            _view_u64(t.single_flat_polygons, None)),
        "cells": _np.array(_view_u64(t.cells, None)),
        "overflow": bool(t.overflow),
    }
