/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "hierarchy/projection_columns.hpp"

namespace davinci::hierarchy {

// The placed-point reduction consumes only the CSR offsets and point counts.
inline std::pair<TypedSpan, TypedSpan> probe_point_spans(const LayoutDatabase& db) {
    const auto& cells = db.cells();
    uint64_t *offsets, *points;
    auto offset_column = projection::output_column(cells.size() + 1, offsets);
    probe_offsets(cells, offsets, nullptr);
    auto point_column = projection::output_column(offsets[cells.size()], points);
    probe_points(cells, offsets, points);
    return {std::move(offset_column), std::move(point_column)};
}

// Count handles may also be strided. Admission keeps a contiguous snapshot
// only for a conversion; the normal signed/unsigned 64-bit columns stay pinned.
inline LayerCountTotals probe_integer_totals(const LayoutDatabase& db, const TypedSpan& span) {
    const bool is_unsigned64 = span.kind() == ColumnKind::UInt64;
    DeepColumnInput input;
    input.bind(span, is_unsigned64 ? ColumnKind::UInt64 : ColumnKind::Int64);
    if (is_unsigned64 && !input.writable)
        throw std::invalid_argument("buffer source array is read-only");
    if (!is_unsigned64 && span.length() &&
        has_negative_multiplicity(static_cast<const int64_t*>(input.data), span.length()))
        throw std::invalid_argument("layer totals: multiplicity must be one non-negative count per cell");
    return db.layer_count_totals(static_cast<const uint64_t*>(input.data), span.length());
}

} // namespace davinci::hierarchy
